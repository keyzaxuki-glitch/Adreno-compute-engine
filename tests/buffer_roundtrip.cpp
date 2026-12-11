#include "ace/buffer.hpp"
#include "ace/error.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

int main() {
    try {
        ace::VulkanContext context;
        constexpr std::uint32_t elementCount = 4096;
        const VkDeviceSize atomSize =
            context.deviceInfo().properties.limits.nonCoherentAtomSize;
        if (atomSize == 0U) {
            throw std::runtime_error(
                "Device reported an invalid nonCoherentAtomSize."
            );
        }

        // Keep copy offsets 4-byte aligned while making both ranges unaligned
        // to nonCoherentAtomSize whenever the atom size permits it.
        VkDeviceSize uploadOffset = 16U;
        VkDeviceSize readbackOffset = 32U;
        if (atomSize >= 8U) {
            VkDeviceSize candidate = (atomSize / 2U) & ~VkDeviceSize{3U};
            if (candidate == 0U || candidate % atomSize == 0U) {
                candidate = 4U;
            }
            uploadOffset = candidate;
            readbackOffset = uploadOffset + 4U;
            if (readbackOffset % atomSize == 0U) {
                readbackOffset += 4U;
            }
        }

        std::vector<std::uint32_t> input(elementCount);
        std::vector<std::uint32_t> output(elementCount);

        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(input.size() * sizeof(input[0]));

        const auto& memoryProperties =
            context.deviceInfo().memoryProperties;
        bool nonCoherentHostVisibleAvailable = false;
        for (std::uint32_t index = 0;
             index < memoryProperties.memoryTypeCount; ++index) {
            const auto flags =
                memoryProperties.memoryTypes[index].propertyFlags;
            const bool hostVisible =
                (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U;
            const bool hostCoherent =
                (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
            if (hostVisible && !hostCoherent) {
                nonCoherentHostVisibleAvailable = true;
                break;
            }
        }

        // Prefer cached memory. When a non-coherent host-visible type exists,
        // explicitly exclude coherent types so flush/invalidate cannot be
        // silently bypassed by the memory-type selector.
        const VkMemoryPropertyFlags preferredHostProperties =
            nonCoherentHostVisibleAvailable
                ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags excludedHostProperties =
            nonCoherentHostVisibleAvailable
                ? static_cast<VkMemoryPropertyFlags>(
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VkMemoryPropertyFlags{0};

        ace::Buffer upload(
            context,
            bytes + uploadOffset,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            preferredHostProperties,
            excludedHostProperties
        );

        ace::Buffer deviceBuffer(
            context,
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );

        ace::Buffer readback(
            context,
            bytes + readbackOffset,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            preferredHostProperties,
            excludedHostProperties
        );

        const bool uploadCoherent =
            (upload.memoryProperties() &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
        const bool readbackCoherent =
            (readback.memoryProperties() &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;

        if (nonCoherentHostVisibleAvailable &&
            (uploadCoherent || readbackCoherent)) {
            throw std::runtime_error(
                "Non-coherent memory was available but the test selected "
                "host-coherent memory."
            );
        }

        constexpr std::uint32_t copyIterations = 3;
        for (std::uint32_t iteration = 0;
             iteration < copyIterations; ++iteration) {
            for (std::uint32_t i = 0; i < elementCount; ++i) {
                input[i] =
                    ((i * 2654435761U) ^ 0xA5A5A5A5U) + iteration;
            }

            // Non-coherent upload calls vkFlushMappedMemoryRanges() before
            // the transfer reads the host-written staging allocation.
            upload.write(input.data(), bytes, uploadOffset);

            upload.copyTo(
                deviceBuffer,
                bytes,
                uploadOffset,
                0,
                VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_HOST_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT
            );

            // Copy into non-coherent readback memory, wait for the GPU fence,
            // then read() calls vkInvalidateMappedMemoryRanges() before memcpy.
            deviceBuffer.copyTo(
                readback,
                bytes,
                0,
                readbackOffset,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_HOST_READ_BIT
            );

            readback.read(output.data(), bytes, readbackOffset);

            if (input != output) {
                throw std::runtime_error(
                    "GPU buffer-copy data mismatch at iteration " +
                    std::to_string(iteration) + "."
                );
            }
        }

        // Verify Buffer move construction and move assignment transfer
        // ownership exactly once and leave moved-from objects empty.
        ace::Buffer moveSource(
            context, 4U * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            preferredHostProperties,
            excludedHostProperties
        );
        const VkBuffer originalHandle = moveSource.handle();
        ace::Buffer moveConstructed(std::move(moveSource));
        if (moveSource.handle() != VK_NULL_HANDLE ||
            moveConstructed.handle() != originalHandle) {
            throw std::runtime_error(
                "Buffer move construction did not transfer ownership."
            );
        }

        ace::Buffer moveAssigned(
            context, 4U * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            preferredHostProperties,
            excludedHostProperties
        );
        moveAssigned = std::move(moveConstructed);
        if (moveConstructed.handle() != VK_NULL_HANDLE ||
            moveAssigned.handle() != originalHandle) {
            throw std::runtime_error(
                "Buffer move assignment did not transfer ownership."
            );
        }

        const std::array<std::uint32_t, 4> moveInput{
            0x12345678U, 0xA5A5A5A5U, 0xDEADBEEFU, 0xCAFEBABEU
        };
        std::array<std::uint32_t, 4> moveOutput{};
        moveAssigned.write(moveInput.data(), sizeof(moveInput));
        moveAssigned.read(moveOutput.data(), sizeof(moveOutput));
        if (moveInput != moveOutput) {
            throw std::runtime_error(
                "Moved Buffer failed its host write/read round-trip."
            );
        }

        const auto& device = context.deviceInfo().properties.deviceName;
        std::cout << "ACE GPU buffer-copy test passed.\n"
                  << "Device: " << device << '\n'
                  << "Bytes copied per pass: " << bytes << '\n'
                  << "Copy iterations: " << copyIterations << '\n'
                  << "Non-coherent host-visible memory: "
                  << (nonCoherentHostVisibleAvailable
                          ? "available and exercised"
                          : "unavailable; coherent fallback used")
                  << '\n'
                  << "Upload memory type: " << upload.memoryTypeIndex() << '\n'
                  << "Upload host coherent: "
                  << (uploadCoherent ? "yes" : "no") << '\n'
                  << "Readback memory type: " << readback.memoryTypeIndex()
                  << '\n'
                  << "Readback host coherent: "
                  << (readbackCoherent ? "yes" : "no") << '\n'
                  << "Device memory type: " << deviceBuffer.memoryTypeIndex()
                  << '\n'
                  << "Device-local flag: "
                  << ((deviceBuffer.memoryProperties() &
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U
                          ? "yes" : "no") << '\n'
                  << "nonCoherentAtomSize: " << atomSize << '\n'
                  << "Upload offset: " << uploadOffset
                  << " (mod atom: " << uploadOffset % atomSize << ")\n"
                  << "Readback offset: " << readbackOffset
                  << " (mod atom: " << readbackOffset % atomSize << ")\n"
                  << "Buffer move construction/assignment: passed\n";
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "GPU buffer-copy test failed: " << error.what() << '\n';
    }
    return 1;
}
