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

namespace {

bool hasCompatibleNonCoherentHostVisibleMemory(
    ace::VulkanContext& context,
    const VkDeviceSize size,
    const VkBufferUsageFlags usage
) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer probe = VK_NULL_HANDLE;
    ace::checkVk(vkCreateBuffer(context.device(), &bufferInfo, nullptr, &probe),
                 "vkCreateBuffer(memory-type probe)");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(context.device(), probe, &requirements);
    vkDestroyBuffer(context.device(), probe, nullptr);

    const auto& memories = context.deviceInfo().memoryProperties;
    const VkMemoryPropertyFlags discouraged =
        VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
        VK_MEMORY_PROPERTY_PROTECTED_BIT;
    for (std::uint32_t index = 0; index < memories.memoryTypeCount; ++index) {
        if ((requirements.memoryTypeBits & (1U << index)) == 0U) continue;
        const auto flags = memories.memoryTypes[index].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0U ||
            (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U ||
            (flags & discouraged) != 0U) {
            continue;
        }
        return true;
    }
    return false;
}

} // namespace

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

        const bool uploadNonCoherentAvailable =
            hasCompatibleNonCoherentHostVisibleMemory(
                context, bytes + uploadOffset, VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            );
        const bool readbackNonCoherentAvailable =
            hasCompatibleNonCoherentHostVisibleMemory(
                context, bytes + readbackOffset,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT
            );

        // Select each staging buffer from its own compatible memory types.
        // Excluding coherent memory forces cache maintenance when that exact
        // buffer requirement supports a non-coherent host-visible type.
        const VkMemoryPropertyFlags uploadPreferredProperties =
            uploadNonCoherentAvailable
                ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags uploadExcludedProperties =
            uploadNonCoherentAvailable
                ? static_cast<VkMemoryPropertyFlags>(
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VkMemoryPropertyFlags{0};
        const VkMemoryPropertyFlags readbackPreferredProperties =
            readbackNonCoherentAvailable
                ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags readbackExcludedProperties =
            readbackNonCoherentAvailable
                ? static_cast<VkMemoryPropertyFlags>(
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VkMemoryPropertyFlags{0};

        // Force a deterministic memory-type selection failure after buffer
        // creation; the later valid allocations verify that the context remains
        // usable after constructor cleanup.
        VkMemoryPropertyFlags excludeEveryMemoryType = 0U;
        const auto& availableMemory = context.deviceInfo().memoryProperties;
        for (std::uint32_t index = 0;
             index < availableMemory.memoryTypeCount; ++index) {
            excludeEveryMemoryType |=
                availableMemory.memoryTypes[index].propertyFlags;
        }
        bool rejectedUnavailableMemoryType = false;
        try {
            ace::Buffer unavailable(
                context, 16U, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0U,
                excludeEveryMemoryType
            );
        } catch (const std::runtime_error& error) {
            rejectedUnavailableMemoryType =
                std::string(error.what()).find(
                    "No compatible Vulkan memory type"
                ) != std::string::npos;
        }
        if (!rejectedUnavailableMemoryType) {
            throw std::runtime_error(
                "Unavailable memory type was not rejected before allocation."
            );
        }
        std::cout << "[PASS] incompatible memory type failure cleanup\n";

        ace::Buffer upload(
            context,
            bytes + uploadOffset,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            uploadPreferredProperties,
            uploadExcludedProperties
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
            readbackPreferredProperties,
            readbackExcludedProperties
        );

        const bool uploadCoherent =
            (upload.memoryProperties() &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
        const bool readbackCoherent =
            (readback.memoryProperties() &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;

        if ((uploadNonCoherentAvailable && uploadCoherent) ||
            (readbackNonCoherentAvailable && readbackCoherent)) {
            throw std::runtime_error(
                "A compatible non-coherent memory type was available but "
                "the buffer selected host-coherent memory."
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
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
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
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        );
        moveAssigned = std::move(moveConstructed);
        if (moveConstructed.handle() != VK_NULL_HANDLE ||
            moveAssigned.handle() != originalHandle) {
            throw std::runtime_error(
                "Buffer move assignment did not transfer ownership."
            );
        }

        using MoveAssignment = ace::Buffer& (ace::Buffer::*)(ace::Buffer&&) noexcept;
        const MoveAssignment assignBuffer = &ace::Buffer::operator=;
        (moveAssigned.*assignBuffer)(std::move(moveAssigned));
        if (moveAssigned.handle() != originalHandle) {
            throw std::runtime_error("Buffer self-move assignment changed ownership.");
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
                  << "Upload non-coherent host-visible memory: "
                  << (uploadNonCoherentAvailable
                          ? "compatible and exercised"
                          : "no compatible type; coherent fallback used")
                  << '\n'
                  << "Upload memory type: " << upload.memoryTypeIndex() << '\n'
                  << "Upload host coherent: "
                  << (uploadCoherent ? "yes" : "no") << '\n'
                  << "Readback memory type: " << readback.memoryTypeIndex()
                  << '\n'
                  << "Readback host coherent: "
                  << (readbackCoherent ? "yes" : "no") << '\n'
                  << "Readback non-coherent host-visible memory: "
                  << (readbackNonCoherentAvailable
                          ? "compatible and exercised"
                          : "no compatible type; coherent fallback used")
                  << '\n'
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
