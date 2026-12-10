#include "ace/buffer.hpp"
#include "ace/error.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    try {
        ace::VulkanContext context;
        constexpr std::uint32_t elementCount = 4096;
        constexpr VkDeviceSize uploadOffset = 16;
        constexpr VkDeviceSize readbackOffset = 32;

        std::vector<std::uint32_t> input(elementCount);
        std::vector<std::uint32_t> output(elementCount);

        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(input.size() * sizeof(input[0]));

        ace::Buffer upload(
            context,
            bytes + uploadOffset,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT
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
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        );

        constexpr std::uint32_t copyIterations = 3;
        for (std::uint32_t iteration = 0;
             iteration < copyIterations; ++iteration) {
            for (std::uint32_t i = 0; i < elementCount; ++i) {
                input[i] =
                    ((i * 2654435761U) ^ 0xA5A5A5A5U) + iteration;
            }

            upload.write(input.data(), bytes, uploadOffset);

            // CPU upload memory -> device-local buffer.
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

            // Device-local buffer -> host-visible readback buffer.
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

            // copyTo waits for its fence; read() invalidates non-coherent memory.
            readback.read(output.data(), bytes, readbackOffset);

            if (input != output) {
                throw std::runtime_error(
                    "GPU buffer-copy data mismatch at iteration " +
                    std::to_string(iteration) + "."
                );
            }
        }

        const auto& device = context.deviceInfo().properties.deviceName;
        std::cout << "ACE GPU buffer-copy test passed.\n"
                  << "Device: " << device << '\n'
                  << "Bytes copied per pass: " << bytes << '\n'
                  << "Copy iterations: " << copyIterations << '\n'
                  << "Upload memory type: " << upload.memoryTypeIndex() << '\n'
                  << "Device memory type: " << deviceBuffer.memoryTypeIndex()
                  << '\n'
                  << "Readback memory type: " << readback.memoryTypeIndex()
                  << '\n'
                  << "Device-local flag: "
                  << ((deviceBuffer.memoryProperties() &
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U
                          ? "yes" : "no") << '\n'
                  << "Readback host coherent: "
                  << ((readback.memoryProperties() &
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U
                          ? "yes" : "no") << '\n';
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "GPU buffer-copy test failed: " << error.what() << '\n';
    }
    return 1;
}
