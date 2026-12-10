#include "ace/buffer.hpp"
#include "ace/error.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        ace::VulkanContext context;
        constexpr std::uint32_t elementCount = 4096;
        std::vector<std::uint32_t> input(elementCount);
        std::vector<std::uint32_t> output(elementCount);

        for (std::uint32_t i = 0; i < elementCount; ++i) {
            input[i] = (i * 2654435761U) ^ 0xA5A5A5A5U;
        }

        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(input.size() * sizeof(input[0]));
        constexpr VkDeviceSize dataOffset = 16;
        ace::Buffer buffer(
            context,
            bytes + 32,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        );

        buffer.write(input.data(), bytes, dataOffset);
        buffer.read(output.data(), bytes, dataOffset);

        if (input != output) {
            throw std::runtime_error("Buffer round-trip data mismatch.");
        }

        const auto flags = buffer.memoryProperties();
        std::cout << "ACE buffer round-trip passed.\n"
                  << "Device: "
                  << context.deviceInfo().properties.deviceName << '\n'
                  << "Logical size: " << buffer.size() << " bytes\n"
                  << "Allocation size: " << buffer.allocationSize()
                  << " bytes\n"
                  << "Memory type index: " << buffer.memoryTypeIndex() << '\n'
                  << "Host coherent: "
                  << ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U
                          ? "yes" : "no") << '\n'
                  << "Host cached: "
                  << ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U
                          ? "yes" : "no") << '\n';
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Buffer test failed: " << error.what() << '\n';
    }
    return 1;
}
