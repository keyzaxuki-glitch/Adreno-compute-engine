#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <iosfwd>
#include <string>

namespace ace {

struct ComputeQueueInfo {
    std::uint32_t familyIndex = 0;
    std::uint32_t queueCount = 0;
    VkQueueFlags flags = 0;
    std::uint32_t timestampValidBits = 0;
};

struct DeviceInfo {
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceFeatures features{};
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    ComputeQueueInfo computeQueue{};

    std::string driverName;
    std::string driverInfo;
    bool hasDriverProperties = false;
};

class VulkanContext {
public:
    VulkanContext();
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;
    VulkanContext(VulkanContext&&) = delete;
    VulkanContext& operator=(VulkanContext&&) = delete;

    const DeviceInfo& deviceInfo() const noexcept;
    std::uint32_t loaderVersion() const noexcept;
    std::uint32_t instanceApiVersion() const noexcept;

private:
    void initialize();
    void shutdown() noexcept;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue computeQueue_ = VK_NULL_HANDLE;

    DeviceInfo info_{};
    std::uint32_t loaderVersion_ = VK_API_VERSION_1_0;
    std::uint32_t instanceApiVersion_ = VK_API_VERSION_1_1;
};

std::string vulkanVersionString(std::uint32_t version);
void printDeviceReport(
    std::ostream& output,
    const VulkanContext& context
);

} // namespace ace
