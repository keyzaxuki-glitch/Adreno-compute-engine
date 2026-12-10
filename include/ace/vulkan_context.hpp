#pragma once

#include <vulkan/vulkan.h>

#ifndef ACE_DEVELOPMENT_MODE
#define ACE_DEVELOPMENT_MODE 0
#endif

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <mutex>
#include <string>

namespace ace {

struct VulkanContextOptions {
    bool enableValidation = ACE_DEVELOPMENT_MODE != 0;
    bool requireValidation = false;
    bool enableDebugUtils = true;
};

struct RuntimeDiagnostics {
    bool validationLayerAvailable = false;
    bool validationEnabled = false;
    bool debugUtilsAvailable = false;
    bool debugUtilsEnabled = false;
};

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
    explicit VulkanContext(const VulkanContextOptions& options = {});
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;
    VulkanContext(VulkanContext&&) = delete;
    VulkanContext& operator=(VulkanContext&&) = delete;

    const DeviceInfo& deviceInfo() const noexcept;
    const RuntimeDiagnostics& diagnostics() const noexcept;
    std::uint32_t loaderVersion() const noexcept;
    std::uint32_t instanceApiVersion() const noexcept;

    VkDevice device() const noexcept;
    VkPhysicalDevice physicalDevice() const noexcept;

    // Records and synchronously submits one command buffer on the compute queue.
    // The callback runs while queue/command-pool access is serialized.
    void submitCommands(const std::function<void(VkCommandBuffer)>& record);
    void copyBuffer(VkBuffer source, VkBuffer destination,
                    const VkBufferCopy& region,
                    VkPipelineStageFlags sourceStage,
                    VkAccessFlags sourceAccess,
                    VkPipelineStageFlags destinationStage,
                    VkAccessFlags destinationAccess);

private:
    void initialize();
    void shutdown() noexcept;

    VulkanContextOptions options_{};
    RuntimeDiagnostics diagnostics_{};

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue computeQueue_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    std::mutex queueMutex_{};

    DeviceInfo info_{};
    std::uint32_t loaderVersion_ = VK_API_VERSION_1_0;
    std::uint32_t instanceApiVersion_ = VK_API_VERSION_1_1;
};

std::string vulkanVersionString(std::uint32_t version);
void printDeviceReport(std::ostream& output, const VulkanContext& context);

} // namespace ace
