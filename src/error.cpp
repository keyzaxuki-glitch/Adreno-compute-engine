#include "ace/error.hpp"

#include <sstream>
#include <utility>

namespace ace {
namespace {

std::string makeMessage(const std::string& operation, const VkResult result) {
    std::ostringstream message;
    message << operation << " failed: " << vkResultName(result)
            << " (" << static_cast<int>(result) << ')';
    return message.str();
}

} // namespace

VulkanError::VulkanError(std::string operation, const VkResult result)
    : std::runtime_error(makeMessage(operation, result)),
      operation_(std::move(operation)),
      result_(result) {}

const std::string& VulkanError::operation() const noexcept {
    return operation_;
}

VkResult VulkanError::result() const noexcept {
    return result_;
}

const char* vkResultName(const VkResult result) noexcept {
    switch (result) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
        default: return "VK_RESULT_UNRECOGNIZED";
    }
}

void checkVk(const VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw VulkanError(operation != nullptr ? operation : "Vulkan operation", result);
    }
}

} // namespace ace
