#pragma once

#include <vulkan/vulkan.h>

#include <stdexcept>
#include <string>

namespace ace {

// Carries both the failing Vulkan operation and its original VkResult.
class VulkanError final : public std::runtime_error {
public:
    VulkanError(std::string operation, VkResult result);

    const std::string& operation() const noexcept;
    VkResult result() const noexcept;

private:
    std::string operation_;
    VkResult result_;
};

const char* vkResultName(VkResult result) noexcept;
void checkVk(VkResult result, const char* operation);

} // namespace ace
