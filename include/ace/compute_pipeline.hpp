#pragma once

#include "ace/buffer.hpp"
#include "ace/dispatch.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace ace {

// A single compute pipeline with one descriptor set of storage buffers.
// Buffers bound to this object must remain alive through each synchronous dispatch.
class ComputePipeline {
public:
    ComputePipeline(VulkanContext& context,
                    const std::string& spirvPath,
                    std::vector<std::uint32_t> storageBindings,
                    std::uint32_t pushConstantSize = 0);
    ~ComputePipeline();

    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(ComputePipeline&&) = delete;
    ComputePipeline& operator=(ComputePipeline&&) = delete;

    void bindStorageBuffer(std::uint32_t binding,
                           const Buffer& buffer,
                           VkDeviceSize offset = 0,
                           VkDeviceSize range = VK_WHOLE_SIZE);

    // Records dispatch commands into a caller-owned command buffer.
    // The caller is responsible for submitting it and preserving resource lifetimes.
    void recordDispatch(VkCommandBuffer commandBuffer,
                        std::uint32_t groupCountX,
                        std::uint32_t groupCountY = 1,
                        std::uint32_t groupCountZ = 1,
                        const void* pushConstants = nullptr,
                        std::uint32_t pushConstantBytes = 0);

    // Records multiple dispatches into one command buffer and waits once.
    void dispatchBatch(const std::vector<DispatchCommand>& commands);

    // Convenience path: records, submits, and waits synchronously.
    void dispatch(std::uint32_t groupCountX,
                  std::uint32_t groupCountY = 1,
                  std::uint32_t groupCountZ = 1,
                  const void* pushConstants = nullptr,
                  std::uint32_t pushConstantBytes = 0);

private:
    void release() noexcept;

    VulkanContext* context_ = nullptr;
    VkDescriptorSetLayout descriptorSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;

    std::vector<std::uint32_t> storageBindings_;
    std::set<std::uint32_t> boundBindings_;
    std::uint32_t pushConstantSize_ = 0;
};

} // namespace ace
