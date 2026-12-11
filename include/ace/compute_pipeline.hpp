#pragma once

#include "ace/buffer.hpp"
#include "ace/dispatch.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace ace {

// A compute pipeline with a canonical descriptor set for synchronous calls.
// Asynchronous calls snapshot descriptors into submission-owned descriptor pools.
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

    // Non-owning binding for internal synchronous backend use.
    void bindStorageBuffer(std::uint32_t binding,
                           const Buffer& buffer,
                           VkDeviceSize offset = 0,
                           VkDeviceSize range = VK_WHOLE_SIZE);

    // Owning binding used by the public API and required for asynchronous work.
    void bindStorageBuffer(std::uint32_t binding,
                           std::shared_ptr<Buffer> buffer,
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

    // Records and queues a batch without waiting. descriptorLifetime retains
    // an immutable descriptor snapshot and all buffers referenced by it.
    VulkanSubmission dispatchBatchAsync(
        const std::vector<DispatchCommand>& commands,
        std::shared_ptr<void>& descriptorLifetime
    );

    // Convenience path: records, submits, and waits synchronously.
    void dispatch(std::uint32_t groupCountX,
                  std::uint32_t groupCountY = 1,
                  std::uint32_t groupCountZ = 1,
                  const void* pushConstants = nullptr,
                  std::uint32_t pushConstantBytes = 0);

private:
    struct BoundBuffer {
        std::shared_ptr<Buffer> buffer;
        VkDeviceSize offset = 0;
        VkDeviceSize range = VK_WHOLE_SIZE;
    };
    struct DescriptorSnapshot;

    void release() noexcept;
    void bindStorageBufferLocked(std::uint32_t binding, const Buffer& buffer,
                                 VkDeviceSize offset, VkDeviceSize range);
    std::shared_ptr<DescriptorSnapshot> makeDescriptorSnapshot();
    void recordDispatchWithDescriptor(
        VkCommandBuffer commandBuffer, VkDescriptorSet descriptorSet,
        std::uint32_t groupCountX, std::uint32_t groupCountY,
        std::uint32_t groupCountZ, const void* pushConstants,
        std::uint32_t pushConstantBytes
    );

    VulkanContext* context_ = nullptr;
    VkDescriptorSetLayout descriptorSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;

    std::vector<std::uint32_t> storageBindings_;
    std::set<std::uint32_t> boundBindings_;
    std::map<std::uint32_t, BoundBuffer> retainedBuffers_;
    std::mutex descriptorMutex_;
    std::uint32_t pushConstantSize_ = 0;
};

} // namespace ace
