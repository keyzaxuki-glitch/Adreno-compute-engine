#pragma once

#include "ace/vulkan_context.hpp"

#include <cstdint>

namespace ace {

class ComputePipeline;

// Owns one VkBuffer and one VkDeviceMemory allocation.
// The VulkanContext must outlive every Buffer created from it.
class Buffer {
public:
    Buffer(VulkanContext& context,
           VkDeviceSize size,
           VkBufferUsageFlags usage,
           VkMemoryPropertyFlags requiredProperties,
           VkMemoryPropertyFlags preferredProperties = 0,
           VkMemoryPropertyFlags excludedProperties = 0);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    void write(const void* source, VkDeviceSize byteCount,
               VkDeviceSize offset = 0);
    void read(void* destination, VkDeviceSize byteCount,
              VkDeviceSize offset = 0) const;

    // Executes a synchronous GPU copy. Defaults describe host-write source
    // data and host-read destination data; pass explicit states for GPU data.
    void copyTo(Buffer& destination, VkDeviceSize byteCount,
                VkDeviceSize sourceOffset = 0,
                VkDeviceSize destinationOffset = 0,
                VkPipelineStageFlags sourceStage = VK_PIPELINE_STAGE_HOST_BIT,
                VkAccessFlags sourceAccess = VK_ACCESS_HOST_WRITE_BIT,
                VkPipelineStageFlags destinationStage = VK_PIPELINE_STAGE_HOST_BIT,
                VkAccessFlags destinationAccess = VK_ACCESS_HOST_READ_BIT) const;

    VkBuffer handle() const noexcept;
    VkDeviceSize size() const noexcept;
    VkDeviceSize allocationSize() const noexcept;
    std::uint32_t memoryTypeIndex() const noexcept;
    VkMemoryPropertyFlags memoryProperties() const noexcept;

private:
    friend class ComputePipeline;

    void release() noexcept;
    void moveFrom(Buffer&& other) noexcept;
    void validateTransferRange(VkDeviceSize offset, VkDeviceSize byteCount) const;
    void validateRange(VkDeviceSize offset, VkDeviceSize byteCount) const;
    void synchronizeRange(VkDeviceSize offset, VkDeviceSize byteCount,
                          bool invalidate) const;

    VulkanContext* context_ = nullptr;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    VkDeviceSize allocationSize_ = 0;
    VkBufferUsageFlags usage_ = 0;
    std::uint32_t memoryTypeIndex_ = UINT32_MAX;
    VkMemoryPropertyFlags memoryProperties_ = 0;
};

} // namespace ace
