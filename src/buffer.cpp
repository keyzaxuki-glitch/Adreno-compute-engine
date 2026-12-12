#include "ace/buffer.hpp"
#include "ace/error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ace {
namespace {

std::uint32_t bitCount(VkMemoryPropertyFlags value) noexcept {
    std::uint32_t count = 0;
    while (value != 0U) {
        count += value & 1U;
        value >>= 1U;
    }
    return count;
}

VkDeviceSize alignDown(VkDeviceSize value, VkDeviceSize alignment) noexcept {
    return value - (value % alignment);
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    const VkDeviceSize remainder = value % alignment;
    if (remainder == 0U) return value;
    const VkDeviceSize increment = alignment - remainder;
    if (value > std::numeric_limits<VkDeviceSize>::max() - increment) {
        throw std::overflow_error("Mapped memory range alignment overflow.");
    }
    return value + increment;
}

} // namespace

Buffer::Buffer(
    VulkanContext& context,
    const VkDeviceSize size,
    const VkBufferUsageFlags usage,
    const VkMemoryPropertyFlags requiredProperties,
    const VkMemoryPropertyFlags preferredProperties,
    const VkMemoryPropertyFlags excludedProperties
)
    : context_(&context), size_(size), usage_(usage) {
    if (size == 0U) {
        throw std::invalid_argument("Buffer size must be greater than zero.");
    }
    if (usage == 0U) {
        throw std::invalid_argument("Buffer usage flags must not be zero.");
    }
    if (context.device() == VK_NULL_HANDLE) {
        throw std::invalid_argument("VulkanContext has no logical device.");
    }
    if ((usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0U &&
        size > context.deviceInfo().properties.limits.maxStorageBufferRange) {
        throw std::out_of_range(
            "Storage buffer size exceeds maxStorageBufferRange."
        );
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    checkVk(vkCreateBuffer(context.device(), &bufferInfo, nullptr, &buffer_),
            "vkCreateBuffer");

    try {
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(context.device(), buffer_, &requirements);
        allocationSize_ = requirements.size;

        const auto& memory = context.deviceInfo().memoryProperties;
        std::uint32_t selectedType = UINT32_MAX;
        std::uint32_t selectedScore = 0;

        for (std::uint32_t index = 0; index < memory.memoryTypeCount; ++index) {
            if ((requirements.memoryTypeBits & (1U << index)) == 0U) continue;
            const auto flags = memory.memoryTypes[index].propertyFlags;
            if ((flags & requiredProperties) != requiredProperties) continue;
            if ((flags & excludedProperties) != 0U) continue;

            const VkMemoryPropertyFlags discouraged =
                VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
                VK_MEMORY_PROPERTY_PROTECTED_BIT;
            if ((flags & discouraged & ~requiredProperties) != 0U) continue;

            const auto score = bitCount(flags & preferredProperties);
            if (selectedType == UINT32_MAX || score > selectedScore) {
                selectedType = index;
                selectedScore = score;
            }
        }

        if (selectedType == UINT32_MAX) {
            throw std::runtime_error(
                "No compatible Vulkan memory type satisfies required flags."
            );
        }

        memoryTypeIndex_ = selectedType;
        memoryProperties_ = memory.memoryTypes[selectedType].propertyFlags;

        VkMemoryAllocateInfo allocationInfo{};
        allocationInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocationInfo.allocationSize = allocationSize_;
        allocationInfo.memoryTypeIndex = memoryTypeIndex_;

        checkVk(vkAllocateMemory(context.device(), &allocationInfo, nullptr,
                                 &memory_),
                "vkAllocateMemory");
        checkVk(vkBindBufferMemory(context.device(), buffer_, memory_, 0),
                "vkBindBufferMemory");
    } catch (...) {
        vkDestroyBuffer(context.device(), buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(context.device(), memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
        }
        context_ = nullptr;
        throw;
    }
}

Buffer::~Buffer() {
    release();
}

Buffer::Buffer(Buffer&& other) noexcept {
    moveFrom(std::move(other));
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        release();
        moveFrom(std::move(other));
    }
    return *this;
}

void Buffer::moveFrom(Buffer&& other) noexcept {
    context_ = other.context_;
    buffer_ = other.buffer_;
    memory_ = other.memory_;
    size_ = other.size_;
    allocationSize_ = other.allocationSize_;
    usage_ = other.usage_;
    memoryTypeIndex_ = other.memoryTypeIndex_;
    memoryProperties_ = other.memoryProperties_;

    other.context_ = nullptr;
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.size_ = 0;
    other.allocationSize_ = 0;
    other.usage_ = 0;
    other.memoryTypeIndex_ = UINT32_MAX;
    other.memoryProperties_ = 0;
}

void Buffer::release() noexcept {
    if (context_ != nullptr && context_->device() != VK_NULL_HANDLE) {
        if (buffer_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(context_->device(), buffer_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(context_->device(), memory_, nullptr);
        }
    }
    context_ = nullptr;
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    size_ = 0;
    allocationSize_ = 0;
    usage_ = 0;
    memoryTypeIndex_ = UINT32_MAX;
    memoryProperties_ = 0;
}

void Buffer::validateTransferRange(const VkDeviceSize offset,
                                   const VkDeviceSize byteCount) const {
    if (context_ == nullptr || buffer_ == VK_NULL_HANDLE ||
        memory_ == VK_NULL_HANDLE) {
        throw std::logic_error("Operation on an empty or moved-from Buffer.");
    }
    if (offset > size_ || byteCount > size_ - offset) {
        throw std::out_of_range("Buffer access exceeds the logical buffer size.");
    }
}

void Buffer::validateRange(const VkDeviceSize offset,
                           const VkDeviceSize byteCount) const {
    validateTransferRange(offset, byteCount);
    if (byteCount == 0U) return;
    if ((memoryProperties_ & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0U) {
        throw std::logic_error("Buffer memory is not host-visible.");
    }
}

void Buffer::synchronizeRange(const VkDeviceSize offset,
                              const VkDeviceSize byteCount,
                              const bool invalidate) const {
    if (byteCount == 0U ||
        (memoryProperties_ & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U) {
        return;
    }

    const VkDeviceSize atom =
        context_->deviceInfo().properties.limits.nonCoherentAtomSize;
    if (atom == 0U) {
        throw std::runtime_error("Device reported an invalid nonCoherentAtomSize.");
    }

    const VkDeviceSize rangeStart = alignDown(offset, atom);
    const VkDeviceSize requestedEnd = offset + byteCount;
    const VkDeviceSize rangeEnd = std::min(alignUp(requestedEnd, atom),
                                           allocationSize_);

    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory_;
    range.offset = rangeStart;
    range.size = rangeEnd == allocationSize_
                     ? VK_WHOLE_SIZE
                     : rangeEnd - rangeStart;

    const VkResult result = invalidate
        ? vkInvalidateMappedMemoryRanges(context_->device(), 1, &range)
        : vkFlushMappedMemoryRanges(context_->device(), 1, &range);
    checkVk(result, invalidate ? "vkInvalidateMappedMemoryRanges"
                               : "vkFlushMappedMemoryRanges");
}

void Buffer::write(const void* source, const VkDeviceSize byteCount,
                   const VkDeviceSize offset) {
    validateRange(offset, byteCount);
    if (byteCount == 0U) return;
    if (source == nullptr) {
        throw std::invalid_argument("Buffer::write source must not be null.");
    }
    if (byteCount > static_cast<VkDeviceSize>(
                        std::numeric_limits<std::size_t>::max())) {
        throw std::length_error("Buffer::write size exceeds host size_t.");
    }

    void* mapped = nullptr;
    checkVk(vkMapMemory(context_->device(), memory_, 0, VK_WHOLE_SIZE, 0,
                        &mapped),
            "vkMapMemory(write)");
    std::memcpy(static_cast<unsigned char*>(mapped) + offset, source,
                static_cast<std::size_t>(byteCount));
    try {
        synchronizeRange(offset, byteCount, false);
    } catch (...) {
        vkUnmapMemory(context_->device(), memory_);
        throw;
    }
    vkUnmapMemory(context_->device(), memory_);
}

void Buffer::read(void* destination, const VkDeviceSize byteCount,
                  const VkDeviceSize offset) const {
    validateRange(offset, byteCount);
    if (byteCount == 0U) return;
    if (destination == nullptr) {
        throw std::invalid_argument("Buffer::read destination must not be null.");
    }
    if (byteCount > static_cast<VkDeviceSize>(
                        std::numeric_limits<std::size_t>::max())) {
        throw std::length_error("Buffer::read size exceeds host size_t.");
    }

    void* mapped = nullptr;
    checkVk(vkMapMemory(context_->device(), memory_, 0, VK_WHOLE_SIZE, 0,
                        &mapped),
            "vkMapMemory(read)");
    try {
        synchronizeRange(offset, byteCount, true);
        std::memcpy(destination,
                    static_cast<const unsigned char*>(mapped) + offset,
                    static_cast<std::size_t>(byteCount));
    } catch (...) {
        vkUnmapMemory(context_->device(), memory_);
        throw;
    }
    vkUnmapMemory(context_->device(), memory_);
}

void Buffer::copyTo(
    Buffer& destination,
    const VkDeviceSize byteCount,
    const VkDeviceSize sourceOffset,
    const VkDeviceSize destinationOffset,
    const VkPipelineStageFlags sourceStage,
    const VkAccessFlags sourceAccess,
    const VkPipelineStageFlags destinationStage,
    const VkAccessFlags destinationAccess
) const {
    validateTransferRange(sourceOffset, byteCount);
    destination.validateTransferRange(destinationOffset, byteCount);

    if (context_ != destination.context_) {
        throw std::invalid_argument(
            "Buffer copies require both buffers to belong to the same VulkanContext."
        );
    }
    if ((usage_ & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) == 0U) {
        throw std::logic_error("Source buffer lacks VK_BUFFER_USAGE_TRANSFER_SRC_BIT.");
    }
    if ((destination.usage_ & VK_BUFFER_USAGE_TRANSFER_DST_BIT) == 0U) {
        throw std::logic_error("Destination buffer lacks VK_BUFFER_USAGE_TRANSFER_DST_BIT.");
    }
    if (byteCount == 0U) {
        return;
    }

    if ((sourceOffset & 3U) != 0U ||
        (destinationOffset & 3U) != 0U ||
        (byteCount & 3U) != 0U) {
        throw std::invalid_argument(
            "Vulkan buffer-copy offsets and size must be multiples of four bytes."
        );
    }
    if (buffer_ == destination.buffer_) {
        throw std::invalid_argument(
            "Source and destination must be different VkBuffer objects."
        );
    }

    VkBufferCopy region{};
    region.srcOffset = sourceOffset;
    region.dstOffset = destinationOffset;
    region.size = byteCount;

    context_->copyBuffer(
        buffer_, destination.buffer_, region,
        sourceStage, sourceAccess,
        destinationStage, destinationAccess
    );
}

VkBuffer Buffer::handle() const noexcept { return buffer_; }
VkDeviceSize Buffer::size() const noexcept { return size_; }
VkDeviceSize Buffer::allocationSize() const noexcept { return allocationSize_; }
std::uint32_t Buffer::memoryTypeIndex() const noexcept { return memoryTypeIndex_; }
VkMemoryPropertyFlags Buffer::memoryProperties() const noexcept {
    return memoryProperties_;
}

} // namespace ace
