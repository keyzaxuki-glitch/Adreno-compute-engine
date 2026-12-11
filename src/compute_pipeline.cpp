#include "ace/compute_pipeline.hpp"
#include "ace/error.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace ace {
namespace {

std::vector<std::uint32_t> readSpirv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Unable to open SPIR-V file: " + path);
    }

    const std::streamoff end = file.tellg();
    if (end < static_cast<std::streamoff>(5U * sizeof(std::uint32_t)) ||
        (end % static_cast<std::streamoff>(sizeof(std::uint32_t))) != 0) {
        throw std::runtime_error(
            "SPIR-V file has an invalid size (must contain at least five "
            "32-bit words): " + path
        );
    }

    const auto byteCount = static_cast<std::uint64_t>(end);
    if (byteCount > static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max())) {
        throw std::length_error("SPIR-V file exceeds host addressable size.");
    }

    std::vector<std::uint32_t> words(
        static_cast<std::size_t>(byteCount / sizeof(std::uint32_t))
    );

    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(words.data()),
              static_cast<std::streamsize>(byteCount));
    if (!file) {
        throw std::runtime_error("Failed to read complete SPIR-V file: " + path);
    }

    constexpr std::uint32_t spirvMagic = 0x07230203U;
    if (words.front() != spirvMagic) {
        throw std::runtime_error("Invalid SPIR-V magic number: " + path);
    }
    return words;
}

} // namespace

ComputePipeline::ComputePipeline(
    VulkanContext& context,
    const std::string& spirvPath,
    std::vector<std::uint32_t> storageBindings,
    const std::uint32_t pushConstantSize
)
    : context_(&context),
      storageBindings_(std::move(storageBindings)),
      pushConstantSize_(pushConstantSize) {
    if (context.device() == VK_NULL_HANDLE) {
        throw std::invalid_argument("ComputePipeline requires an initialized context.");
    }
    if (storageBindings_.empty()) {
        throw std::invalid_argument(
            "At least one storage-buffer descriptor binding is required."
        );
    }
    if ((pushConstantSize_ & 3U) != 0U) {
        throw std::invalid_argument("Push-constant size must be a multiple of four.");
    }
    if (pushConstantSize_ >
        context.deviceInfo().properties.limits.maxPushConstantsSize) {
        throw std::out_of_range("Push-constant size exceeds the device limit.");
    }

    std::sort(storageBindings_.begin(), storageBindings_.end());
    if (std::adjacent_find(storageBindings_.begin(), storageBindings_.end()) !=
        storageBindings_.end()) {
        throw std::invalid_argument("Storage-buffer binding numbers must be unique.");
    }

    const auto& limits = context.deviceInfo().properties.limits;
    const auto maxPerStage = limits.maxPerStageDescriptorStorageBuffers;
    const auto maxPerSet = limits.maxDescriptorSetStorageBuffers;
    if (storageBindings_.size() > maxPerStage ||
        storageBindings_.size() > maxPerSet) {
        throw std::out_of_range(
            "Storage-buffer descriptor count exceeds a physical-device limit."
        );
    }

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    try {
        std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
        layoutBindings.reserve(storageBindings_.size());

        for (const auto binding : storageBindings_) {
            VkDescriptorSetLayoutBinding entry{};
            entry.binding = binding;
            entry.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            entry.descriptorCount = 1;
            entry.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            layoutBindings.push_back(entry);
        }

        VkDescriptorSetLayoutCreateInfo setLayoutInfo{};
        setLayoutInfo.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setLayoutInfo.bindingCount =
            static_cast<std::uint32_t>(layoutBindings.size());
        setLayoutInfo.pBindings = layoutBindings.data();

        checkVk(
            vkCreateDescriptorSetLayout(
                context.device(), &setLayoutInfo, nullptr, &descriptorSetLayout_
            ),
            "vkCreateDescriptorSetLayout"
        );

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = pushConstantSize_;

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout_;
        if (pushConstantSize_ > 0U) {
            pipelineLayoutInfo.pushConstantRangeCount = 1;
            pipelineLayoutInfo.pPushConstantRanges = &pushRange;
        }

        checkVk(
            vkCreatePipelineLayout(
                context.device(), &pipelineLayoutInfo, nullptr, &pipelineLayout_
            ),
            "vkCreatePipelineLayout"
        );

        const auto code = readSpirv(spirvPath);
        VkShaderModuleCreateInfo shaderInfo{};
        shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shaderInfo.codeSize = code.size() * sizeof(std::uint32_t);
        shaderInfo.pCode = code.data();

        checkVk(
            vkCreateShaderModule(
                context.device(), &shaderInfo, nullptr, &shaderModule
            ),
            "vkCreateShaderModule"
        );

        VkPipelineShaderStageCreateInfo stageInfo{};
        stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stageInfo.module = shaderModule;
        stageInfo.pName = "main";

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = stageInfo;
        pipelineInfo.layout = pipelineLayout_;

        checkVk(
            vkCreateComputePipelines(
                context.device(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
                &pipeline_
            ),
            "vkCreateComputePipelines"
        );

        vkDestroyShaderModule(context.device(), shaderModule, nullptr);
        shaderModule = VK_NULL_HANDLE;

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount =
            static_cast<std::uint32_t>(storageBindings_.size());

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;

        checkVk(
            vkCreateDescriptorPool(
                context.device(), &poolInfo, nullptr, &descriptorPool_
            ),
            "vkCreateDescriptorPool"
        );

        VkDescriptorSetAllocateInfo setAllocateInfo{};
        setAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        setAllocateInfo.descriptorPool = descriptorPool_;
        setAllocateInfo.descriptorSetCount = 1;
        setAllocateInfo.pSetLayouts = &descriptorSetLayout_;

        checkVk(
            vkAllocateDescriptorSets(
                context.device(), &setAllocateInfo, &descriptorSet_
            ),
            "vkAllocateDescriptorSets"
        );
    } catch (...) {
        if (shaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(context.device(), shaderModule, nullptr);
        }
        release();
        throw;
    }
}

ComputePipeline::~ComputePipeline() {
    release();
}

void ComputePipeline::release() noexcept {
    if (context_ != nullptr && context_->device() != VK_NULL_HANDLE) {
        const VkDevice device = context_->device();
        if (pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline_, nullptr);
        }
        if (descriptorPool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, descriptorPool_, nullptr);
        }
        if (pipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, pipelineLayout_, nullptr);
        }
        if (descriptorSetLayout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, descriptorSetLayout_, nullptr);
        }
    }

    pipeline_ = VK_NULL_HANDLE;
    descriptorPool_ = VK_NULL_HANDLE;
    descriptorSet_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    descriptorSetLayout_ = VK_NULL_HANDLE;
    context_ = nullptr;
}

struct ComputePipeline::DescriptorSnapshot {
    VkDevice device = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<std::shared_ptr<Buffer>> buffers;

    ~DescriptorSnapshot() {
        if (device != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, pool, nullptr);
        }
    }
};

void ComputePipeline::bindStorageBuffer(
    const std::uint32_t binding,
    const Buffer& buffer,
    const VkDeviceSize offset,
    const VkDeviceSize requestedRange
) {
    std::lock_guard<std::mutex> lock(descriptorMutex_);
    bindStorageBufferLocked(binding, buffer, offset, requestedRange);
    retainedBuffers_.erase(binding);
}

void ComputePipeline::bindStorageBuffer(
    const std::uint32_t binding,
    std::shared_ptr<Buffer> buffer,
    const VkDeviceSize offset,
    const VkDeviceSize requestedRange
) {
    if (!buffer) {
        throw std::invalid_argument("Descriptor buffer shared pointer must not be null.");
    }
    std::lock_guard<std::mutex> lock(descriptorMutex_);
    bindStorageBufferLocked(binding, *buffer, offset, requestedRange);
    const VkDeviceSize range = requestedRange == VK_WHOLE_SIZE
        ? buffer->size_ - offset : requestedRange;
    retainedBuffers_[binding] = BoundBuffer{std::move(buffer), offset, range};
}

void ComputePipeline::bindStorageBufferLocked(
    const std::uint32_t binding,
    const Buffer& buffer,
    const VkDeviceSize offset,
    const VkDeviceSize requestedRange
) {
    if (context_ == nullptr || context_->device() == VK_NULL_HANDLE) {
        throw std::logic_error("ComputePipeline is empty or its context is unavailable.");
    }
    if (buffer.context_ != context_ || buffer.handle() == VK_NULL_HANDLE) {
        throw std::invalid_argument(
            "Descriptor buffer must belong to the pipeline's VulkanContext."
        );
    }
    if ((buffer.usage_ & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) == 0U) {
        throw std::invalid_argument(
            "Descriptor buffer lacks VK_BUFFER_USAGE_STORAGE_BUFFER_BIT."
        );
    }
    if (!std::binary_search(storageBindings_.begin(),
                            storageBindings_.end(), binding)) {
        throw std::out_of_range("Binding number is not present in the pipeline layout.");
    }
    if (offset > buffer.size_) {
        throw std::out_of_range("Descriptor offset exceeds the buffer size.");
    }

    const VkDeviceSize range = requestedRange == VK_WHOLE_SIZE
        ? buffer.size_ - offset
        : requestedRange;
    if (range == 0U || range > buffer.size_ - offset) {
        throw std::out_of_range("Descriptor range exceeds the buffer size.");
    }

    const VkDeviceSize alignment = context_->deviceInfo().properties.limits
        .minStorageBufferOffsetAlignment;
    if (alignment != 0U && (offset % alignment) != 0U) {
        throw std::invalid_argument(
            "Storage-buffer descriptor offset violates minStorageBufferOffsetAlignment."
        );
    }

    if (range >
        context_->deviceInfo().properties.limits.maxStorageBufferRange) {
        throw std::out_of_range("Descriptor range exceeds maxStorageBufferRange.");
    }

    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = buffer.handle();
    bufferInfo.offset = offset;
    bufferInfo.range = range;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = descriptorSet_;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufferInfo;

    vkUpdateDescriptorSets(context_->device(), 1, &write, 0, nullptr);
    boundBindings_.insert(binding);
}

std::shared_ptr<ComputePipeline::DescriptorSnapshot>
ComputePipeline::makeDescriptorSnapshot() {
    if (context_ == nullptr || context_->device() == VK_NULL_HANDLE) {
        throw std::logic_error("ComputePipeline is not initialized.");
    }
    if (boundBindings_.size() != storageBindings_.size()) {
        throw std::logic_error(
            "All storage-buffer descriptor bindings must be populated before dispatch."
        );
    }

    auto snapshot = std::make_shared<DescriptorSnapshot>();
    snapshot->device = context_->device();

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount =
        static_cast<std::uint32_t>(storageBindings_.size());

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    checkVk(
        vkCreateDescriptorPool(snapshot->device, &poolInfo, nullptr, &snapshot->pool),
        "vkCreateDescriptorPool(async snapshot)"
    );

    VkDescriptorSetAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocateInfo.descriptorPool = snapshot->pool;
    allocateInfo.descriptorSetCount = 1;
    allocateInfo.pSetLayouts = &descriptorSetLayout_;
    checkVk(
        vkAllocateDescriptorSets(snapshot->device, &allocateInfo, &snapshot->set),
        "vkAllocateDescriptorSets(async snapshot)"
    );

    std::vector<VkDescriptorBufferInfo> bufferInfos;
    std::vector<VkWriteDescriptorSet> writes;
    bufferInfos.reserve(storageBindings_.size());
    writes.reserve(storageBindings_.size());
    snapshot->buffers.reserve(storageBindings_.size());

    for (const std::uint32_t binding : storageBindings_) {
        const auto it = retainedBuffers_.find(binding);
        if (it == retainedBuffers_.end() || !it->second.buffer) {
            throw std::logic_error(
                "Asynchronous dispatch requires owning storage-buffer bindings."
            );
        }

        VkDescriptorBufferInfo info{};
        info.buffer = it->second.buffer->handle();
        info.offset = it->second.offset;
        info.range = it->second.range;
        bufferInfos.push_back(info);
        snapshot->buffers.push_back(it->second.buffer);

        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = snapshot->set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &bufferInfos.back();
        writes.push_back(write);
    }

    vkUpdateDescriptorSets(
        snapshot->device,
        static_cast<std::uint32_t>(writes.size()), writes.data(),
        0, nullptr
    );
    return snapshot;
}

void ComputePipeline::recordDispatch(
    const VkCommandBuffer commandBuffer,
    const std::uint32_t groupCountX,
    const std::uint32_t groupCountY,
    const std::uint32_t groupCountZ,
    const void* pushConstants,
    const std::uint32_t pushConstantBytes
) {
    if (boundBindings_.size() != storageBindings_.size()) {
        throw std::logic_error(
            "All storage-buffer descriptor bindings must be populated before dispatch."
        );
    }
    recordDispatchWithDescriptor(
        commandBuffer, descriptorSet_, groupCountX, groupCountY, groupCountZ,
        pushConstants, pushConstantBytes
    );
}

void ComputePipeline::recordDispatchWithDescriptor(
    const VkCommandBuffer commandBuffer,
    const VkDescriptorSet descriptorSet,
    const std::uint32_t groupCountX,
    const std::uint32_t groupCountY,
    const std::uint32_t groupCountZ,
    const void* pushConstants,
    const std::uint32_t pushConstantBytes
) {
    if (context_ == nullptr || pipeline_ == VK_NULL_HANDLE) {
        throw std::logic_error("ComputePipeline is not initialized.");
    }
    if (commandBuffer == VK_NULL_HANDLE) {
        throw std::invalid_argument("Command buffer must not be null.");
    }
    if (groupCountX == 0U || groupCountY == 0U || groupCountZ == 0U) {
        throw std::invalid_argument("Compute dispatch group counts must be nonzero.");
    }

    const auto& limits = context_->deviceInfo().properties.limits;
    if (groupCountX > limits.maxComputeWorkGroupCount[0] ||
        groupCountY > limits.maxComputeWorkGroupCount[1] ||
        groupCountZ > limits.maxComputeWorkGroupCount[2]) {
        throw std::out_of_range("Compute dispatch exceeds device workgroup-count limits.");
    }
    if (descriptorSet == VK_NULL_HANDLE) {
        throw std::invalid_argument("Compute dispatch descriptor set must not be null.");
    }
    if (pushConstantBytes != pushConstantSize_) {
        throw std::invalid_argument(
            "Push-constant byte count must exactly match the pipeline layout."
        );
    }
    if (pushConstantBytes > 0U && pushConstants == nullptr) {
        throw std::invalid_argument("Push-constant data pointer must not be null.");
    }

    // Publish CPU writes, transfer writes, and prior shader writes to this dispatch.
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask =
        VK_ACCESS_HOST_WRITE_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT |
        VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_HOST_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1, &before,
        0, nullptr,
        0, nullptr
    );

    vkCmdBindPipeline(
        commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_
    );
    vkCmdBindDescriptorSets(
        commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
        pipelineLayout_, 0, 1, &descriptorSet, 0, nullptr
    );

    if (pushConstantBytes > 0U) {
        vkCmdPushConstants(
            commandBuffer, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
            0, pushConstantBytes, pushConstants
        );
    }

    vkCmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);

    // Publish shader writes to subsequent host reads and transfer operations.
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    after.dstAccessMask =
        VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1, &after,
        0, nullptr,
        0, nullptr
    );
}

void ComputePipeline::dispatchBatch(
    const std::vector<DispatchCommand>& commands
) {
    std::lock_guard<std::mutex> lock(descriptorMutex_);
    if (context_ == nullptr) {
        throw std::logic_error("ComputePipeline is not initialized.");
    }
    if (commands.empty()) {
        throw std::invalid_argument("ComputePipeline::dispatchBatch requires at least one command.");
    }

    context_->submitCommands([&](const VkCommandBuffer commandBuffer) {
        for (const auto& command : commands) {
            recordDispatch(
                commandBuffer,
                command.groups.x, command.groups.y, command.groups.z,
                command.pushConstants, command.pushConstantBytes
            );
        }
    });
}

VulkanSubmission ComputePipeline::dispatchBatchAsync(
    const std::vector<DispatchCommand>& commands,
    std::shared_ptr<void>& descriptorLifetime
) {
    if (context_ == nullptr) {
        throw std::logic_error("ComputePipeline is not initialized.");
    }
    if (commands.empty()) {
        throw std::invalid_argument(
            "ComputePipeline::dispatchBatchAsync requires at least one command."
        );
    }

    std::shared_ptr<DescriptorSnapshot> snapshot;
    {
        std::lock_guard<std::mutex> lock(descriptorMutex_);
        snapshot = makeDescriptorSnapshot();
    }

    auto pending = context_->submitCommandsAsync(
        [this, snapshot, &commands](const VkCommandBuffer commandBuffer) {
            for (const auto& command : commands) {
                recordDispatchWithDescriptor(
                    commandBuffer, snapshot->set,
                    command.groups.x, command.groups.y, command.groups.z,
                    command.pushConstants, command.pushConstantBytes
                );
            }
        }
    );
    descriptorLifetime = std::move(snapshot);
    return pending;
}

void ComputePipeline::dispatch(
    const std::uint32_t groupCountX,
    const std::uint32_t groupCountY,
    const std::uint32_t groupCountZ,
    const void* pushConstants,
    const std::uint32_t pushConstantBytes
) {
    dispatchBatch({
        DispatchCommand{
            DispatchSize{groupCountX, groupCountY, groupCountZ},
            pushConstants,
            pushConstantBytes
        }
    });
}

} // namespace ace
