#include "ace/engine.hpp"

#include "ace/buffer.hpp"
#include "ace/compute_pipeline.hpp"
#include "ace/vulkan_context.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ace::detail {

struct EngineState {
    explicit EngineState(const VulkanContextOptions& options)
        : context(options) {}

    VulkanContext context;
};

struct SubmissionState {
    std::shared_ptr<EngineState> engine;
    std::shared_ptr<ComputePipeline> pipeline;
    std::shared_ptr<void> descriptorLifetime;
    VulkanSubmission pending;
    bool completed = false;
};

} // namespace ace::detail

namespace ace {

Submission::Submission(
    std::unique_ptr<detail::SubmissionState> state
) noexcept
    : state_(std::move(state)) {}

Submission::~Submission() = default;
Submission::Submission(Submission&& other) noexcept = default;
Submission& Submission::operator=(Submission&& other) noexcept = default;

void Submission::wait() {
    if (!state_ || state_->completed) return;
    state_->pending.wait();
    state_->completed = true;
    state_->descriptorLifetime.reset();
}

bool Submission::isComplete() {
    if (!state_ || state_->completed) return true;
    if (!state_->pending.isComplete()) return false;
    state_->completed = true;
    state_->descriptorLifetime.reset();
    return true;
}

bool Submission::valid() const noexcept {
    return state_ != nullptr;
}

namespace {

void validateRange(std::uint64_t total, std::uint64_t offset,
                   std::uint64_t byteCount, const char* operation) {
    if (offset > total || byteCount > total - offset) {
        throw std::out_of_range(std::string(operation) +
                                " range exceeds the storage buffer.");
    }
    if ((offset & 3U) != 0U || (byteCount & 3U) != 0U) {
        throw std::invalid_argument(std::string(operation) +
                                    " requires 4-byte-aligned offsets and sizes.");
    }
}

void validateBufferOwner(const std::shared_ptr<detail::EngineState>& expected,
                         const std::shared_ptr<detail::EngineState>& actual,
                         const char* operation) {
    if (!expected || expected != actual) {
        throw std::invalid_argument(std::string(operation) +
                                    " buffer belongs to a different ACE engine.");
    }
}

} // namespace

StorageBuffer::StorageBuffer(std::shared_ptr<detail::EngineState> state,
                             const std::uint64_t sizeBytes)
    : state_(std::move(state)), sizeBytes_(sizeBytes) {
    if (!state_) {
        throw std::invalid_argument("StorageBuffer requires a valid engine.");
    }
    if (sizeBytes_ == 0U ||
        sizeBytes_ > state_->context.deviceInfo().properties.limits.maxStorageBufferRange) {
        throw std::out_of_range("StorageBuffer size is zero or exceeds the device limit.");
    }

    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    implementation_ = std::make_shared<Buffer>(
        state_->context, static_cast<VkDeviceSize>(sizeBytes_), usage,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
}

StorageBuffer::~StorageBuffer() = default;

StorageBuffer::StorageBuffer(StorageBuffer&& other) noexcept
    : state_(std::move(other.state_)),
      implementation_(std::move(other.implementation_)),
      sizeBytes_(other.sizeBytes_) {
    other.sizeBytes_ = 0;
}

StorageBuffer& StorageBuffer::operator=(StorageBuffer&& other) noexcept {
    if (this != &other) {
        implementation_.reset();
        state_.reset();
        state_ = std::move(other.state_);
        implementation_ = std::move(other.implementation_);
        sizeBytes_ = other.sizeBytes_;
        other.sizeBytes_ = 0;
    }
    return *this;
}

std::uint64_t StorageBuffer::sizeBytes() const noexcept {
    return sizeBytes_;
}

bool StorageBuffer::valid() const noexcept {
    return state_ != nullptr && implementation_ != nullptr &&
           implementation_->handle() != VK_NULL_HANDLE;
}

ComputeKernel::ComputeKernel(
    std::shared_ptr<detail::EngineState> state,
    const std::string& spirvPath,
    std::vector<std::uint32_t> storageBindings,
    const std::uint32_t pushConstantBytes)
    : state_(std::move(state)) {
    if (!state_) {
        throw std::invalid_argument("ComputeKernel requires a valid engine.");
    }
    implementation_ = std::make_shared<ComputePipeline>(
        state_->context, spirvPath, std::move(storageBindings), pushConstantBytes
    );
}

ComputeKernel::~ComputeKernel() = default;

ComputeKernel::ComputeKernel(ComputeKernel&& other) noexcept
    : state_(std::move(other.state_)),
      implementation_(std::move(other.implementation_)) {}

ComputeKernel& ComputeKernel::operator=(ComputeKernel&& other) noexcept {
    if (this != &other) {
        implementation_.reset();
        state_.reset();
        state_ = std::move(other.state_);
        implementation_ = std::move(other.implementation_);
    }
    return *this;
}

void ComputeKernel::bindStorageBuffer(const std::uint32_t binding,
                                      const StorageBuffer& buffer) {
    if (!implementation_) {
        throw std::logic_error("ComputeKernel is empty.");
    }
    if (!buffer.valid()) {
        throw std::invalid_argument("Cannot bind an empty storage buffer.");
    }
    validateBufferOwner(state_, buffer.state_, "ComputeKernel");
    implementation_->bindStorageBuffer(binding, buffer.implementation_);
}

void ComputeKernel::dispatch(const DispatchSize groups,
                             const void* pushConstants,
                             const std::uint32_t pushConstantBytes) {
    dispatchBatch({DispatchCommand{groups, pushConstants, pushConstantBytes}});
}

void ComputeKernel::dispatchBatch(
    const std::vector<DispatchCommand>& commands
) {
    if (!implementation_) {
        throw std::logic_error("ComputeKernel is empty.");
    }
    if (commands.empty()) {
        throw std::invalid_argument("ComputeKernel::dispatchBatch requires at least one command.");
    }

    implementation_->dispatchBatch(commands);
}

Submission ComputeKernel::dispatchAsync(
    const DispatchSize groups,
    const void* pushConstants,
    const std::uint32_t pushConstantBytes
) {
    return dispatchBatchAsync({
        DispatchCommand{groups, pushConstants, pushConstantBytes}
    });
}

Submission ComputeKernel::dispatchBatchAsync(
    const std::vector<DispatchCommand>& commands
) {
    if (!implementation_) {
        throw std::logic_error("ComputeKernel is empty.");
    }
    if (commands.empty()) {
        throw std::invalid_argument(
            "ComputeKernel::dispatchBatchAsync requires at least one command."
        );
    }

    auto pipeline = implementation_;
    std::shared_ptr<void> descriptorLifetime;
    auto pending = pipeline->dispatchBatchAsync(commands, descriptorLifetime);

    auto submission = std::make_unique<detail::SubmissionState>();
    submission->engine = state_;
    submission->pipeline = std::move(pipeline);
    submission->descriptorLifetime = std::move(descriptorLifetime);
    submission->pending = std::move(pending);
    return Submission(std::move(submission));
}

Engine::Engine(const EngineOptions& options) {
    VulkanContextOptions contextOptions;
    contextOptions.enableValidation = options.enableValidation;
    contextOptions.requireValidation = options.requireValidation;
    contextOptions.enableDebugUtils = options.enableDebugUtils;
    state_ = std::make_shared<detail::EngineState>(contextOptions);
}

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

DeviceSummary Engine::deviceSummary() const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    const auto& info = state_->context.deviceInfo();
    DeviceSummary summary;
    summary.name = info.properties.deviceName;
    summary.driverName = info.driverName;
    summary.driverInfo = info.driverInfo;
    summary.vendorId = info.properties.vendorID;
    summary.deviceId = info.properties.deviceID;
    summary.apiVersion = info.properties.apiVersion;
    summary.maxComputeSharedMemoryBytes =
        info.properties.limits.maxComputeSharedMemorySize;
    for (std::uint32_t axis = 0; axis < 3U; ++axis) {
        summary.maxComputeWorkGroupCount[axis] =
            info.properties.limits.maxComputeWorkGroupCount[axis];
        summary.maxComputeWorkGroupSize[axis] =
            info.properties.limits.maxComputeWorkGroupSize[axis];
    }
    summary.maxComputeWorkGroupInvocations =
        info.properties.limits.maxComputeWorkGroupInvocations;
    summary.maxPushConstantsBytes =
        info.properties.limits.maxPushConstantsSize;
    summary.maxStorageBufferBytes =
        info.properties.limits.maxStorageBufferRange;
    summary.computeQueueFamilyIndex = info.computeQueue.familyIndex;
    summary.computeQueueCount = info.computeQueue.queueCount;
    summary.timestampValidBits = info.computeQueue.timestampValidBits;
    summary.gpuTimestampsAvailable = summary.timestampValidBits > 0U;
    const auto& diagnostics = state_->context.diagnostics();
    summary.validationLayerAvailable = diagnostics.validationLayerAvailable;
    summary.validationEnabled = diagnostics.validationEnabled;
    summary.debugUtilsEnabled = diagnostics.debugUtilsEnabled;
    return summary;
}

StorageBuffer Engine::createStorageBuffer(const std::uint64_t sizeBytes) const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    return StorageBuffer(state_, sizeBytes);
}

ComputeKernel Engine::createKernel(
    const std::string& spirvPath,
    std::vector<std::uint32_t> storageBindings,
    const std::uint32_t pushConstantBytes) const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    return ComputeKernel(state_, spirvPath, std::move(storageBindings),
                         pushConstantBytes);
}

void Engine::upload(StorageBuffer& destination, const void* source,
                    const std::uint64_t byteCount,
                    const std::uint64_t destinationOffset) const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    validateBufferOwner(state_, destination.state_, "Engine::upload");
    if (!destination.valid()) {
        throw std::invalid_argument("Engine::upload destination is empty.");
    }
    validateRange(destination.sizeBytes_, destinationOffset, byteCount,
                  "Engine::upload");
    if (byteCount == 0U) {
        return;
    }
    if (source == nullptr) {
        throw std::invalid_argument("Engine::upload source must not be null.");
    }
    if (byteCount > static_cast<std::uint64_t>(
                        std::numeric_limits<VkDeviceSize>::max())) {
        throw std::length_error("Engine::upload byte count exceeds VkDeviceSize.");
    }

    Buffer staging(state_->context, static_cast<VkDeviceSize>(byteCount),
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    staging.write(source, static_cast<VkDeviceSize>(byteCount));
    staging.copyTo(
        *destination.implementation_, static_cast<VkDeviceSize>(byteCount),
        0, static_cast<VkDeviceSize>(destinationOffset),
        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    );
}

void Engine::copy(const StorageBuffer& destination, const StorageBuffer& source,
                  const std::uint64_t byteCount,
                  const std::uint64_t sourceOffset,
                  const std::uint64_t destinationOffset) const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    validateBufferOwner(state_, source.state_, "Engine::copy source");
    validateBufferOwner(state_, destination.state_, "Engine::copy destination");
    if (!source.valid() || !destination.valid()) {
        throw std::invalid_argument("Engine::copy requires valid source and destination buffers.");
    }

    validateRange(source.sizeBytes_, sourceOffset, byteCount, "Engine::copy source");
    validateRange(destination.sizeBytes_, destinationOffset, byteCount,
                  "Engine::copy destination");
    if (byteCount == 0U) {
        return;
    }
    if (byteCount > static_cast<std::uint64_t>(
                        std::numeric_limits<VkDeviceSize>::max())) {
        throw std::length_error("Engine::copy byte count exceeds VkDeviceSize.");
    }
    if (source.implementation_.get() == destination.implementation_.get()) {
        throw std::invalid_argument(
            "Engine::copy requires distinct source and destination buffers."
        );
    }

    source.implementation_->copyTo(
        *destination.implementation_,
        static_cast<VkDeviceSize>(byteCount),
        static_cast<VkDeviceSize>(sourceOffset),
        static_cast<VkDeviceSize>(destinationOffset),
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
    );
}

void Engine::download(const StorageBuffer& source, void* destination,
                     const std::uint64_t byteCount,
                     const std::uint64_t sourceOffset) const {
    if (!state_) {
        throw std::logic_error("Engine is empty.");
    }
    validateBufferOwner(state_, source.state_, "Engine::download");
    if (!source.valid()) {
        throw std::invalid_argument("Engine::download source is empty.");
    }
    validateRange(source.sizeBytes_, sourceOffset, byteCount,
                  "Engine::download");
    if (byteCount == 0U) {
        return;
    }
    if (destination == nullptr) {
        throw std::invalid_argument("Engine::download destination must not be null.");
    }
    if (byteCount > static_cast<std::uint64_t>(
                        std::numeric_limits<VkDeviceSize>::max())) {
        throw std::length_error("Engine::download byte count exceeds VkDeviceSize.");
    }

    Buffer staging(state_->context, static_cast<VkDeviceSize>(byteCount),
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    source.implementation_->copyTo(
        staging, static_cast<VkDeviceSize>(byteCount),
        static_cast<VkDeviceSize>(sourceOffset), 0,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT
    );
    staging.read(destination, static_cast<VkDeviceSize>(byteCount));
}

} // namespace ace
