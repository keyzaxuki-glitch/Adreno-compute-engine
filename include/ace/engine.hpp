#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ace/dispatch.hpp"

#ifndef ACE_DEVELOPMENT_MODE
#define ACE_DEVELOPMENT_MODE 0
#endif

namespace ace {

namespace detail {
struct EngineState;
struct SubmissionState;
}

class Buffer;
class ComputePipeline;

struct EngineOptions {
    // Development builds request the Khronos validation layer when available.
    bool enableValidation = ACE_DEVELOPMENT_MODE != 0;
    bool requireValidation = false;
    bool enableDebugUtils = true;
};


// Move-only handle for queued GPU work. Each in-flight submission retains
// the engine context, pipeline, descriptor snapshot, and bound buffers until
// its fence signals. wait() and destruction therefore preserve resource safety.
class Submission final {
public:
    Submission() noexcept = default;
    ~Submission();

    Submission(Submission&& other) noexcept;
    Submission& operator=(Submission&& other) noexcept;

    Submission(const Submission&) = delete;
    Submission& operator=(const Submission&) = delete;

    // Blocks until GPU completion. Repeated calls are harmless.
    void wait();

    // Non-blocking fence poll. Completed submissions release their retained
    // descriptor snapshot and GPU resources immediately.
    bool isComplete();

    // True while this object owns a submission, including after completion.
    bool valid() const noexcept;

private:
    friend class ComputeKernel;
    explicit Submission(std::unique_ptr<detail::SubmissionState> state) noexcept;

    std::unique_ptr<detail::SubmissionState> state_;
};

struct DeviceSummary {
    std::string name;
    std::string driverName;
    std::string driverInfo;
    std::uint32_t vendorId = 0;
    std::uint32_t deviceId = 0;
    std::uint32_t apiVersion = 0;
    std::uint32_t maxComputeSharedMemoryBytes = 0;
    std::array<std::uint32_t, 3> maxComputeWorkGroupCount{};
    std::array<std::uint32_t, 3> maxComputeWorkGroupSize{};
    std::uint32_t maxComputeWorkGroupInvocations = 0;
    std::uint32_t maxPushConstantsBytes = 0;
    std::uint64_t maxStorageBufferBytes = 0;
    std::uint32_t computeQueueFamilyIndex = 0;
    std::uint32_t computeQueueCount = 0;
    std::uint32_t timestampValidBits = 0;
    bool gpuTimestampsAvailable = false;
    bool validationLayerAvailable = false;
    bool validationEnabled = false;
    bool debugUtilsEnabled = false;
};

class StorageBuffer final {
public:
    ~StorageBuffer();
    StorageBuffer(StorageBuffer&& other) noexcept;
    StorageBuffer& operator=(StorageBuffer&& other) noexcept;

    StorageBuffer(const StorageBuffer&) = delete;
    StorageBuffer& operator=(const StorageBuffer&) = delete;

    std::uint64_t sizeBytes() const noexcept;
    bool valid() const noexcept;

private:
    friend class Engine;
    friend class ComputeKernel;

    StorageBuffer(std::shared_ptr<detail::EngineState> state,
                  std::uint64_t sizeBytes);

    // implementation_ must be destroyed before state_ releases the Vulkan context.
    std::shared_ptr<detail::EngineState> state_;
    std::shared_ptr<Buffer> implementation_;
    std::uint64_t sizeBytes_ = 0;
};

class ComputeKernel final {
public:
    ~ComputeKernel();
    ComputeKernel(ComputeKernel&& other) noexcept;
    ComputeKernel& operator=(ComputeKernel&& other) noexcept;

    ComputeKernel(const ComputeKernel&) = delete;
    ComputeKernel& operator=(const ComputeKernel&) = delete;

    void bindStorageBuffer(std::uint32_t binding, const StorageBuffer& buffer);
    void dispatch(DispatchSize groups,
                  const void* pushConstants = nullptr,
                  std::uint32_t pushConstantBytes = 0);

    // Records all commands into one command buffer and submits once.
    // Execution is synchronous.
    void dispatchBatch(const std::vector<DispatchCommand>& commands);

    // Queues a dispatch and returns immediately. Each submission snapshots
    // descriptor bindings and retains every referenced buffer until completion.
    Submission dispatchAsync(DispatchSize groups,
                             const void* pushConstants = nullptr,
                             std::uint32_t pushConstantBytes = 0);
    Submission dispatchBatchAsync(
        const std::vector<DispatchCommand>& commands
    );

private:
    friend class Engine;

    ComputeKernel(std::shared_ptr<detail::EngineState> state,
                  const std::string& spirvPath,
                  std::vector<std::uint32_t> storageBindings,
                  std::uint32_t pushConstantBytes);

    std::shared_ptr<detail::EngineState> state_;
    std::shared_ptr<ComputePipeline> implementation_;
};

class Engine final {
public:
    explicit Engine(const EngineOptions& options = {});
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    DeviceSummary deviceSummary() const;
    StorageBuffer createStorageBuffer(std::uint64_t sizeBytes) const;
    ComputeKernel createKernel(const std::string& spirvPath,
                               std::vector<std::uint32_t> storageBindings,
                               std::uint32_t pushConstantBytes = 0) const;

    // Upload/readback use internal host-visible staging buffers. Transfers are
    // synchronous and require 4-byte-aligned offsets and byte counts.
    void upload(StorageBuffer& destination, const void* source,
                std::uint64_t byteCount, std::uint64_t destinationOffset = 0) const;
    void download(const StorageBuffer& source, void* destination,
                  std::uint64_t byteCount, std::uint64_t sourceOffset = 0) const;

    // Synchronous device-to-device copy. ACE inserts broad memory dependencies
    // around the transfer so prior GPU writes are visible and later GPU/host
    // consumers observe the copied range. Offsets and size must be 4-byte aligned.
    void copy(const StorageBuffer& destination, const StorageBuffer& source,
              std::uint64_t byteCount, std::uint64_t sourceOffset = 0,
              std::uint64_t destinationOffset = 0) const;

private:
    std::shared_ptr<detail::EngineState> state_;
};

} // namespace ace
