#pragma once

#include "ace/vulkan_context.hpp"

#include <cstdint>
#include <functional>
#include <mutex>

namespace ace {

struct ProfileResult {
    bool gpuTimestampsAvailable = false;
    double gpuNanoseconds = 0.0;
    double cpuSubmitAndWaitNanoseconds = 0.0;
};

// Measures one command-buffer interval. GPU time includes all commands recorded
// by the callback; CPU time includes recording, queue submission, fence wait,
// and timestamp-result retrieval.
class GpuProfiler {
public:
    explicit GpuProfiler(VulkanContext& context);
    ~GpuProfiler();

    GpuProfiler(const GpuProfiler&) = delete;
    GpuProfiler& operator=(const GpuProfiler&) = delete;
    GpuProfiler(GpuProfiler&&) = delete;
    GpuProfiler& operator=(GpuProfiler&&) = delete;

    bool gpuTimestampsAvailable() const noexcept;

    ProfileResult measure(
        const std::function<void(VkCommandBuffer)>& record
    );

private:
    VulkanContext* context_ = nullptr;
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    std::uint32_t timestampValidBits_ = 0;
    double timestampPeriodNanoseconds_ = 0.0;
    std::mutex mutex_{};
};

} // namespace ace
