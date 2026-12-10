#include "ace/profiler.hpp"
#include "ace/error.hpp"

#include <chrono>
#include <limits>
#include <stdexcept>

namespace ace {

GpuProfiler::GpuProfiler(VulkanContext& context)
    : context_(&context),
      timestampValidBits_(context.deviceInfo().computeQueue.timestampValidBits),
      timestampPeriodNanoseconds_(
          static_cast<double>(
              context.deviceInfo().properties.limits.timestampPeriod
          )
      ) {
    if (context.device() == VK_NULL_HANDLE) {
        throw std::invalid_argument("GpuProfiler requires an initialized VulkanContext.");
    }

    if (timestampValidBits_ == 0U) {
        return;
    }
    if (!(timestampPeriodNanoseconds_ > 0.0)) {
        throw std::runtime_error("Device reported an invalid timestampPeriod.");
    }

    VkQueryPoolCreateInfo queryInfo{};
    queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = 2;

    checkVk(
        vkCreateQueryPool(context.device(), &queryInfo, nullptr, &queryPool_),
        "vkCreateQueryPool(timestamp)"
    );
}

GpuProfiler::~GpuProfiler() {
    if (context_ != nullptr && context_->device() != VK_NULL_HANDLE &&
        queryPool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(context_->device(), queryPool_, nullptr);
    }
    queryPool_ = VK_NULL_HANDLE;
    context_ = nullptr;
}

bool GpuProfiler::gpuTimestampsAvailable() const noexcept {
    return queryPool_ != VK_NULL_HANDLE && timestampValidBits_ != 0U;
}

ProfileResult GpuProfiler::measure(
    const std::function<void(VkCommandBuffer)>& record
) {
    if (context_ == nullptr || context_->device() == VK_NULL_HANDLE) {
        throw std::logic_error("GpuProfiler context is unavailable.");
    }
    if (!record) {
        throw std::invalid_argument("Profiler recording callback must not be empty.");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    ProfileResult result{};
    result.gpuTimestampsAvailable = gpuTimestampsAvailable();

    const auto cpuStart = std::chrono::steady_clock::now();

    if (result.gpuTimestampsAvailable) {
        context_->submitCommands([&](const VkCommandBuffer commandBuffer) {
            vkCmdResetQueryPool(commandBuffer, queryPool_, 0, 2);
            vkCmdWriteTimestamp(
                commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                queryPool_, 0
            );
            record(commandBuffer);
            vkCmdWriteTimestamp(
                commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                queryPool_, 1
            );
        });
    } else {
        context_->submitCommands(record);
    }

    const auto cpuEnd = std::chrono::steady_clock::now();
    result.cpuSubmitAndWaitNanoseconds =
        std::chrono::duration<double, std::nano>(cpuEnd - cpuStart).count();

    if (result.gpuTimestampsAvailable) {
        std::uint64_t timestamps[2] = {0, 0};
        checkVk(
            vkGetQueryPoolResults(
                context_->device(), queryPool_, 0, 2,
                sizeof(timestamps), timestamps, sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT
            ),
            "vkGetQueryPoolResults(timestamp)"
        );

        const std::uint64_t delta = timestampValidBits_ >= 64U
            ? timestamps[1] - timestamps[0]
            : (timestamps[1] - timestamps[0]) &
                ((std::uint64_t{1} << timestampValidBits_) - 1U);

        result.gpuNanoseconds =
            static_cast<double>(delta) * timestampPeriodNanoseconds_;
    }

    return result;
}

} // namespace ace
