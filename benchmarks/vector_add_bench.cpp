#include "ace/benchmark_stats.hpp"
#include "ace/buffer.hpp"
#include "ace/compute_pipeline.hpp"
#include "ace/error.hpp"
#include "ace/profiler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_VECTOR_ADD_SPIRV_PATH
#error ACE_VECTOR_ADD_SPIRV_PATH must be defined by CMake.
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMicroseconds(const Clock::time_point start,
                           const Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

void printStats(const std::string& label, const std::vector<double>& values) {
    if (values.empty()) {
        std::cout << label << ": unavailable\n";
        return;
    }
    if (!ace::internal::allFinite(values)) {
        std::cout << label << ": invalid samples (non-finite)\n";
        return;
    }

    const auto bounds = std::minmax_element(values.begin(), values.end());
    const bool cvValid = ace::internal::cvDefined(values);
    const double cv = cvValid ? ace::internal::cvPercent(values) : 0.0;
    std::cout << label << " [us]"
              << " avg=" << ace::internal::mean(values)
              << " median=" << ace::internal::median(values)
              << " min=" << *bounds.first
              << " max=" << *bounds.second
              << " sd=" << ace::internal::sampleStdDev(values)
              << " cv=";
    if (cvValid) {
        std::cout << cv << '%';
    } else {
        std::cout << "N/A";
    }
    std::cout << " p95=" << ace::internal::p95(values)
              << " iqr=" << ace::internal::interquartileRange(values);
    if (cvValid && ace::internal::noiseHigh(cv, values.size())) {
        std::cout << " NOISE=HIGH";
    }
    std::cout << '\n';
}

} // namespace

int main() {
    try {
        ace::VulkanContext context;
        ace::GpuProfiler profiler(context);

        constexpr std::uint32_t elementCount = 262144;
        constexpr std::uint32_t localSize = 64;
        constexpr std::uint32_t warmupIterations = 3;
        constexpr std::uint32_t measuredIterations = 12;

        const VkDeviceSize byteCount =
            static_cast<VkDeviceSize>(elementCount) * sizeof(std::uint32_t);
        const auto hostProperties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        const auto preferredHostProperties =
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        std::vector<std::uint32_t> inputA(elementCount);
        std::vector<std::uint32_t> inputB(elementCount);
        std::vector<std::uint32_t> output(elementCount);
        std::vector<std::uint32_t> expected(elementCount);

        for (std::uint32_t i = 0; i < elementCount; ++i) {
            inputA[i] = i * 1664525U + 1013904223U;
            inputB[i] = i * 22695477U + 1U;
            expected[i] = inputA[i] + inputB[i];
        }

        ace::Buffer uploadA(
            context, byteCount, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            hostProperties, preferredHostProperties
        );
        ace::Buffer uploadB(
            context, byteCount, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            hostProperties, preferredHostProperties
        );

        const auto deviceInputUsage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ace::Buffer deviceA(
            context, byteCount, deviceInputUsage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        ace::Buffer deviceB(
            context, byteCount, deviceInputUsage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        ace::Buffer deviceC(
            context, byteCount,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        ace::Buffer readback(
            context, byteCount, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            hostProperties, preferredHostProperties
        );

        ace::ComputePipeline pipeline(
            context, ACE_VECTOR_ADD_SPIRV_PATH, {0, 1, 2},
            static_cast<std::uint32_t>(sizeof(std::uint32_t))
        );
        pipeline.bindStorageBuffer(0, deviceA);
        pipeline.bindStorageBuffer(1, deviceB);
        pipeline.bindStorageBuffer(2, deviceC);

        const std::uint32_t groupCount =
            (elementCount + localSize - 1U) / localSize;

        std::vector<double> uploadTimes;
        std::vector<double> gpuTimes;
        std::vector<double> submitTimes;
        std::vector<double> readbackTimes;
        std::vector<double> endToEndTimes;

        const auto runIteration = [&](const bool collect) {
            const auto totalStart = Clock::now();

            const auto uploadStart = Clock::now();
            uploadA.write(inputA.data(), byteCount);
            uploadB.write(inputB.data(), byteCount);

            uploadA.copyTo(
                deviceA, byteCount, 0, 0,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT
            );
            uploadB.copyTo(
                deviceB, byteCount, 0, 0,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT
            );
            const auto uploadEnd = Clock::now();

            const auto profile = profiler.measure(
                [&](const VkCommandBuffer commandBuffer) {
                    pipeline.recordDispatch(
                        commandBuffer, groupCount, 1, 1, &elementCount,
                        static_cast<std::uint32_t>(sizeof(elementCount))
                    );
                }
            );

            const auto readbackStart = Clock::now();
            deviceC.copyTo(
                readback, byteCount, 0, 0,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_HOST_READ_BIT
            );
            readback.read(output.data(), byteCount);
            const auto readbackEnd = Clock::now();
            const auto totalEnd = Clock::now();

            if (output != expected) {
                const auto mismatch = std::mismatch(
                    output.begin(), output.end(), expected.begin()
                );
                const auto index = static_cast<std::size_t>(
                    std::distance(output.begin(), mismatch.first)
                );
                throw std::runtime_error(
                    "Benchmark correctness mismatch at index " +
                    std::to_string(index)
                );
            }

            if (collect) {
                uploadTimes.push_back(elapsedMicroseconds(uploadStart, uploadEnd));
                submitTimes.push_back(
                    profile.cpuSubmitAndWaitNanoseconds / 1000.0
                );
                readbackTimes.push_back(
                    elapsedMicroseconds(readbackStart, readbackEnd)
                );
                endToEndTimes.push_back(
                    elapsedMicroseconds(totalStart, totalEnd)
                );
                if (profile.gpuTimestampsAvailable) {
                    gpuTimes.push_back(profile.gpuNanoseconds / 1000.0);
                }
            }
        };

        for (std::uint32_t i = 0; i < warmupIterations; ++i) {
            runIteration(false);
        }
        for (std::uint32_t i = 0; i < measuredIterations; ++i) {
            runIteration(true);
        }

        std::cout << "ACE vector-add benchmark\n"
                  << "Device: " << context.deviceInfo().properties.deviceName
                  << '\n'
                  << "Driver: " << context.deviceInfo().driverName << ' '
                  << context.deviceInfo().driverInfo << '\n'
                  << "Elements: " << elementCount << '\n'
                  << "Bytes per buffer: " << byteCount << '\n'
                  << "Local size: " << localSize << '\n'
                  << "Workgroups: " << groupCount << '\n'
                  << "Warm-up iterations: " << warmupIterations << '\n'
                  << "Measured iterations: " << measuredIterations << '\n'
                  << "GPU timestamps: "
                  << (profiler.gpuTimestampsAvailable() ? "available" : "unavailable")
                  << '\n'
                  << "Timestamp valid bits: "
                  << context.deviceInfo().computeQueue.timestampValidBits << '\n'
                  << "Timestamp period [ns]: "
                  << context.deviceInfo().properties.limits.timestampPeriod << '\n'
                  << "GPU scope: command interval (barriers + bind + dispatch)\n"
                  << "CPU submit scope: record + submit + fence wait + query retrieval\n"
                  << "End-to-end scope: upload + GPU + readback (excludes CPU validation)\n"
                  << "Correctness: exact uint32_t match\n";

        std::cout << std::fixed << std::setprecision(2);
        printStats("Upload", uploadTimes);
        printStats("GPU command interval", gpuTimes);
        printStats("CPU submit + wait", submitTimes);
        printStats("Readback", readbackTimes);
        printStats("End-to-end", endToEndTimes);
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Vector-add benchmark failed: " << error.what() << '\n';
    }
    return 1;
}
