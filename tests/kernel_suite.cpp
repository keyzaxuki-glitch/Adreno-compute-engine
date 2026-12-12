#include "ace/buffer.hpp"
#include "ace/compute_pipeline.hpp"
#include "ace/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_COPY_SPIRV_PATH
#error ACE_COPY_SPIRV_PATH must be defined by CMake.
#endif
#ifndef ACE_REDUCTION_SPIRV_PATH
#error ACE_REDUCTION_SPIRV_PATH must be defined by CMake.
#endif
#ifndef ACE_MATMUL_SPIRV_PATH
#error ACE_MATMUL_SPIRV_PATH must be defined by CMake.
#endif
#ifndef ACE_MATMUL_TILED_8_SPIRV_PATH
#error ACE_MATMUL_TILED_8_SPIRV_PATH must be defined by CMake.
#endif
#ifndef ACE_MATMUL_TILED_SPIRV_PATH
#error ACE_MATMUL_TILED_SPIRV_PATH must be defined by CMake.
#endif
#ifndef ACE_MATMUL_TILED_32_SPIRV_PATH
#error ACE_MATMUL_TILED_32_SPIRV_PATH must be defined by CMake.
#endif
#ifdef ACE_HAS_MATMUL_REGISTER2X16
#ifndef ACE_MATMUL_REGISTER2X16_SPIRV_PATH
#error ACE_MATMUL_REGISTER2X16_SPIRV_PATH must be defined by CMake.
#endif
#endif

namespace {

constexpr std::uint32_t kVectorLocalSize = 64;

std::string matmulCapabilityIssue(const ace::VulkanContext& context,
                                  const std::uint32_t tileSize,
                                  const bool usesSharedMemory,
                                  const std::uint32_t groupsX,
                                  const std::uint32_t groupsY,
                                  const std::uint64_t sharedBytesOverride = 0U) {
    const auto& limits = context.deviceInfo().properties.limits;
    if (tileSize > limits.maxComputeWorkGroupSize[0] ||
        tileSize > limits.maxComputeWorkGroupSize[1] ||
        limits.maxComputeWorkGroupSize[2] < 1U) {
        return "local workgroup dimensions exceed device limits";
    }

    const std::uint64_t invocations =
        static_cast<std::uint64_t>(tileSize) * tileSize;
    if (invocations > limits.maxComputeWorkGroupInvocations) {
        return "local invocation count exceeds maxComputeWorkGroupInvocations";
    }

    if (usesSharedMemory) {
        const std::uint64_t sharedBytes = sharedBytesOverride != 0U
            ? sharedBytesOverride
            : 2ULL * tileSize * tileSize * sizeof(float);
        if (sharedBytes > limits.maxComputeSharedMemorySize) {
            return "shared-memory requirement exceeds maxComputeSharedMemorySize";
        }
    }

    if (groupsX > limits.maxComputeWorkGroupCount[0] ||
        groupsY > limits.maxComputeWorkGroupCount[1] ||
        1U > limits.maxComputeWorkGroupCount[2]) {
        return "dispatch dimensions exceed maxComputeWorkGroupCount";
    }
    return {};
}

VkMemoryPropertyFlags hostRequired() {
    return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
}

VkMemoryPropertyFlags hostPreferred() {
    return VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
           VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
}

VkBufferUsageFlags deviceInputUsage() {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
}

VkBufferUsageFlags deviceOutputUsage() {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
           VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
}

void upload(ace::Buffer& staging, ace::Buffer& device,
            const void* data, VkDeviceSize bytes) {
    staging.write(data, bytes);
    staging.copyTo(
        device, bytes, 0, 0,
        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT
    );
}

void readback(ace::Buffer& device, ace::Buffer& staging,
              void* destination, VkDeviceSize bytes) {
    device.copyTo(
        staging, bytes, 0, 0,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT
    );
    staging.read(destination, bytes);
}

void testCopy(ace::VulkanContext& context) {
    constexpr std::uint32_t count = 10003;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(std::uint32_t);

    std::vector<std::uint32_t> input(count);
    std::vector<std::uint32_t> output(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        input[i] = (i * 747796405U + 2891336453U) ^ (i >> 3U);
    }

    ace::Buffer uploadBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             hostRequired(), hostPreferred());
    ace::Buffer inputBuffer(context, bytes, deviceInputUsage(),
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer outputBuffer(context, bytes, deviceOutputUsage(),
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer readbackBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               hostRequired(), hostPreferred());

    upload(uploadBuffer, inputBuffer, input.data(), bytes);

    ace::ComputePipeline pipeline(context, ACE_COPY_SPIRV_PATH, {0, 1},
                                  sizeof(std::uint32_t));
    pipeline.bindStorageBuffer(0, inputBuffer);
    pipeline.bindStorageBuffer(1, outputBuffer);
    pipeline.dispatch((count + kVectorLocalSize - 1U) / kVectorLocalSize,
                      1, 1, &count, sizeof(count));

    readback(outputBuffer, readbackBuffer, output.data(), bytes);
    if (output != input) {
        const auto mismatch = std::mismatch(input.begin(), input.end(), output.begin());
        throw std::runtime_error(
            "Copy kernel mismatch at index " +
            std::to_string(std::distance(input.begin(), mismatch.first))
        );
    }

    std::cout << "[PASS] copy: " << count
              << " uint32 elements, exact match\n";
}

void testReduction(ace::VulkanContext& context) {
    constexpr std::uint32_t count = 10003;
    const std::uint32_t groupCount =
        (count + kVectorLocalSize - 1U) / kVectorLocalSize;
    const VkDeviceSize inputBytes =
        static_cast<VkDeviceSize>(count) * sizeof(std::uint32_t);
    const VkDeviceSize partialBytes =
        static_cast<VkDeviceSize>(groupCount) * sizeof(std::uint32_t);

    std::vector<std::uint32_t> input(count);
    std::vector<std::uint32_t> partials(groupCount);
    for (std::uint32_t i = 0; i < count; ++i) {
        input[i] = (i * 13U + 7U) % 101U;
    }
    const std::uint64_t expected =
        std::accumulate(input.begin(), input.end(), std::uint64_t{0});

    ace::Buffer uploadBuffer(context, inputBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             hostRequired(), hostPreferred());
    ace::Buffer inputBuffer(context, inputBytes, deviceInputUsage(),
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer partialBuffer(context, partialBytes, deviceOutputUsage(),
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer readbackBuffer(context, partialBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               hostRequired(), hostPreferred());

    upload(uploadBuffer, inputBuffer, input.data(), inputBytes);

    ace::ComputePipeline pipeline(context, ACE_REDUCTION_SPIRV_PATH, {0, 1},
                                  sizeof(std::uint32_t));
    pipeline.bindStorageBuffer(0, inputBuffer);
    pipeline.bindStorageBuffer(1, partialBuffer);
    pipeline.dispatch(groupCount, 1, 1, &count, sizeof(count));

    readback(partialBuffer, readbackBuffer, partials.data(), partialBytes);
    const std::uint64_t actual =
        std::accumulate(partials.begin(), partials.end(), std::uint64_t{0});
    if (actual != expected) {
        throw std::runtime_error(
            "Reduction mismatch: got " + std::to_string(actual) +
            ", expected " + std::to_string(expected)
        );
    }

    std::cout << "[PASS] reduction: " << count << " inputs, "
              << groupCount << " partial sums, exact uint64 CPU total\n";
}

void testMatmul(ace::VulkanContext& context, const char* shaderPath,
                const std::uint32_t localSize, const bool usesSharedMemory,
                const char* label,
                const std::uint32_t rows, const std::uint32_t columns,
                const std::uint32_t inner,
                const std::uint32_t outputTileColumns = 0U,
                const std::uint64_t sharedBytesOverride = 0U) {
    const std::uint32_t outputColumns = outputTileColumns == 0U
        ? localSize : outputTileColumns;
    const std::uint32_t groupsX = (columns + outputColumns - 1U) / outputColumns;
    const std::uint32_t groupsY = (rows + localSize - 1U) / localSize;
    const std::string capabilityIssue =
        matmulCapabilityIssue(context, localSize, usesSharedMemory, groupsX, groupsY,
                              sharedBytesOverride);
    if (!capabilityIssue.empty()) {
        std::cout << "[SKIP] " << label << ": " << capabilityIssue << '\n';
        return;
    }

    const std::size_t countA = static_cast<std::size_t>(rows) * inner;
    const std::size_t countB = static_cast<std::size_t>(inner) * columns;
    const std::size_t countC = static_cast<std::size_t>(rows) * columns;
    const VkDeviceSize bytesA = countA * sizeof(float);
    const VkDeviceSize bytesB = countB * sizeof(float);
    const VkDeviceSize bytesC = countC * sizeof(float);

    std::vector<float> a(countA);
    std::vector<float> b(countB);
    std::vector<float> output(countC, 0.0F);
    std::vector<float> expected(countC, 0.0F);

    for (std::size_t i = 0; i < countA; ++i) {
        a[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.125F;
    }
    for (std::size_t i = 0; i < countB; ++i) {
        b[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.2F;
    }

    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::uint32_t k = 0; k < inner; ++k) {
                sum += a[static_cast<std::size_t>(row) * inner + k] *
                       b[static_cast<std::size_t>(k) * columns + column];
            }
            expected[static_cast<std::size_t>(row) * columns + column] = sum;
        }
    }

    ace::Buffer uploadA(context, bytesA, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        hostRequired(), hostPreferred());
    ace::Buffer uploadB(context, bytesB, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        hostRequired(), hostPreferred());
    ace::Buffer deviceA(context, bytesA, deviceInputUsage(),
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer deviceB(context, bytesB, deviceInputUsage(),
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer deviceC(context, bytesC, deviceOutputUsage(),
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer readbackBuffer(context, bytesC, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               hostRequired(), hostPreferred());

    upload(uploadA, deviceA, a.data(), bytesA);
    upload(uploadB, deviceB, b.data(), bytesB);

    ace::ComputePipeline pipeline(context, shaderPath, {0, 1, 2},
                                  3U * sizeof(std::uint32_t));
    pipeline.bindStorageBuffer(0, deviceA);
    pipeline.bindStorageBuffer(1, deviceB);
    pipeline.bindStorageBuffer(2, deviceC);

    struct Dimensions {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
    } dimensions{rows, columns, inner};

    pipeline.dispatch(groupsX, groupsY, 1, &dimensions, sizeof(dimensions));

    readback(deviceC, readbackBuffer, output.data(), bytesC);
    constexpr float absoluteTolerance = 1.0e-4F;
    constexpr float relativeTolerance = 1.0e-4F;
    for (std::size_t i = 0; i < countC; ++i) {
        const float difference = std::fabs(output[i] - expected[i]);
        const float tolerance = absoluteTolerance +
            relativeTolerance * std::fabs(expected[i]);
        if (difference > tolerance) {
            throw std::runtime_error(
                "Matmul mismatch at index " + std::to_string(i) +
                ": got " + std::to_string(output[i]) +
                ", expected " + std::to_string(expected[i]) +
                ", abs error " + std::to_string(difference)
            );
        }
    }

    std::cout << "[PASS] " << label << ": " << rows << 'x' << inner
              << " * " << inner << 'x' << columns
              << ", tolerance abs=" << absoluteTolerance
              << " rel=" << relativeTolerance << '\n';
}

} // namespace

int main() {
    try {
        ace::VulkanContext context;
        std::cout << "ACE P7 kernel suite\n"
                  << "Device: " << context.deviceInfo().properties.deviceName << '\n'
                  << "Driver: " << context.deviceInfo().driverName << ' '
                  << context.deviceInfo().driverInfo << '\n';

        testCopy(context);
        testReduction(context);
        testMatmul(context, ACE_MATMUL_SPIRV_PATH, 8U, false, "matmul-naive", 37U, 29U, 23U);
        testMatmul(context, ACE_MATMUL_TILED_8_SPIRV_PATH, 8U, true, "matmul-tiled-8x8", 37U, 29U, 23U);
        testMatmul(context, ACE_MATMUL_TILED_SPIRV_PATH, 16U, true, "matmul-tiled-16x16", 37U, 29U, 23U);
        testMatmul(context, ACE_MATMUL_TILED_32_SPIRV_PATH, 32U, true, "matmul-tiled-32x32", 37U, 29U, 23U);
#ifdef ACE_HAS_MATMUL_REGISTER2X16
        constexpr std::uint64_t candidateSharedBytes =
            3ULL * 16U * 16U * sizeof(float);
        const struct { std::uint32_t m, k, n; } candidateCases[] = {
            {1U, 1U, 1U}, {15U, 17U, 31U}, {17U, 15U, 33U},
            {31U, 33U, 17U}, {37U, 23U, 29U}, {65U, 127U, 33U},
            {129U, 65U, 97U}
        };
        for (const auto& shape : candidateCases) {
            const std::string label = "matmul-register2x16-" +
                std::to_string(shape.m) + "x" + std::to_string(shape.k) +
                "x" + std::to_string(shape.n);
            testMatmul(context, ACE_MATMUL_REGISTER2X16_SPIRV_PATH, 16U, true,
                       label.c_str(), shape.m, shape.n, shape.k, 32U,
                       candidateSharedBytes);
        }
#endif

        std::cout << "All P7 kernel correctness tests passed.\n";
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "P7 kernel suite failed: " << error.what() << '\n';
    }
    return 1;
}
