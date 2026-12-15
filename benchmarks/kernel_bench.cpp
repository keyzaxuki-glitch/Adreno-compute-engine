#include "ace/benchmark_stats.hpp"
#include "ace/build_identity.hpp"
#include "ace/buffer.hpp"
#include "ace/compute_pipeline.hpp"
#include "ace/error.hpp"
#include "ace/numerical_check.hpp"
#include "ace/profiler.hpp"
#include "ace/version.hpp"
#include "parallel_for_rows.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
#ifndef ACE_BUILD_IDENTITY_FILE
#define ACE_BUILD_IDENTITY_FILE ""
#endif
#ifndef ACE_CAMPAIGN_EXECUTABLE
#define ACE_CAMPAIGN_EXECUTABLE ""
#endif
#ifndef ACE_SHADER_DIR
#define ACE_SHADER_DIR ""
#endif
#ifdef ACE_MATMUL_UNROLLED_16_SPIRV_PATH
#define ACE_HAS_MATMUL_UNROLLED_16 1
#endif
#ifdef ACE_MATMUL_REGISTER2X16_SPIRV_PATH
#define ACE_HAS_MATMUL_REGISTER2X16 1
#endif
#ifndef ACE_BUILD_COMMIT
#define ACE_BUILD_COMMIT "unknown"
#endif

namespace {
using Clock = std::chrono::steady_clock;

struct Config {
    std::string kernel;
    std::uint32_t elements = 1U << 20U;
    std::uint32_t rows = 128U;
    std::uint32_t inner = 128U;
    std::uint32_t columns = 128U;
    std::uint32_t warmup = 3U;
    std::uint32_t iterations = 12U;
    std::uint32_t cpuThreads = 4U;
};

struct Samples {
    std::vector<double> upload;
    std::vector<double> gpu;
    std::vector<double> cpu;
    std::vector<double> readback;
    std::vector<double> endToEnd;
    std::vector<double> cpuValidation;
    std::uint32_t warmupCorrectnessPasses = 0U;
    std::uint32_t measuredCorrectnessPasses = 0U;
};

struct MatmulDimensions {
    std::uint32_t rows;
    std::uint32_t columns;
    std::uint32_t inner;
};

double elapsedUs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

std::uint32_t parseU32(const char* raw, const std::string& option) {
    const std::string text(raw);
    std::size_t consumed = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &consumed, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    if (consumed != text.size() ||
        value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("Value out of range for " + option + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

Config parseArgs(int argc, char** argv) {
    if (argc < 2) {
        throw std::invalid_argument("Usage: ace-kernel-bench <copy|reduction|matmul|matmul-tiled|matmul-tiled-8|matmul-tiled-16|matmul-tiled-16-baseline|matmul-register2x16|matmul-tiled-32> [options]");
    }
    Config c;
    c.kernel = argv[1];
    if (c.kernel != "copy" && c.kernel != "reduction" && c.kernel != "matmul" &&
        c.kernel != "matmul-tiled" && c.kernel != "matmul-tiled-8" &&
        c.kernel != "matmul-tiled-16" && c.kernel != "matmul-tiled-16-baseline" &&
        c.kernel != "matmul-tiled-32") {
#ifdef ACE_HAS_MATMUL_UNROLLED_16
        if (c.kernel != "matmul-unrolled-16")
#endif
#ifdef ACE_HAS_MATMUL_REGISTER2X16
        if (c.kernel != "matmul-register2x16")
#endif
        throw std::invalid_argument("Kernel must be copy, reduction, matmul, or a supported matmul-tiled/register2x16 variant");
    }
    for (int i = 2; i < argc; ++i) {
        const std::string option(argv[i]);
        if (++i >= argc) throw std::invalid_argument("Missing value for " + option);
        const std::uint32_t value = parseU32(argv[i], option);
        if (option == "--elements") c.elements = value;
        else if (option == "--rows") c.rows = value;
        else if (option == "--inner") c.inner = value;
        else if (option == "--columns") c.columns = value;
        else if (option == "--warmup") c.warmup = value;
        else if (option == "--iterations") c.iterations = value;
        else if (option == "--cpu-threads") c.cpuThreads = value;
        else throw std::invalid_argument("Unknown option: " + option);
    }
    if (c.iterations == 0U) throw std::invalid_argument("--iterations must be greater than zero");
    const bool isMatmul = c.kernel == "matmul" || c.kernel == "matmul-tiled" ||
                          c.kernel == "matmul-tiled-8" || c.kernel == "matmul-tiled-16" ||
                          c.kernel == "matmul-tiled-16-baseline" ||
                          c.kernel == "matmul-tiled-32"
#ifdef ACE_HAS_MATMUL_UNROLLED_16
                          || c.kernel == "matmul-unrolled-16"
#endif
#ifdef ACE_HAS_MATMUL_REGISTER2X16
                          || c.kernel == "matmul-register2x16"
#endif
                          ;
    if (!isMatmul && c.elements == 0U) {
        throw std::invalid_argument("--elements must be greater than zero");
    }
    if (isMatmul && (c.rows == 0U || c.inner == 0U || c.columns == 0U)) {
        throw std::invalid_argument("Matrix dimensions must be greater than zero");
    }
    if (c.cpuThreads == 0U) throw std::invalid_argument("--cpu-threads must be greater than zero");
    return c;
}

std::size_t checkedProduct(std::size_t a, std::size_t b, const char* label) {
    if (b != 0U && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(label) + " size overflows size_t");
    }
    return a * b;
}

VkDeviceSize bytesFor(std::size_t count, std::size_t elementSize, const char* label) {
    const std::size_t bytes = checkedProduct(count, elementSize, label);
    if (bytes > std::numeric_limits<VkDeviceSize>::max()) {
        throw std::overflow_error(std::string(label) + " exceeds VkDeviceSize");
    }
    return static_cast<VkDeviceSize>(bytes);
}

std::uint32_t groupsFor(std::uint32_t count, std::uint32_t local) {
    return count / local + (count % local == 0U ? 0U : 1U);
}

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
    return VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
}
VkBufferUsageFlags deviceInputUsage() {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
}
VkBufferUsageFlags deviceOutputUsage() {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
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
              void* data, VkDeviceSize bytes) {
    device.copyTo(
        staging, bytes, 0, 0,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT
    );
    staging.read(data, bytes);
}

template <typename UploadFn, typename DispatchFn, typename ReadFn, typename ValidateFn>
Samples benchmark(ace::GpuProfiler& profiler, const Config& config,
                  UploadFn uploadFn, DispatchFn dispatchFn,
                  ReadFn readFn, ValidateFn validateFn) {
    Samples s;
    const auto runOne = [&](bool collect) {
        const auto totalStart = Clock::now();
        const auto uploadStart = Clock::now();
        uploadFn();
        const auto uploadEnd = Clock::now();
        const ace::ProfileResult profile = profiler.measure(dispatchFn);
        const auto readStart = Clock::now();
        readFn();
        const auto readEnd = Clock::now();
        const auto totalEnd = Clock::now();

        // Validation is timed separately and excluded from benchmark timing scopes.
        const auto validationStart = Clock::now();
        validateFn();
        const auto validationEnd = Clock::now();
        if (collect) {
            ++s.measuredCorrectnessPasses;
        } else {
            ++s.warmupCorrectnessPasses;
        }
        if (collect) {
            s.upload.push_back(elapsedUs(uploadStart, uploadEnd));
            s.cpu.push_back(profile.cpuSubmitAndWaitNanoseconds / 1000.0);
            s.readback.push_back(elapsedUs(readStart, readEnd));
            s.endToEnd.push_back(elapsedUs(totalStart, totalEnd));
            s.cpuValidation.push_back(elapsedUs(validationStart, validationEnd));
            if (profile.gpuTimestampsAvailable) {
                s.gpu.push_back(profile.gpuNanoseconds / 1000.0);
            }
        }
    };
    for (std::uint32_t i = 0; i < config.warmup; ++i) runOne(false);
    for (std::uint32_t i = 0; i < config.iterations; ++i) runOne(true);
    return s;
}

void printStats(const char* label, const std::vector<double>& values) {
    if (values.empty()) {
        std::cout << label << ": unavailable\n";
        return;
    }
    if (!ace::internal::allFinite(values)) {
        std::cout << label << ": invalid samples (non-finite)\n";
        return;
    }
    const auto savedFlags = std::cout.flags();
    const auto savedPrecision = std::cout.precision();
    const auto savedFill = std::cout.fill();
    const auto bounds = std::minmax_element(values.begin(), values.end());
    const bool cvValid = ace::internal::cvDefined(values);
    const double cv = cvValid ? ace::internal::cvPercent(values) : 0.0;
    const bool noisy = cvValid && ace::internal::noiseHigh(cv, values.size());
    std::cout << label << " [us] avg=" << ace::internal::mean(values)
              << " median=" << ace::internal::median(values)
              << " min=" << *bounds.first << " max=" << *bounds.second
              << " sd=" << ace::internal::sampleStdDev(values)
              << " cv=";
    if (cvValid) {
        // cv is the human-readable value; cv_full is the machine-readable
        // value used by the campaign, so two-decimal display rounding cannot
        // change a noise decision.
        std::cout << std::fixed << std::setprecision(2) << cv << '%'
                  << " cv_full="
                  << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << cv << '%';
    } else {
        std::cout << "N/A";
    }
    std::cout << std::setprecision(2)
              << " p95=" << ace::internal::p95(values)
              << " iqr=" << ace::internal::interquartileRange(values);
    if (noisy) {
        std::cout << " NOISE=HIGH";
    }
    std::cout << '\n';
    std::cout.flags(savedFlags);
    std::cout.precision(savedPrecision);
    std::cout.fill(savedFill);
}

struct MatmulSelection {
    std::string shaderPath;
    const char* variant;
    std::uint32_t local;
    std::uint32_t outputTileColumns;
    std::uint64_t sharedBytesOverride;
};

// Single source of truth for selector-to-kernel identity. The header and the
// dispatch path must never disagree about which shader is benchmarked.
MatmulSelection selectMatmul(const std::string& kernel) {
    if (kernel == "matmul-tiled-8") {
        return {ACE_MATMUL_TILED_8_SPIRV_PATH, "tiled-8x8", 8U, 8U, 0U};
    }
    if (kernel == "matmul-tiled" || kernel == "matmul-tiled-16-baseline") {
        return {ACE_MATMUL_TILED_SPIRV_PATH, "tiled-16x16", 16U, 16U, 0U};
    }
    if (kernel == "matmul-tiled-32") {
        return {ACE_MATMUL_TILED_32_SPIRV_PATH, "tiled-32x32", 32U, 32U, 0U};
    }
#ifdef ACE_HAS_MATMUL_UNROLLED_16
    if (kernel == "matmul-unrolled-16") {
        return {ACE_MATMUL_UNROLLED_16_SPIRV_PATH, "tiled-16x16-unrolled",
                16U, 16U, 0U};
    }
#endif
#ifdef ACE_HAS_MATMUL_REGISTER2X16
    if (kernel == "matmul-register2x16" || kernel == "matmul-tiled-16") {
        return {ACE_MATMUL_REGISTER2X16_SPIRV_PATH, "tiled-16x32-register2",
                16U, 32U, 3ULL * 16U * 16U * sizeof(float)};
    }
#endif
    return {ACE_MATMUL_SPIRV_PATH, "naive-8x8", 8U, 8U, 0U};
}

const char* deviceTypeLabel(const VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "Other";
        default: return "Unknown";
    }
}

std::string formatHex(const std::uint32_t value, const int width) {
    std::ostringstream out;
    out << "0x" << std::hex << std::setw(width) << std::setfill('0') << value;
    return out.str();
}

void printHeader(const std::string& kernel, const ace::VulkanContext& context,
                 const ace::GpuProfiler& profiler, const Config& c,
                 const ace::internal::BuildIdentity& identity,
                 const std::string& executableHash) {
    const auto& properties = context.deviceInfo().properties;
    std::cout << "ACE P8 kernel benchmark: " << kernel << '\n'
              << "Build mode: " << ace::buildModeName() << '\n'
              << "Build type: " << ace::buildTypeName() << '\n'
              << "Commit: " << ACE_BUILD_COMMIT << '\n'
              << "Source revision: " << identity.sourceRevision << '\n'
              << "Source state SHA-256: " << identity.sourceStateSha256 << '\n'
              << "Manifest SHA-256: " << identity.manifestSha256 << '\n'
              << "Kernel benchmark executable SHA-256: " << executableHash << '\n'
              << "Device: " << properties.deviceName << '\n'
              << "Vendor ID: " << formatHex(properties.vendorID, 4) << '\n'
              << "Device ID: " << formatHex(properties.deviceID, 8) << '\n'
              << "Device type: " << deviceTypeLabel(properties.deviceType) << '\n'
              << "Driver: " << context.deviceInfo().driverName << ' '
              << context.deviceInfo().driverInfo << '\n';
    if (kernel != "copy" && kernel != "reduction") {
        const MatmulSelection selection = selectMatmul(kernel);
        const std::string shaderName =
            std::filesystem::path(selection.shaderPath).filename().string();
        const auto shader = std::find_if(identity.shaders.begin(), identity.shaders.end(),
            [&](const auto& item) { return item.name == shaderName; });
        if (shader == identity.shaders.end())
            throw std::runtime_error("Selected shader is missing from build identity: " + shaderName);
        std::cout << "Kernel identity: " << selection.variant << '\n'
                  << "Shader SPIR-V: " << selection.shaderPath << '\n'
                  << "Shader SPIR-V SHA-256: " << shader->sha256 << '\n';
        if (kernel == "matmul-tiled-16") {
            std::cout
                << "Selector note: matmul-tiled-16 resolves to "
                   "matmul-register2x16 (temporary candidate default)\n"
                << "Baseline selector: matmul-tiled-16-baseline runs the "
                   "original tiled-16x16 kernel\n";
        } else if (kernel == "matmul-tiled") {
            std::cout << "Selector note: matmul-tiled is a legacy alias for "
                         "matmul-tiled-16-baseline\n";
        }
    }
    std::cout << "Warm-up iterations: " << c.warmup << '\n'
              << "Measured iterations: " << c.iterations << '\n'
              << "GPU timestamps: "
              << (profiler.gpuTimestampsAvailable() ? "available" : "unavailable") << '\n'
              << "Timestamp valid bits: "
              << context.deviceInfo().computeQueue.timestampValidBits << '\n'
              << "Timestamp period [ns]: "
              << context.deviceInfo().properties.limits.timestampPeriod << '\n'
              << "GPU scope: barriers + bind + dispatch\n"
              << "CPU submit scope: record + submit + fence wait + query retrieval\n"
              << "End-to-end scope: upload + GPU + readback (excludes CPU validation)\n"
              << "CPU reference/validation threads: " << c.cpuThreads << '\n';
}

void printSamples(const Samples& s) {
    std::cout << std::fixed << std::setprecision(2);
    printStats("Upload", s.upload);
    printStats("GPU command interval", s.gpu);
    std::cout << "GPU iteration samples [us]:";
    for (std::size_t i = 0; i < s.gpu.size(); ++i) {
        std::cout << (i == 0U ? " " : ",") << s.gpu[i];
    }
    std::cout << '\n';
    printStats("CPU submit + wait", s.cpu);
    printStats("Readback", s.readback);
    printStats("End-to-end", s.endToEnd);
    printStats("CPU validation", s.cpuValidation);
}

void printRate(const char* label, double bytes, const Samples& s) {
    const double us = ace::internal::median(s.gpu);
    if (us <= 0.0) return;
    const double gib = bytes / (us * 1.0e-6) / (1024.0 * 1024.0 * 1024.0);
    std::cout << label << " [GiB/s] (median GPU interval): "
              << std::fixed << std::setprecision(3) << gib << '\n';
}

void runCopy(ace::VulkanContext& context, ace::GpuProfiler& profiler, const Config& c) {
    constexpr std::uint32_t local = 64U;
    const std::uint32_t count = c.elements;
    const std::uint32_t groups = groupsFor(count, local);
    const VkDeviceSize bytes = bytesFor(count, sizeof(std::uint32_t), "copy");
    std::vector<std::uint32_t> input(count), output(count, 0U);
    for (std::uint32_t i = 0; i < count; ++i) {
        input[i] = (i * 747796405U + 2891336453U) ^ (i >> 3U);
    }

    ace::Buffer uploadBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             hostRequired(), hostPreferred());
    ace::Buffer inputBuffer(context, bytes, deviceInputUsage(),
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer outputBuffer(context, bytes, deviceOutputUsage(),
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer readBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           hostRequired(), hostPreferred());
    ace::ComputePipeline pipeline(context, ACE_COPY_SPIRV_PATH, {0, 1}, sizeof(count));
    pipeline.bindStorageBuffer(0, inputBuffer);
    pipeline.bindStorageBuffer(1, outputBuffer);

    const Samples s = benchmark(
        profiler, c,
        [&] { upload(uploadBuffer, inputBuffer, input.data(), bytes); },
        [&](VkCommandBuffer cmd) {
            pipeline.recordDispatch(cmd, groups, 1, 1, &count, sizeof(count));
        },
        [&] { readback(outputBuffer, readBuffer, output.data(), bytes); },
        [&] {
            if (output != input) {
                const auto mismatch = std::mismatch(input.begin(), input.end(), output.begin());
                throw std::runtime_error(
                    "Copy mismatch at index " +
                    std::to_string(std::distance(input.begin(), mismatch.first))
                );
            }
        }
    );
    std::cout << "Elements: " << count << "\nBytes per buffer: " << bytes
              << "\nLocal size: " << local << "\nWorkgroups: " << groups
              << "\nCorrectness: exact uint32 match every iteration\n";
    printSamples(s);
    printRate("Effective copy throughput", 2.0 * static_cast<double>(bytes), s);
}

void runReduction(ace::VulkanContext& context, ace::GpuProfiler& profiler, const Config& c) {
    constexpr std::uint32_t local = 64U;
    const std::uint32_t count = c.elements;
    const std::uint32_t groups = groupsFor(count, local);
    const VkDeviceSize inputBytes = bytesFor(count, sizeof(std::uint32_t), "reduction input");
    const VkDeviceSize partialBytes = bytesFor(groups, sizeof(std::uint32_t), "partial sums");
    std::vector<std::uint32_t> input(count), partials(groups, 0U);
    for (std::uint32_t i = 0; i < count; ++i) input[i] = (i * 13U + 7U) % 101U;
    const std::uint64_t expected =
        std::accumulate(input.begin(), input.end(), std::uint64_t{0});

    ace::Buffer uploadBuffer(context, inputBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             hostRequired(), hostPreferred());
    ace::Buffer inputBuffer(context, inputBytes, deviceInputUsage(),
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer partialBuffer(context, partialBytes, deviceOutputUsage(),
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ace::Buffer readBuffer(context, partialBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           hostRequired(), hostPreferred());
    ace::ComputePipeline pipeline(context, ACE_REDUCTION_SPIRV_PATH, {0, 1}, sizeof(count));
    pipeline.bindStorageBuffer(0, inputBuffer);
    pipeline.bindStorageBuffer(1, partialBuffer);

    const Samples s = benchmark(
        profiler, c,
        [&] { upload(uploadBuffer, inputBuffer, input.data(), inputBytes); },
        [&](VkCommandBuffer cmd) {
            pipeline.recordDispatch(cmd, groups, 1, 1, &count, sizeof(count));
        },
        [&] { readback(partialBuffer, readBuffer, partials.data(), partialBytes); },
        [&] {
            const std::uint64_t actual =
                std::accumulate(partials.begin(), partials.end(), std::uint64_t{0});
            if (actual != expected) {
                throw std::runtime_error("Reduction total mismatch: got " +
                    std::to_string(actual) + ", expected " + std::to_string(expected));
            }
        }
    );
    std::cout << "Input elements: " << count << "\nInput bytes: " << inputBytes
              << "\nPartial sums: " << groups << "\nLocal size: " << local
              << "\nWorkgroups: " << groups
              << "\nCorrectness: exact uint64 CPU total every iteration\n";
    printSamples(s);
    printRate("Reduction input throughput", static_cast<double>(inputBytes), s);
}

void runMatmul(ace::VulkanContext& context, ace::GpuProfiler& profiler, const Config& c) {
    const MatmulSelection selection = selectMatmul(c.kernel);
    const std::uint32_t local = selection.local;
    const std::uint32_t outputTileColumns = selection.outputTileColumns;
    const std::uint64_t sharedBytesOverride = selection.sharedBytesOverride;
    const std::string& shaderPath = selection.shaderPath;
    const std::string variant = selection.variant;
    const std::uint32_t m = c.rows, k = c.inner, n = c.columns;
    const std::uint32_t gx = groupsFor(n, outputTileColumns), gy = groupsFor(m, local);
    const bool tiled = variant.find("tiled-") == 0U;
    const std::string capabilityIssue =
        matmulCapabilityIssue(context, local, tiled, gx, gy, sharedBytesOverride);
    if (!capabilityIssue.empty()) {
        throw std::runtime_error("Unsupported " + variant + " variant: " +
                                 capabilityIssue);
    }

    const std::size_t countA = checkedProduct(m, k, "matrix A");
    const std::size_t countB = checkedProduct(k, n, "matrix B");
    const std::size_t countC = checkedProduct(m, n, "matrix C");
    const VkDeviceSize bytesA = bytesFor(countA, sizeof(float), "matrix A");
    const VkDeviceSize bytesB = bytesFor(countB, sizeof(float), "matrix B");
    const VkDeviceSize bytesC = bytesFor(countC, sizeof(float), "matrix C");
    std::vector<float> a(countA), b(countB), output(countC, 0.0F), expected(countC, 0.0F);

    for (std::size_t i = 0; i < countA; ++i) {
        a[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.125F;
    }
    for (std::size_t i = 0; i < countB; ++i) {
        b[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.2F;
    }
    const auto referenceStart = Clock::now();
    ace::benchmark::detail::parallelForRows(m, c.cpuThreads, [&](std::uint32_t row) {
        for (std::uint32_t col = 0; col < n; ++col) {
            float sum = 0.0F;
            for (std::uint32_t q = 0; q < k; ++q) {
                sum += a[static_cast<std::size_t>(row) * k + q] *
                       b[static_cast<std::size_t>(q) * n + col];
            }
            expected[static_cast<std::size_t>(row) * n + col] = sum;
        }
    });
    const double referenceMs = std::chrono::duration<double, std::milli>(
        Clock::now() - referenceStart).count();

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
    ace::Buffer readBuffer(context, bytesC, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           hostRequired(), hostPreferred());
    ace::ComputePipeline pipeline(context, shaderPath, {0, 1, 2},
                                  sizeof(MatmulDimensions));
    pipeline.bindStorageBuffer(0, deviceA);
    pipeline.bindStorageBuffer(1, deviceB);
    pipeline.bindStorageBuffer(2, deviceC);
    const MatmulDimensions dims{m, n, k};

    const Samples s = benchmark(
        profiler, c,
        [&] {
            upload(uploadA, deviceA, a.data(), bytesA);
            upload(uploadB, deviceB, b.data(), bytesB);
        },
        [&](VkCommandBuffer cmd) {
            pipeline.recordDispatch(cmd, gx, gy, 1, &dims, sizeof(dims));
        },
        [&] { readback(deviceC, readBuffer, output.data(), bytesC); },
        [&] {
            constexpr float absTol = 1.0e-4F, relTol = 1.0e-4F;
            std::atomic<std::size_t> firstMismatch{countC};
            ace::benchmark::detail::parallelForRows(m, c.cpuThreads, [&](std::uint32_t row) {
                for (std::uint32_t col = 0; col < n; ++col) {
                    const std::size_t index = static_cast<std::size_t>(row) * n + col;
                    if (!ace::internal::checkNumericalMatch(
                            output[index], expected[index], absTol, relTol).matches) {
                        std::size_t observed = firstMismatch.load(std::memory_order_relaxed);
                        while (index < observed && !firstMismatch.compare_exchange_weak(
                                   observed, index, std::memory_order_relaxed)) {}
                    }
                }
            });
            const std::size_t mismatch = firstMismatch.load(std::memory_order_relaxed);
            if (mismatch != countC) {
                const ace::internal::NumericalCheck check =
                    ace::internal::checkNumericalMatch(
                        output[mismatch], expected[mismatch], absTol, relTol);
                throw std::runtime_error(ace::internal::numericalMismatchMessage(
                    mismatch, output[mismatch], expected[mismatch], absTol, relTol,
                    check));
            }
        }
    );

    const double operations = 2.0 * static_cast<double>(m) *
                              static_cast<double>(n) * static_cast<double>(k);
    if (s.warmupCorrectnessPasses != c.warmup ||
        s.measuredCorrectnessPasses != c.iterations) {
        throw std::runtime_error("Matmul correctness validation count mismatch.");
    }
    std::cout << "Kernel variant: " << variant
              << "\nKernel selector: " << c.kernel
              << "\nShader SPIR-V: " << shaderPath
              << "\nDimensions: " << m << 'x' << k << " * " << k << 'x' << n
              << "\nBytes A/B/C: " << bytesA << " / " << bytesB << " / " << bytesC
              << "\nLocal size: " << local << 'x' << local
              << "\nOutput tile columns: " << outputTileColumns
              << "\nWorkgroups: " << gx << 'x' << gy
              << "\nCPU reference time [ms]: " << std::fixed << std::setprecision(2)
              << referenceMs
              << "\nCorrectness: parallel FP32 CPU reference, abs/rel tolerance 1e-4 every iteration"
              << "\nCorrectness validation: warmup_passed=" << s.warmupCorrectnessPasses
              << " warmup_expected=" << c.warmup
              << " measured_passed=" << s.measuredCorrectnessPasses
              << " measured_expected=" << c.iterations
              << " status=PASS abs_tol=1e-4 rel_tol=1e-4\n";
    printSamples(s);
    const double gpuUs = ace::internal::median(s.gpu);
    if (gpuUs > 0.0) {
        std::cout << "Effective throughput [GFLOP/s] (median GPU interval): "
                  << std::fixed << std::setprecision(3)
                  << operations / (gpuUs * 1000.0) << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string executablePath =
            ace::internal::currentExecutablePath(argc > 0 ? argv[0] : "");
        const ace::internal::BuildIdentity identity =
            ace::internal::readBuildIdentity(ACE_BUILD_IDENTITY_FILE);
        ace::internal::verifyBuildIdentity(identity, ACE_BUILD_IDENTITY_FILE,
            ACE_CAMPAIGN_EXECUTABLE, executablePath, ACE_SHADER_DIR);
        const std::string executableHash = ace::internal::sha256File(executablePath);
        if (ace::developmentMode) {
            std::cerr << "WARNING: Debug benchmark results are not comparable "
                         "to Release performance results.\n";
        }
        const Config config = parseArgs(argc, argv);
        ace::VulkanContext context;
        ace::GpuProfiler profiler(context);
        printHeader(config.kernel, context, profiler, config, identity, executableHash);
        if (config.kernel == "copy") runCopy(context, profiler, config);
        else if (config.kernel == "reduction") runReduction(context, profiler, config);
        else runMatmul(context, profiler, config);
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Kernel benchmark failed: " << error.what() << '\n'
                  << "Usage: ace-kernel-bench <copy|reduction|matmul|matmul-tiled|matmul-tiled-8|matmul-tiled-16|matmul-tiled-16-baseline|matmul-register2x16|matmul-tiled-32> [options]\n"
                  << "  --elements N --rows N --inner N --columns N\n"
                  << "  --warmup N --iterations N --cpu-threads N\n";
    }
    return 1;
}
