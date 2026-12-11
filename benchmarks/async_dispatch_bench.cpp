#include "ace/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_VECTOR_ADD_SPIRV_PATH
#error ACE_VECTOR_ADD_SPIRV_PATH must be set by CMake.
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Config {
    std::uint32_t elements = 262144U;
    std::uint32_t warmup = 3U;
    std::uint32_t iterations = 32U;
};

double elapsedUs(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - begin).count();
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
    Config config;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (++i >= argc) {
            throw std::invalid_argument("Missing value for " + option);
        }
        const std::uint32_t value = parseU32(argv[i], option);
        if (option == "--elements") config.elements = value;
        else if (option == "--warmup") config.warmup = value;
        else if (option == "--iterations") config.iterations = value;
        else throw std::invalid_argument("Unknown option: " + option);
    }
    if (config.elements == 0U || config.iterations == 0U) {
        throw std::invalid_argument("--elements and --iterations must be nonzero.");
    }
    return config;
}

double average(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) total += value;
    return values.empty() ? 0.0 : total / static_cast<double>(values.size());
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2U;
    return values.size() % 2U == 0U
        ? (values[middle - 1U] + values[middle]) * 0.5
        : values[middle];
}

void printStats(const char* label, const std::vector<double>& values) {
    if (values.empty()) return;
    const auto bounds = std::minmax_element(values.begin(), values.end());
    std::cout << label << " [us] avg=" << average(values)
              << " median=" << median(values)
              << " min=" << *bounds.first
              << " max=" << *bounds.second << '\n';
}

void validateOutput(const std::vector<std::uint32_t>& inputA,
                    const std::vector<std::uint32_t>& inputB,
                    const std::vector<std::uint32_t>& output) {
    for (std::size_t i = 0; i < output.size(); ++i) {
        if (output[i] != inputA[i] + inputB[i]) {
            throw std::runtime_error(
                "Vector-add result mismatch at element " + std::to_string(i)
            );
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Config config = parseArgs(argc, argv);
        constexpr std::uint32_t localSize = 64U;
        const std::uint32_t groups =
            config.elements / localSize +
            (config.elements % localSize == 0U ? 0U : 1U);
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(config.elements) * sizeof(std::uint32_t);

        std::vector<std::uint32_t> inputA(config.elements);
        std::vector<std::uint32_t> inputB(config.elements);
        std::vector<std::uint32_t> output(config.elements, 0U);
        for (std::uint32_t i = 0; i < config.elements; ++i) {
            inputA[i] = i * 3U + 7U;
            inputB[i] = i * 5U + 11U;
        }

        ace::Engine engine;
        const auto device = engine.deviceSummary();
        auto a = engine.createStorageBuffer(bytes);
        auto b = engine.createStorageBuffer(bytes);
        auto c = engine.createStorageBuffer(bytes);
        auto kernel = engine.createKernel(
            ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(config.elements)
        );
        engine.upload(a, inputA.data(), bytes);
        engine.upload(b, inputB.data(), bytes);
        kernel.bindStorageBuffer(0U, a);
        kernel.bindStorageBuffer(1U, b);
        kernel.bindStorageBuffer(2U, c);

        std::cout << "ACE P12 asynchronous dispatch benchmark\n"
                  << "Device: " << device.name << '\n'
                  << "Driver: " << device.driverName << ' ' << device.driverInfo << '\n'
                  << "Elements: " << config.elements << '\n'
                  << "Workgroups: " << groups << '\n'
                  << "Bytes per buffer: " << bytes << '\n'
                  << "Warm-up iterations: " << config.warmup << '\n'
                  << "Measured iterations: " << config.iterations << '\n'
                  << "Synchronous mode: submit one dispatch and wait each iteration\n'
                  << "Asynchronous mode: queue all dispatches, then wait for completion\n";

        for (std::uint32_t i = 0; i < config.warmup; ++i) {
            kernel.dispatch({groups, 1U, 1U}, &config.elements,
                            sizeof(config.elements));
        }

        std::vector<double> syncSamples;
        syncSamples.reserve(config.iterations);
        for (std::uint32_t i = 0; i < config.iterations; ++i) {
            const auto start = Clock::now();
            kernel.dispatch({groups, 1U, 1U}, &config.elements,
                            sizeof(config.elements));
            const auto end = Clock::now();
            syncSamples.push_back(elapsedUs(start, end));
        }
        engine.download(c, output.data(), bytes);
        validateOutput(inputA, inputB, output);

        // Warm up the async path and ensure all warm-up submissions are complete.
        for (std::uint32_t i = 0; i < config.warmup; ++i) {
            auto submission = kernel.dispatchAsync(
                {groups, 1U, 1U}, &config.elements, sizeof(config.elements)
            );
            submission.wait();
        }

        std::vector<double> enqueueSamples;
        enqueueSamples.reserve(config.iterations);
        std::vector<ace::Submission> submissions;
        submissions.reserve(config.iterations);

        const auto batchStart = Clock::now();
        for (std::uint32_t i = 0; i < config.iterations; ++i) {
            const auto enqueueStart = Clock::now();
            submissions.push_back(kernel.dispatchAsync(
                {groups, 1U, 1U}, &config.elements, sizeof(config.elements)
            ));
            const auto enqueueEnd = Clock::now();
            enqueueSamples.push_back(elapsedUs(enqueueStart, enqueueEnd));
        }
        const auto enqueueEnd = Clock::now();

        for (auto& submission : submissions) {
            submission.wait();
        }
        const auto batchEnd = Clock::now();

        engine.download(c, output.data(), bytes);
        validateOutput(inputA, inputB, output);

        const double syncTotalUs =
            std::accumulate(syncSamples.begin(), syncSamples.end(), 0.0);
        const double asyncBatchUs = elapsedUs(batchStart, batchEnd);
        const double enqueueTotalUs = elapsedUs(batchStart, enqueueEnd);
        const double waitPhaseUs = elapsedUs(enqueueEnd, batchEnd);
        const double amortizedAsyncUs =
            asyncBatchUs / static_cast<double>(config.iterations);

        std::cout << std::fixed << std::setprecision(2)
                  << "\nSynchronous dispatch + fence wait\n";
        printStats("Per-dispatch latency", syncSamples);
        std::cout << "Total [us]: " << syncTotalUs << '\n';

        std::cout << "\nAsynchronous submission\n";
        printStats("Per-submit CPU enqueue", enqueueSamples);
        std::cout << "Enqueue phase [us]: " << enqueueTotalUs << '\n'
                  << "Fence wait phase [us]: " << waitPhaseUs << '\n'
                  << "Total batch completion [us]: " << asyncBatchUs << '\n'
                  << "Amortized completion [us/dispatch]: " << amortizedAsyncUs << '\n'
                  << "Completed dispatches/s: "
                  << (asyncBatchUs > 0.0
                      ? static_cast<double>(config.iterations) * 1.0e6 / asyncBatchUs
                      : 0.0) << '\n';

        if (asyncBatchUs > 0.0) {
            std::cout << "Batch throughput vs sequential [x]: "
                      << syncTotalUs / asyncBatchUs << '\n';
        }
        std::cout << "Correctness: exact uint32 CPU-reference match after each mode\n"
                  << "Note: asynchronous timing includes descriptor snapshots, command recording, "
                     "queue submission, and final fence completion.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Async dispatch benchmark failed: " << error.what() << '\n'
                  << "Usage: ace-async-dispatch-bench "
                     "[--elements N] [--warmup N] [--iterations N]\n";
        return 1;
    }
}
