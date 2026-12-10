#include "ace/engine.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_VECTOR_ADD_SPIRV_PATH
#error ACE_VECTOR_ADD_SPIRV_PATH must be set by CMake.
#endif

int main() {
    try {
        constexpr std::uint32_t count = 10003U;
        constexpr std::uint32_t localSize = 64U;
        constexpr std::uint64_t bytes =
            static_cast<std::uint64_t>(count) * sizeof(std::uint32_t);

        ace::Engine engine;
        const ace::DeviceSummary device = engine.deviceSummary();

        std::vector<std::uint32_t> inputA(count);
        std::vector<std::uint32_t> inputB(count);
        std::vector<std::uint32_t> output(count, 0U);
        for (std::uint32_t i = 0; i < count; ++i) {
            inputA[i] = i * 3U + 7U;
            inputB[i] = i * 5U + 11U;
        }

        auto bufferA = engine.createStorageBuffer(bytes);
        auto bufferB = engine.createStorageBuffer(bytes);
        auto bufferC = engine.createStorageBuffer(bytes);
        auto kernel = engine.createKernel(
            ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(count)
        );

        kernel.bindStorageBuffer(0U, bufferA);
        kernel.bindStorageBuffer(1U, bufferB);
        kernel.bindStorageBuffer(2U, bufferC);

        engine.upload(bufferA, inputA.data(), bytes);
        engine.upload(bufferB, inputB.data(), bytes);
        const std::uint32_t groups =
            count / localSize + (count % localSize == 0U ? 0U : 1U);
        kernel.dispatch({groups, 1U, 1U}, &count, sizeof(count));
        engine.download(bufferC, output.data(), bytes);

        for (std::uint32_t i = 0; i < count; ++i) {
            if (output[i] != inputA[i] + inputB[i]) {
                throw std::runtime_error(
                    "Public API vector-add mismatch at element " + std::to_string(i)
                );
            }
        }

        std::cout << "ACE public API example passed\n"
                  << "Device: " << device.name << '\n'
                  << "Elements: " << count << '\n'
                  << "GPU timestamps: "
                  << (device.gpuTimestampsAvailable ? "available" : "unavailable")
                  << '\n'
                  << "Correctness: exact uint32 CPU reference match\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACE public API example failed: " << error.what() << '\n';
        return 1;
    }
}
