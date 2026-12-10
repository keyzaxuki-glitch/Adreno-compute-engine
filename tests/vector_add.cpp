#include "ace/buffer.hpp"
#include "ace/compute_pipeline.hpp"
#include "ace/error.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_VECTOR_ADD_SPIRV_PATH
#error ACE_VECTOR_ADD_SPIRV_PATH must be defined by CMake.
#endif

int main() {
    try {
        ace::VulkanContext context;
        constexpr std::uint32_t elementCount = 10003;
        constexpr std::uint32_t localSize = 64;
        constexpr std::uint32_t iterations = 3;

        std::vector<std::uint32_t> inputA(elementCount);
        std::vector<std::uint32_t> inputB(elementCount);
        std::vector<std::uint32_t> output(elementCount);
        std::vector<std::uint32_t> expected(elementCount);

        const VkDeviceSize byteCount =
            static_cast<VkDeviceSize>(elementCount) * sizeof(std::uint32_t);
        const auto hostProperties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        const auto preferredProperties =
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        ace::Buffer bufferA(
            context, byteCount, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            hostProperties, preferredProperties
        );
        ace::Buffer bufferB(
            context, byteCount, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            hostProperties, preferredProperties
        );
        ace::Buffer bufferC(
            context, byteCount, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            hostProperties, preferredProperties
        );

        ace::ComputePipeline pipeline(
            context, ACE_VECTOR_ADD_SPIRV_PATH, {0, 1, 2},
            static_cast<std::uint32_t>(sizeof(std::uint32_t))
        );
        pipeline.bindStorageBuffer(0, bufferA);
        pipeline.bindStorageBuffer(1, bufferB);
        pipeline.bindStorageBuffer(2, bufferC);

        const std::uint32_t groupCount =
            (elementCount + localSize - 1U) / localSize;
        for (std::uint32_t iteration = 0; iteration < iterations; ++iteration) {
            for (std::uint32_t i = 0; i < elementCount; ++i) {
                inputA[i] = (i * 1664525U + 1013904223U) ^ iteration;
                inputB[i] = (i * 22695477U + 1U) + (iteration * 17U);
                expected[i] = inputA[i] + inputB[i];
            }

            bufferA.write(inputA.data(), byteCount);
            bufferB.write(inputB.data(), byteCount);

            pipeline.dispatch(
                groupCount, 1, 1, &elementCount,
                static_cast<std::uint32_t>(sizeof(elementCount))
            );

            bufferC.read(output.data(), byteCount);
            if (output != expected) {
                const auto mismatch = std::mismatch(
                    output.begin(), output.end(), expected.begin()
                );
                const auto index = static_cast<std::size_t>(
                    std::distance(output.begin(), mismatch.first)
                );
                throw std::runtime_error(
                    "Vector-add mismatch at index " + std::to_string(index) +
                    ": got " + std::to_string(output[index]) +
                    ", expected " + std::to_string(expected[index])
                );
            }
        }

        std::cout << "ACE vector-add GPU test passed.\n"
                  << "Device: "
                  << context.deviceInfo().properties.deviceName << '\n'
                  << "Elements: " << elementCount << '\n'
                  << "Local size: " << localSize << '\n'
                  << "Workgroups: " << groupCount << '\n'
                  << "Dispatch iterations: " << iterations << '\n'
                  << "SPIR-V: " << ACE_VECTOR_ADD_SPIRV_PATH << '\n'
                  << "Correctness: exact uint32_t match\n";
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Vector-add test failed: " << error.what() << '\n';
    }
    return 1;
}
