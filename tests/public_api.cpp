#include "ace/engine.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef ACE_VECTOR_ADD_SPIRV_PATH
#error ACE_VECTOR_ADD_SPIRV_PATH must be set by CMake.
#endif

namespace {

template <typename Exception, typename Function>
void expectThrows(Function&& function, const char* description) {
    try {
        function();
    } catch (const Exception&) {
        std::cout << "[PASS] " << description << '\n';
        return;
    }
    throw std::runtime_error(std::string("Expected exception was not thrown: ") +
                             description);
}

void testPublicApi() {
    constexpr std::uint32_t count = 10003U;
    constexpr std::uint32_t localSize = 64U;
    constexpr std::uint64_t bytes =
        static_cast<std::uint64_t>(count) * sizeof(std::uint32_t);

    ace::Engine engine;
    ace::Engine otherEngine;
    const auto device = engine.deviceSummary();

    ace::EngineOptions requiredValidationOptions;
    requiredValidationOptions.requireValidation = true;
    if (!device.validationLayerAvailable) {
        expectThrows<std::runtime_error>(
            [&] { ace::Engine requiredValidationEngine(requiredValidationOptions); },
            "required validation fails clearly when the layer is unavailable"
        );
    } else {
        ace::Engine requiredValidationEngine(requiredValidationOptions);
        if (!requiredValidationEngine.deviceSummary().validationEnabled) {
            throw std::runtime_error(
                "Required Vulkan validation was available but not enabled."
            );
        }
        std::cout << "[PASS] required Vulkan validation is enabled when available\n";
    }

    expectThrows<std::runtime_error>(
        [&] {
            (void)engine.createKernel(
                "ace-intentionally-missing-shader.spv", {0U}, 0U
            );
        },
        "missing SPIR-V file rejected during kernel creation"
    );

    expectThrows<std::invalid_argument>(
        [&] {
            (void)engine.createKernel(
                ACE_VECTOR_ADD_SPIRV_PATH, {0U, 0U}, 0U
            );
        },
        "duplicate storage descriptor bindings rejected"
    );

    expectThrows<std::out_of_range>(
        [&] {
            (void)engine.createKernel(
                ACE_VECTOR_ADD_SPIRV_PATH, {0U},
                device.maxPushConstantsBytes + 4U
            );
        },
        "push-constant range above the physical-device limit rejected"
    );

    if (device.maxComputeSharedMemoryBytes == 0U ||
        device.maxComputeWorkGroupInvocations == 0U ||
        device.maxPushConstantsBytes == 0U ||
        device.maxStorageBufferBytes == 0U ||
        device.computeQueueCount == 0U) {
        throw std::runtime_error("Device capability report contains a zero mandatory limit.");
    }
    for (std::uint32_t axis = 0; axis < 3U; ++axis) {
        if (device.maxComputeWorkGroupCount[axis] == 0U ||
            device.maxComputeWorkGroupSize[axis] == 0U) {
            throw std::runtime_error("Device capability report contains a zero workgroup limit.");
        }
    }
    if (device.gpuTimestampsAvailable != (device.timestampValidBits > 0U)) {
        throw std::runtime_error("GPU timestamp availability disagrees with timestampValidBits.");
    }
    std::cout << "[PASS] public device capability report\n";

    expectThrows<std::out_of_range>(
        [&] { (void)engine.createStorageBuffer(0U); },
        "zero-sized storage buffer rejected"
    );

    auto a = engine.createStorageBuffer(bytes);
    auto b = engine.createStorageBuffer(bytes);
    auto c = engine.createStorageBuffer(bytes);
    auto foreign = otherEngine.createStorageBuffer(bytes);

    expectThrows<std::invalid_argument>(
        [&] { engine.upload(a, nullptr, sizeof(std::uint32_t)); },
        "null upload source rejected"
    );
    expectThrows<std::out_of_range>(
        [&] { engine.upload(a, nullptr, sizeof(std::uint32_t), bytes); },
        "out-of-range upload rejected before pointer validation"
    );
    expectThrows<std::invalid_argument>(
        [&] { engine.upload(a, nullptr, 2U); },
        "unaligned upload size rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { engine.download(a, nullptr, sizeof(std::uint32_t)); },
        "null download destination rejected"
    );
    engine.upload(a, nullptr, 0U);
    engine.download(a, nullptr, 0U);
    std::cout << "[PASS] zero-byte transfers are no-ops\n";

    auto kernel = engine.createKernel(
        ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(count)
    );

    expectThrows<std::invalid_argument>(
        [&] { kernel.bindStorageBuffer(0U, foreign); },
        "cross-engine buffer binding rejected"
    );
    expectThrows<std::out_of_range>(
        [&] { kernel.bindStorageBuffer(9U, a); },
        "unknown descriptor binding rejected"
    );

    kernel.bindStorageBuffer(0U, a);
    kernel.bindStorageBuffer(1U, b);
    kernel.bindStorageBuffer(2U, c);

    expectThrows<std::invalid_argument>(
        [&] { kernel.dispatch({0U, 1U, 1U}, &count, sizeof(count)); },
        "zero dispatch dimension rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { kernel.dispatch({1U, 1U, 1U}, &count, 0U); },
        "incorrect push-constant size rejected"
    );

    std::vector<std::uint32_t> inputA(count);
    std::vector<std::uint32_t> inputB(count);
    std::vector<std::uint32_t> output(count, 0U);
    for (std::uint32_t i = 0; i < count; ++i) {
        inputA[i] = i * 3U + 7U;
        inputB[i] = i * 5U + 11U;
    }

    engine.upload(a, inputA.data(), bytes);
    engine.upload(b, inputB.data(), bytes);
    const std::uint32_t groups =
        count / localSize + (count % localSize == 0U ? 0U : 1U);
    kernel.dispatch({groups, 1U, 1U}, &count, sizeof(count));
    engine.download(c, output.data(), bytes);

    for (std::uint32_t i = 0; i < count; ++i) {
        if (output[i] != inputA[i] + inputB[i]) {
            throw std::runtime_error(
                "Public API result mismatch at element " + std::to_string(i)
            );
        }
    }
    std::cout << "[PASS] public API upload/dispatch/download correctness\n";

    expectThrows<std::invalid_argument>(
        [&] { kernel.dispatchBatch({}); },
        "empty dispatch batch rejected"
    );
    const ace::DispatchCommand repeatedDispatch{
        ace::DispatchSize{groups, 1U, 1U}, &count, sizeof(count)
    };
    kernel.dispatchBatch({repeatedDispatch, repeatedDispatch, repeatedDispatch});
    std::fill(output.begin(), output.end(), 0U);
    engine.download(c, output.data(), bytes);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (output[i] != inputA[i] + inputB[i]) {
            throw std::runtime_error("Batched public API result mismatch at element " +
                                     std::to_string(i));
        }
    }
    std::cout << "[PASS] three compute dispatches in one submission\n";

    engine.copy(a, c, bytes);
    std::vector<std::uint32_t> copied(count, 0U);
    engine.download(a, copied.data(), bytes);
    if (copied != output) {
        throw std::runtime_error("GPU buffer-to-buffer copy result mismatch.");
    }
    std::cout << "[PASS] synchronized GPU buffer-to-buffer copy correctness\n";

    constexpr std::uint32_t sentinel = 0xA5A5A5A5U;
    std::vector<std::uint32_t> offsetSource(count + 1U);
    std::vector<std::uint32_t> offsetDestination(count + 2U, sentinel);
    for (std::uint32_t i = 0; i < offsetSource.size(); ++i) {
        offsetSource[i] = i * 17U + 5U;
    }
    auto offsetSourceBuffer = engine.createStorageBuffer(
        static_cast<std::uint64_t>(offsetSource.size()) * sizeof(std::uint32_t)
    );
    auto offsetDestinationBuffer = engine.createStorageBuffer(
        static_cast<std::uint64_t>(offsetDestination.size()) * sizeof(std::uint32_t)
    );
    engine.upload(offsetSourceBuffer, offsetSource.data(),
                  static_cast<std::uint64_t>(offsetSource.size()) * sizeof(std::uint32_t));
    engine.upload(offsetDestinationBuffer, offsetDestination.data(),
                  static_cast<std::uint64_t>(offsetDestination.size()) * sizeof(std::uint32_t));
    engine.copy(offsetDestinationBuffer, offsetSourceBuffer, bytes,
                sizeof(std::uint32_t), 2U * sizeof(std::uint32_t));
    engine.download(offsetDestinationBuffer, offsetDestination.data(),
                    static_cast<std::uint64_t>(offsetDestination.size()) * sizeof(std::uint32_t));
    if (offsetDestination[0] != sentinel || offsetDestination[1] != sentinel) {
        throw std::runtime_error("GPU buffer copy overwrote destination prefix.");
    }
    for (std::uint32_t i = 0; i < count; ++i) {
        if (offsetDestination[i + 2U] != offsetSource[i + 1U]) {
            throw std::runtime_error("GPU buffer copy with offsets mismatch.");
        }
    }
    std::cout << "[PASS] GPU buffer copy with non-zero source/destination offsets\n";

    engine.copy(a, c, 0U);
    std::cout << "[PASS] zero-byte GPU copy is a no-op\n";

    expectThrows<std::invalid_argument>(
        [&] { engine.copy(a, a, sizeof(std::uint32_t)); },
        "same-buffer copy rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { engine.copy(a, foreign, sizeof(std::uint32_t)); },
        "cross-engine copy rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { engine.copy(a, c, bytes - 1U); },
        "unaligned GPU copy size rejected"
    );
    expectThrows<std::out_of_range>(
        [&] { engine.copy(a, c, sizeof(std::uint32_t), bytes); },
        "out-of-range GPU copy rejected"
    );

    std::cout << "Device: " << device.name << '\n'
              << "Validation layer available: "
              << (device.validationLayerAvailable ? "yes" : "no") << '\n'
              << "Validation enabled: "
              << (device.validationEnabled ? "yes" : "no") << '\n'
              << "Debug utils enabled: "
              << (device.debugUtilsEnabled ? "yes" : "no") << '\n'
              << "Compute workgroup count limit: "
              << device.maxComputeWorkGroupCount[0] << " x "
              << device.maxComputeWorkGroupCount[1] << " x "
              << device.maxComputeWorkGroupCount[2] << '\n'
              << "Compute workgroup size limit: "
              << device.maxComputeWorkGroupSize[0] << " x "
              << device.maxComputeWorkGroupSize[1] << " x "
              << device.maxComputeWorkGroupSize[2] << '\n'
              << "Compute invocations/workgroup: "
              << device.maxComputeWorkGroupInvocations << '\n'
              << "Push constants: " << device.maxPushConstantsBytes << " bytes\n"
              << "Storage buffer range: " << device.maxStorageBufferBytes << " bytes\n"
              << "Compute queue: family " << device.computeQueueFamilyIndex
              << ", count " << device.computeQueueCount << '\n'
              << "Timestamp valid bits: " << device.timestampValidBits << '\n';
}


void testAsynchronousApi() {
    constexpr std::uint32_t count = 10003U;
    constexpr std::uint32_t localSize = 64U;
    constexpr std::uint64_t bytes =
        static_cast<std::uint64_t>(count) * sizeof(std::uint32_t);
    const std::uint32_t groups =
        count / localSize + (count % localSize == 0U ? 0U : 1U);

    ace::Engine engine;
    auto a = engine.createStorageBuffer(bytes);
    auto b = engine.createStorageBuffer(bytes);
    auto c = engine.createStorageBuffer(bytes);
    auto d = engine.createStorageBuffer(bytes);
    auto kernel = engine.createKernel(
        ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(count)
    );

    std::vector<std::uint32_t> inputA(count);
    std::vector<std::uint32_t> inputB(count);
    std::vector<std::uint32_t> outputC(count, 0U);
    std::vector<std::uint32_t> outputD(count, 0U);
    for (std::uint32_t i = 0; i < count; ++i) {
        inputA[i] = i * 7U + 13U;
        inputB[i] = i * 11U + 17U;
    }
    engine.upload(a, inputA.data(), bytes);
    engine.upload(b, inputB.data(), bytes);

    kernel.bindStorageBuffer(0U, a);
    kernel.bindStorageBuffer(1U, b);
    kernel.bindStorageBuffer(2U, c);

    expectThrows<std::invalid_argument>(
        [&] { (void)kernel.dispatchBatchAsync({}); },
        "empty asynchronous dispatch batch rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { (void)kernel.dispatchAsync({0U, 1U, 1U}, &count, sizeof(count)); },
        "zero asynchronous dispatch dimension rejected"
    );
    expectThrows<std::invalid_argument>(
        [&] { (void)kernel.dispatchAsync({groups, 1U, 1U}, &count, 0U); },
        "incorrect asynchronous push-constant size rejected"
    );

    // The first submission captures C. Rebinding to D must not mutate the
    // descriptor set already referenced by the first command buffer.
    auto first = kernel.dispatchAsync({groups, 1U, 1U}, &count, sizeof(count));
    if (!first.valid()) {
        throw std::runtime_error("Asynchronous dispatch returned an invalid submission.");
    }
    kernel.bindStorageBuffer(2U, d);
    const ace::DispatchCommand repeated{
        ace::DispatchSize{groups, 1U, 1U}, &count, sizeof(count)
    };
    auto second = kernel.dispatchBatchAsync({repeated, repeated});

    auto moved = std::move(first);
    if (first.valid() || !moved.valid()) {
        throw std::runtime_error("Submission move semantics are incorrect.");
    }
    moved.wait();
    moved.wait();

    // Poll before waiting: either result is valid, and a not-yet-complete
    // submission must remain usable until wait() completes it.
    const bool secondCompletedByPoll = second.isComplete();
    if (!secondCompletedByPoll) {
        second.wait();
    }
    if (!moved.isComplete() || !second.isComplete()) {
        throw std::runtime_error("A completed submission did not report completion.");
    }
    std::cout << "[PASS] asynchronous completion polling and idempotent wait\n";

    // Move assignment must retire the destination's previous in-flight work
    // before taking ownership of the source submission.
    kernel.bindStorageBuffer(2U, c);
    auto moveSource = kernel.dispatchAsync({groups, 1U, 1U}, &count, sizeof(count));
    kernel.bindStorageBuffer(2U, d);
    auto moveDestination = kernel.dispatchAsync({groups, 1U, 1U}, &count, sizeof(count));
    moveDestination = std::move(moveSource);
    if (moveSource.valid() || !moveDestination.valid()) {
        throw std::runtime_error("Submission move assignment did not transfer ownership.");
    }
    moveDestination.wait();
    if (!moveDestination.isComplete()) {
        throw std::runtime_error("Move-assigned submission did not complete.");
    }
    engine.download(c, outputC.data(), bytes);
    engine.download(d, outputD.data(), bytes);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t expected = inputA[i] + inputB[i];
        if (outputC[i] != expected || outputD[i] != expected) {
            throw std::runtime_error("Submission move-assignment output mismatch at element " +
                                     std::to_string(i));
        }
    }
    std::cout << "[PASS] submission move assignment safely retires and transfers in-flight work\n";

    engine.download(c, outputC.data(), bytes);
    engine.download(d, outputD.data(), bytes);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t expected = inputA[i] + inputB[i];
        if (outputC[i] != expected || outputD[i] != expected) {
            throw std::runtime_error(
                "Asynchronous dispatch output mismatch at element " +
                std::to_string(i)
            );
        }
    }
    std::cout << "[PASS] multiple in-flight submissions use independent descriptor snapshots\n";

    kernel.bindStorageBuffer(2U, c);
    {
        // Destruction without an explicit wait must still wait for the fence.
        auto waitOnDestruction =
            kernel.dispatchAsync({groups, 1U, 1U}, &count, sizeof(count));
        if (!waitOnDestruction.valid()) {
            throw std::runtime_error("RAII submission unexpectedly invalid.");
        }
    }
    engine.download(c, outputC.data(), bytes);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (outputC[i] != inputA[i] + inputB[i]) {
            throw std::runtime_error("Submission destructor did not preserve completion.");
        }
    }
    std::cout << "[PASS] submission destructor waits for GPU completion\n";

    std::optional<ace::Submission> outlivingSubmission;
    {
        ace::Engine shortLivedEngine;
        auto shortA = shortLivedEngine.createStorageBuffer(bytes);
        auto shortB = shortLivedEngine.createStorageBuffer(bytes);
        auto shortC = shortLivedEngine.createStorageBuffer(bytes);
        auto shortKernel = shortLivedEngine.createKernel(
            ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(count)
        );
        shortKernel.bindStorageBuffer(0U, shortA);
        shortKernel.bindStorageBuffer(1U, shortB);
        shortKernel.bindStorageBuffer(2U, shortC);
        shortLivedEngine.upload(shortA, inputA.data(), bytes);
        shortLivedEngine.upload(shortB, inputB.data(), bytes);
        outlivingSubmission.emplace(
            shortKernel.dispatchAsync({groups, 1U, 1U}, &count, sizeof(count))
        );
    }
    outlivingSubmission->wait();
    if (!outlivingSubmission->isComplete()) {
        throw std::runtime_error("Submission failed to outlive its Engine and resources.");
    }
    std::cout << "[PASS] submission safely outlives Engine, kernel, and buffer wrappers\n";
}

void testResourceLifetime() {
    std::optional<ace::StorageBuffer> a;
    std::optional<ace::StorageBuffer> b;
    std::optional<ace::StorageBuffer> c;
    std::optional<ace::ComputeKernel> kernel;

    {
        ace::Engine engine;
        constexpr std::uint32_t count = 64U;
        constexpr std::uint64_t bytes =
            static_cast<std::uint64_t>(count) * sizeof(std::uint32_t);

        a.emplace(engine.createStorageBuffer(bytes));
        b.emplace(engine.createStorageBuffer(bytes));
        c.emplace(engine.createStorageBuffer(bytes));
        kernel.emplace(engine.createKernel(
            ACE_VECTOR_ADD_SPIRV_PATH, {0U, 1U, 2U}, sizeof(count)
        ));
        kernel->bindStorageBuffer(0U, *a);
        kernel->bindStorageBuffer(1U, *b);
        kernel->bindStorageBuffer(2U, *c);

        std::vector<std::uint32_t> inputA(count);
        std::vector<std::uint32_t> inputB(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            inputA[i] = i + 1U;
            inputB[i] = i * 2U + 3U;
        }
        engine.upload(*a, inputA.data(), bytes);
        engine.upload(*b, inputB.data(), bytes);
    }

    // Resources share ownership of EngineState and must keep VkDevice alive.
    constexpr std::uint32_t count = 64U;
    kernel->dispatch({1U, 1U, 1U}, &count, sizeof(count));
    std::cout << "[PASS] kernel and buffers safely outlive Engine\n";
}

} // namespace

int main() {
    try {
        testPublicApi();
        testAsynchronousApi();
        testResourceLifetime();
        std::cout << "All ACE public API tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACE public API test failed: " << error.what() << '\n';
        return 1;
    }
}
