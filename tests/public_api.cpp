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
              << (device.debugUtilsEnabled ? "yes" : "no") << '\n';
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
        testResourceLifetime();
        std::cout << "All ACE public API tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACE public API test failed: " << error.what() << '\n';
        return 1;
    }
}
