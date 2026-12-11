#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ace {
namespace benchmark {
namespace detail {

// The callback may run concurrently and must be safe for distinct row indices.
// On failure, new row callbacks are cancelled and all started workers are joined
// before the original exception is rethrown.
template <typename Function>
void parallelForRows(std::uint32_t rows, std::uint32_t requestedThreads,
                     Function&& function) {
    if (rows == 0U) return;

    const std::uint32_t workers =
        std::max(1U, std::min(rows, requestedThreads));

    std::atomic<bool> cancelled{false};
    std::mutex exceptionMutex;
    std::exception_ptr firstException;

    const auto captureException = [&]() {
        cancelled.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(exceptionMutex);
        if (!firstException) {
            firstException = std::current_exception();
        }
    };

    const auto runRange = [&](std::uint32_t first, std::uint32_t last) noexcept {
        try {
            for (std::uint32_t row = first; row < last; ++row) {
                if (cancelled.load(std::memory_order_relaxed)) break;
                function(row);
            }
        } catch (...) {
            captureException();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers - 1U);

    try {
        for (std::uint32_t worker = 0; worker + 1U < workers; ++worker) {
            if (cancelled.load(std::memory_order_relaxed)) break;

            const auto first = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(rows) * worker) / workers);
            const auto last = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(rows) * (worker + 1U)) / workers);
            threads.emplace_back(runRange, first, last);
        }
    } catch (...) {
        const std::exception_ptr creationException = std::current_exception();
        cancelled.store(true, std::memory_order_relaxed);
        for (auto& thread : threads) {
            if (thread.joinable()) thread.join();
        }
        if (firstException) std::rethrow_exception(firstException);
        std::rethrow_exception(creationException);
    }

    const auto first = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(rows) * (workers - 1U)) / workers);
    runRange(first, rows);

    for (auto& thread : threads) {
        if (thread.joinable()) thread.join();
    }

    if (firstException) std::rethrow_exception(firstException);
}

} // namespace detail
} // namespace benchmark
} // namespace ace
