#include "parallel_for_rows.hpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void testRowCoverage() {
    std::vector<std::uint32_t> visits(1003U, 0U);
    ace::benchmark::detail::parallelForRows(
        static_cast<std::uint32_t>(visits.size()), 4U,
        [&](std::uint32_t row) { ++visits[row]; });

    for (std::size_t row = 0; row < visits.size(); ++row) {
        require(visits[row] == 1U, "parallel row partition missed or repeated a row");
    }

    std::atomic<std::uint32_t> smallRowsVisited{0U};
    ace::benchmark::detail::parallelForRows(
        3U, 32U, [&](std::uint32_t) {
            smallRowsVisited.fetch_add(1U, std::memory_order_relaxed);
        });
    require(smallRowsVisited.load(std::memory_order_relaxed) == 3U,
            "worker count was not capped by row count");

    bool calledForZeroRows = false;
    ace::benchmark::detail::parallelForRows(
        0U, 4U, [&](std::uint32_t) { calledForZeroRows = true; });
    require(!calledForZeroRows, "zero-row workload invoked its callback");
}

void testExceptionPropagation(std::uint32_t failingRow,
                              const std::string& expectedMessage) {
    constexpr std::uint32_t rows = 8U;
    constexpr std::uint32_t workers = 4U;

    std::atomic<std::uint32_t> entered{0U};
    std::atomic<std::uint32_t> active{0U};

    struct ActiveGuard {
        std::atomic<std::uint32_t>& active;
        ~ActiveGuard() { active.fetch_sub(1U, std::memory_order_relaxed); }
    };

    bool caughtExpected = false;
    try {
        ace::benchmark::detail::parallelForRows(
            rows, workers, [&](std::uint32_t row) {
                active.fetch_add(1U, std::memory_order_relaxed);
                ActiveGuard guard{active};

                entered.fetch_add(1U, std::memory_order_release);
                while (entered.load(std::memory_order_acquire) < workers) {
                    std::this_thread::yield();
                }

                if (row == failingRow) {
                    throw std::runtime_error(expectedMessage);
                }
            });
    } catch (const std::runtime_error& error) {
        caughtExpected = error.what() == expectedMessage;
    }

    require(caughtExpected, "parallelForRows did not propagate the original exception");
    require(active.load(std::memory_order_relaxed) == 0U,
            "parallelForRows returned before all callbacks had exited");
}

} // namespace

int main() {
    try {
        testRowCoverage();
        testExceptionPropagation(0U, "worker callback failure");
        testExceptionPropagation(6U, "calling-thread callback failure");
        std::cout << "parallelForRows tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "parallelForRows tests failed: " << error.what() << '\n';
        return 1;
    }
}
