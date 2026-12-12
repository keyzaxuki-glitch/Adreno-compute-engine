#pragma once

#include <cstdint>
#include <string>

namespace ace::internal {

enum class TestStatus {
    Pass,
    Fail,
    Skip,
    NotRun,
    Disabled,
};

inline const char* testStatusName(const TestStatus status) {
    switch (status) {
    case TestStatus::Pass: return "PASS";
    case TestStatus::Fail: return "FAIL";
    case TestStatus::Skip: return "SKIP";
    case TestStatus::NotRun: return "NOT RUN";
    case TestStatus::Disabled: return "DISABLED";
    }
    return "UNKNOWN";
}

struct TestCounts {
    std::uint32_t passed = 0;
    std::uint32_t failed = 0;
    std::uint32_t skipped = 0;
    std::uint32_t notRun = 0;
    std::uint32_t disabled = 0;

    void record(const TestStatus status) {
        switch (status) {
        case TestStatus::Pass: ++passed; break;
        case TestStatus::Fail: ++failed; break;
        case TestStatus::Skip: ++skipped; break;
        case TestStatus::NotRun: ++notRun; break;
        case TestStatus::Disabled: ++disabled; break;
        }
    }

    std::uint32_t accounted() const {
        return passed + failed + skipped + notRun + disabled;
    }
};

struct CandidateCoverage {
    bool enabled = false;
    std::uint32_t scheduled = 0;
    std::uint32_t requiredPasses = 0;
    TestCounts counts;

    bool complete() const {
        return enabled && scheduled == requiredPasses &&
               counts.passed == requiredPasses && counts.failed == 0 &&
               counts.skipped == 0 && counts.notRun == 0 &&
               counts.disabled == 0;
    }
};

inline void markRemainingNotRun(TestCounts& counts,
                                const std::uint32_t scheduled) {
    const std::uint32_t accounted = counts.accounted();
    if (accounted < scheduled) {
        counts.notRun += scheduled - accounted;
    }
}

inline bool coverageSucceeded(const TestCounts& baseline,
                              const CandidateCoverage& candidate,
                              const bool requireCandidateCoverage) {
    if (baseline.failed != 0 || baseline.notRun != 0) return false;
    if (!candidate.enabled) return !requireCandidateCoverage;
    if (candidate.counts.failed != 0 || candidate.counts.notRun != 0) return false;
    if (!requireCandidateCoverage) return true;
    return candidate.complete();
}

inline std::string testCountsText(const std::uint32_t scheduled,
                                  const TestCounts& counts) {
    return "scheduled=" + std::to_string(scheduled) +
           " pass=" + std::to_string(counts.passed) +
           " fail=" + std::to_string(counts.failed) +
           " skip=" + std::to_string(counts.skipped) +
           " not_run=" + std::to_string(counts.notRun) +
           " disabled=" + std::to_string(counts.disabled);
}

} // namespace ace::internal
