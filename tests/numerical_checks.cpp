#include "ace/numerical_check.hpp"
#include "ace/test_status.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

using ace::internal::CandidateCoverage;
using ace::internal::NumericalCheck;
using ace::internal::NumericalMismatch;
using ace::internal::TestCounts;
using ace::internal::TestStatus;

NumericalCheck check(const float actual, const float reference,
                     const float absoluteTolerance = 1.0e-4F,
                     const float relativeTolerance = 1.0e-4F) {
    return ace::internal::checkNumericalMatch(
        actual, reference, absoluteTolerance, relativeTolerance);
}

void testFiniteValues() {
    require(check(1.0F, 1.0F).matches, "equal finite values must match");
    require(check(1.000001F, 1.0F).matches,
            "finite values inside tolerance must match");
    const NumericalCheck mismatch = check(2.0F, 1.0F);
    require(!mismatch.matches, "finite values outside tolerance must fail");
    require(mismatch.reason == NumericalMismatch::ExceedsTolerance,
            "finite mismatch must report tolerance overflow");
}

void testNonFiniteActual() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const NumericalCheck nanCheck = check(nan, 1.0F);
    require(!nanCheck.matches &&
                nanCheck.reason == NumericalMismatch::NonFiniteActual,
            "NaN actual must fail");
    const NumericalCheck positiveInfCheck = check(inf, 1.0F);
    require(!positiveInfCheck.matches &&
                positiveInfCheck.reason == NumericalMismatch::NonFiniteActual,
            "positive infinite actual must fail");
    const NumericalCheck negativeInfCheck = check(-inf, 1.0F);
    require(!negativeInfCheck.matches &&
                negativeInfCheck.reason == NumericalMismatch::NonFiniteActual,
            "negative infinite actual must fail");
}

void testNonFiniteReference() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const NumericalCheck nanCheck = check(1.0F, nan);
    require(!nanCheck.matches &&
                nanCheck.reason == NumericalMismatch::NonFiniteReference,
            "NaN reference must fail");
    const NumericalCheck positiveInfCheck = check(1.0F, inf);
    require(!positiveInfCheck.matches &&
                positiveInfCheck.reason == NumericalMismatch::NonFiniteReference,
            "positive infinite reference must fail");
    const NumericalCheck negativeInfCheck = check(1.0F, -inf);
    require(!negativeInfCheck.matches &&
                negativeInfCheck.reason == NumericalMismatch::NonFiniteReference,
            "negative infinite reference must fail");
}

void testInvalidTolerances() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    require(check(1.0F, 1.0F, inf, 1.0e-4F).reason ==
                NumericalMismatch::NonFiniteAbsoluteTolerance,
            "infinite absolute tolerance must fail");
    require(check(1.0F, 1.0F, 1.0e-4F, nan).reason ==
                NumericalMismatch::NonFiniteRelativeTolerance,
            "NaN relative tolerance must fail");
    require(check(1.0F, 1.0F, -1.0F, 1.0e-4F).reason ==
                NumericalMismatch::NegativeTolerance,
            "negative absolute tolerance must fail");
    require(check(1.0F, 1.0F, 1.0e-4F, -1.0F).reason ==
                NumericalMismatch::NegativeTolerance,
            "negative relative tolerance must fail");
}

void testNonFiniteCalculatedValues() {
    const float maximum = std::numeric_limits<float>::max();
    require(check(0.0F, maximum, 0.0F, maximum).reason ==
                NumericalMismatch::NonFiniteTolerance,
            "overflowing calculated tolerance must fail");
    require(check(maximum, -maximum, 0.0F, 0.0F).reason ==
                NumericalMismatch::NonFiniteDifference,
            "overflowing absolute difference must fail");
}

TestCounts passingBaseline() {
    TestCounts baseline;
    baseline.passed = 6U;
    return baseline;
}

CandidateCoverage completeCandidate() {
    CandidateCoverage candidate;
    candidate.enabled = true;
    candidate.scheduled = 7U;
    candidate.requiredPasses = 7U;
    candidate.counts.passed = 7U;
    return candidate;
}

void testCoverageAccounting() {
    const TestCounts baseline = passingBaseline();
    CandidateCoverage candidate = completeCandidate();
    require(ace::internal::coverageSucceeded(baseline, candidate, true),
            "seven candidate passes must satisfy strict coverage");

    candidate.counts.passed = 6U;
    candidate.counts.skipped = 1U;
    require(ace::internal::coverageSucceeded(baseline, candidate, false),
            "default mode must allow skipped candidate coverage");
    require(!ace::internal::coverageSucceeded(baseline, candidate, true),
            "strict mode must reject skipped candidate coverage");

    candidate.counts.skipped = 0U;
    candidate.counts.failed = 1U;
    require(!ace::internal::coverageSucceeded(baseline, candidate, false),
            "candidate failure must fail default mode");

    candidate.counts.failed = 0U;
    candidate.counts.notRun = 1U;
    require(!ace::internal::coverageSucceeded(baseline, candidate, false),
            "candidate not-run must fail default mode");

    CandidateCoverage disabled;
    disabled.enabled = false;
    disabled.scheduled = 7U;
    disabled.requiredPasses = 7U;
    disabled.counts.disabled = 7U;
    require(ace::internal::coverageSucceeded(baseline, disabled, false),
            "default mode must allow a disabled candidate feature");
    require(!ace::internal::coverageSucceeded(baseline, disabled, true),
            "strict mode must reject a disabled candidate feature");

    TestCounts baselineWithSkip;
    baselineWithSkip.passed = 5U;
    baselineWithSkip.skipped = 1U;
    require(ace::internal::coverageSucceeded(
                baselineWithSkip, completeCandidate(), false),
            "default mode must allow baseline capability skips");
    require(ace::internal::coverageSucceeded(
                baselineWithSkip, completeCandidate(), true),
            "strict candidate coverage must allow baseline capability skips");
}

} // namespace

int main() {
    try {
        testFiniteValues();
        testNonFiniteActual();
        testNonFiniteReference();
        testInvalidTolerances();
        testNonFiniteCalculatedValues();
        testCoverageAccounting();
        std::cout << "Numerical and coverage checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Numerical and coverage checks failed: "
                  << error.what() << '\n';
        return 1;
    }
}
