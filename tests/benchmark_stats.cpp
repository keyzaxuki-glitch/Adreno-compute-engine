#include "ace/benchmark_stats.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void requireClose(const double actual, const double expected,
                  const double tolerance, const char* message) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(message);
    }
}

using ace::internal::allFinite;
using ace::internal::cvDefined;
using ace::internal::cvPercent;
using ace::internal::interquartileRange;
using ace::internal::kBenchmarkNoiseThresholdPercent;
using ace::internal::mean;
using ace::internal::median;
using ace::internal::noiseHigh;
using ace::internal::p95;
using ace::internal::sampleStdDev;

void testMean() {
    require(mean({}) == 0.0, "mean of no samples must be zero");
    require(mean({4.0}) == 4.0, "mean of one sample must be that sample");
    requireClose(mean({1.0, 2.0, 3.0, 4.0}), 2.5, 1.0e-12,
                 "mean of 1..4 must be 2.5");
}

void testMedian() {
    require(median({}) == 0.0, "median of no samples must be zero");
    require(median({7.0}) == 7.0, "median of one sample must be that sample");
    require(median({3.0, 1.0, 2.0}) == 2.0,
            "odd-count median must be the middle value after sorting");
    require(median({4.0, 1.0, 3.0, 2.0}) == 2.5,
            "even-count median must be the mean of the middle two values");
    require(median({2.0, 2.0, 2.0}) == 2.0,
            "identical samples must have that value as median");
}

void testSampleStdDev() {
    require(sampleStdDev({}) == 0.0, "stddev of no samples must be zero");
    require(sampleStdDev({5.0}) == 0.0, "stddev of one sample must be zero");
    requireClose(sampleStdDev({1.0, 3.0}), std::sqrt(2.0), 1.0e-12,
                 "n=2 sample stddev of {1,3} must be sqrt(2)");
    requireClose(sampleStdDev({95.0, 100.0, 105.0}), 5.0, 1.0e-12,
                 "n=3 sample stddev of {95,100,105} must be 5");
    require(sampleStdDev({7.0, 7.0, 7.0, 7.0}) == 0.0,
            "identical samples must have zero stddev");
}

void testCvPercent() {
    require(cvPercent({}) == 0.0, "cv of no samples must be zero");
    require(cvPercent({5.0}) == 0.0, "cv of one sample must be zero");
    require(cvPercent({-3.0, -1.0}) == 0.0,
            "cv with a negative mean must be zero, not a claim of low noise");
    require(cvPercent({-1.0, 1.0}) == 0.0,
            "cv with a zero mean must be zero, not infinite");
    require(cvPercent({0.0, 0.0}) == 0.0,
            "cv with all-zero samples must be zero");
    requireClose(cvPercent({95.0, 100.0, 105.0}), 5.0, 0.0,
                 "cv of {95,100,105} must be exactly 5 percent");
    requireClose(cvPercent({96.0, 100.0, 104.0}), 4.0, 1.0e-12,
                 "cv of {96,100,104} must be 4 percent");
    requireClose(cvPercent({94.0, 100.0, 106.0}), 6.0, 1.0e-12,
                 "cv of {94,100,106} must be 6 percent");
}

void testCvValidity() {
    require(!cvDefined({}), "cv of no samples must be undefined");
    require(!cvDefined({5.0}), "cv of one sample must be undefined");
    require(!cvDefined({-1.0, 1.0}), "cv with a zero mean must be undefined");
    require(!cvDefined({0.0, 0.0}), "cv with an all-zero mean must be undefined");
    require(!cvDefined({-3.0, -1.0}),
            "cv with a negative mean must be undefined");
    require(cvDefined({1.0, 3.0}),
            "cv of two positive samples must be defined");
    require(cvDefined({95.0, 100.0, 105.0}),
            "cv of positive samples must be defined");
}

void testP95NearestRank() {
    require(p95({}) == 0.0, "p95 of no samples must be zero");
    require(p95({42.0}) == 42.0, "p95 of one sample must be that sample");
    require(p95({3.0, 1.0, 2.0}) == 3.0,
            "p95 of three samples must be the largest");
    require(p95({9.0, 1.0, 5.0, 2.0}) == 9.0,
            "p95 of four samples must be the largest");

    std::vector<double> hundred;
    for (int value = 100; value >= 1; --value) {
        hundred.push_back(static_cast<double>(value));
    }
    require(p95(hundred) == 95.0,
            "nearest-rank p95 of 1..100 must be 95");
}

void testInterquartileRange() {
    require(interquartileRange({}) == 0.0, "iqr of no samples must be zero");
    require(interquartileRange({4.0}) == 0.0, "iqr of one sample must be zero");
    require(interquartileRange({1.0, 2.0, 3.0}) == 2.0,
            "iqr of {1,2,3} must be 2 with Tukey hinges");
    require(interquartileRange({1.0, 2.0, 3.0, 4.0}) == 2.0,
            "iqr of {1,2,3,4} must be 2 with Tukey hinges");
    require(interquartileRange({5.0, 1.0, 4.0, 2.0, 3.0}) == 3.0,
            "iqr of {1,2,3,4,5} must be 3 with Tukey hinges");
    require(interquartileRange({7.0, 7.0, 7.0, 7.0}) == 0.0,
            "identical samples must have zero iqr");
}

void testInputIsNotMutated() {
    const std::vector<double> values{3.0, 1.0, 2.0};
    median(values);
    p95(values);
    interquartileRange(values);
    sampleStdDev(values);
    mean(values);
    require(values[0] == 3.0 && values[1] == 1.0 && values[2] == 2.0,
            "statistics must not reorder the caller's samples");
}

void testNonFiniteInput() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    require(allFinite({}), "an empty sequence is finite");
    require(allFinite({1.0, 2.0, 3.0}), "finite samples are finite");
    require(!allFinite({1.0, nan}), "NaN must make the sequence non-finite");
    require(!allFinite({1.0, inf}), "positive infinity must be rejected");
    require(!allFinite({1.0, -inf}), "negative infinity must be rejected");

    const std::vector<std::vector<double>> invalid{
        {nan},
        {1.0, nan},
        {1.0, inf},
        {1.0, -inf},
        {1.0, nan, inf, 3.0},
    };
    for (const auto& values : invalid) {
        require(mean(values) == 0.0,
                "mean must be neutral for non-finite input");
        require(median(values) == 0.0,
                "median must be neutral for non-finite input");
        require(sampleStdDev(values) == 0.0,
                "stddev must be neutral for non-finite input");
        require(p95(values) == 0.0,
                "p95 must be neutral for non-finite input");
        require(interquartileRange(values) == 0.0,
                "iqr must be neutral for non-finite input");
        require(cvPercent(values) == 0.0,
                "cv must be neutral for non-finite input");
        require(!cvDefined(values),
                "cv must be undefined for non-finite input");
        require(!noiseHigh(cvPercent(values), values.size()),
                "non-finite input must never claim noise");
    }
}

void testOverflowInputs() {
    // Finite samples whose CV overflows even though mean and stddev are finite:
    // mean ~ 3.33e-161, stddev = 8e153, so stddev * 100 / mean is infinite.
    const std::vector<double> cvOverflow{8.0e153, -8.0e153, 1.0e-160};
    require(allFinite(cvOverflow),
            "cv overflow fixture samples must be finite");
    require(std::isfinite(mean(cvOverflow)) && mean(cvOverflow) > 0.0,
            "cv overflow fixture mean must be finite and positive");
    require(std::isfinite(sampleStdDev(cvOverflow)),
            "cv overflow fixture stddev must be finite");
    require(!cvDefined(cvOverflow),
            "cv must be undefined when the final percentage overflows");
    require(cvPercent(cvOverflow) == 0.0,
            "overflowing cv must return the neutral placeholder");
    require(!noiseHigh(cvPercent(cvOverflow), cvOverflow.size()),
            "overflowing cv must never claim noise");

    // Finite samples whose sum overflows: the mean is not finite.
    const std::vector<double> meanOverflow{1.0e308, 1.0e308, 1.0e308};
    require(allFinite(meanOverflow),
            "mean overflow fixture samples must be finite");
    require(!std::isfinite(mean(meanOverflow)),
            "mean must surface the overflowing sum, not a finite substitute");
    require(!cvDefined(meanOverflow),
            "cv must be undefined when the mean overflows");
    require(cvPercent(meanOverflow) == 0.0,
            "undefined cv from mean overflow must be the neutral placeholder");
    require(!noiseHigh(cvPercent(meanOverflow), meanOverflow.size()),
            "mean overflow must never claim noise");
}

void testNoiseThreshold() {
    require(kBenchmarkNoiseThresholdPercent == 5.0,
            "noise threshold must be 5 percent");

    const double below = cvPercent({96.0, 100.0, 104.0});
    const double exact = cvPercent({95.0, 100.0, 105.0});
    const double above = cvPercent({94.0, 100.0, 106.0});
    const double justBelow = cvPercent({95.001, 100.0, 104.999});
    const double justAbove = cvPercent({94.996, 100.0, 105.004});

    require(!noiseHigh(below, 3U), "cv below the threshold must not be noise");
    require(!noiseHigh(exact, 3U), "cv at exactly the threshold must not be noise");
    require(noiseHigh(above, 3U), "cv above the threshold must be noise");
    requireClose(justBelow, 4.999, 1.0e-12,
                 "cv 4.999% fixture must remain below the threshold");
    requireClose(justAbove, 5.004, 1.0e-12,
                 "cv 5.004% fixture must remain above the threshold");
    require(!noiseHigh(justBelow, 3U), "cv 4.999% must not be noise");
    require(noiseHigh(justAbove, 3U), "cv 5.004% must be noise");

    require(!noiseHigh(99.0, 0U), "no samples must never claim noise");
    require(!noiseHigh(99.0, 1U),
            "a single sample must never claim noise");
    require(!noiseHigh(cvPercent({-1.0, 1.0}), 2U),
            "undefined cv must never claim noise");
    require(!noiseHigh(cvPercent({0.0, 0.0}), 2U),
            "zero-mean cv must never claim noise");
}

} // namespace

int main() {
    try {
        testMean();
        testMedian();
        testSampleStdDev();
        testCvPercent();
        testCvValidity();
        testP95NearestRank();
        testInterquartileRange();
        testInputIsNotMutated();
        testNonFiniteInput();
        testOverflowInputs();
        testNoiseThreshold();
        std::cout << "Benchmark statistics checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark statistics checks failed: "
                  << error.what() << '\n';
        return 1;
    }
}
