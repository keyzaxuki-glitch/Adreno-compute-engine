#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ace::internal {

// Shared statistics for the ACE benchmark harnesses.
//
// Conventions:
// - Input order is irrelevant: every function copies before sorting and never
//   mutates the caller's samples.
// - Non-finite samples (NaN, +inf, -inf) are rejected as a whole, never
//   dropped: if any sample is non-finite, every statistic returns 0.0 and
//   cvDefined() returns false. Non-finite values are never passed to
//   std::sort(). 0.0 is therefore a neutral placeholder for "no valid
//   statistic", not a measurement, and callers that print results must report
//   invalid input explicitly instead of printing the placeholder.
// - Empty input is defined: mean, median, sampleStdDev, p95, cvPercent, and
//   interquartileRange all return 0.0.
// - sampleStdDev uses the sample denominator (n-1); fewer than 2 samples
//   return 0.0.
// - mean and sampleStdDev return the overflowing (non-finite) value when a
//   finite input set overflows their intermediate sums; they never substitute
//   a finite-looking number. cvDefined() rejects such input and cvPercent()
//   returns 0.0, so a valid CV is always a finite number.
// - cvPercent = sampleStdDev * 100.0 / mean. It is valid only when
//   cvDefined() is true and returns 0.0 otherwise. cvDefined() checks every
//   intermediate and the final value, so cvDefined() implies a finite
//   cvPercent(). A 0.0 result therefore never means "zero variation"; callers
//   must test cvDefined() before reporting a CV and must combine it with
//   noiseHigh() before claiming noise.
// - p95 uses the nearest-rank method: rank = ceil(0.95 * n), and the result
//   is the 1-based rank-th smallest sample (95*n is evaluated with integer
//   arithmetic so the rank is exact, not floating-point rounded).
// - interquartileRange uses Tukey hinges: Q1 is the median of the lower half
//   and Q3 the median of the upper half; for an odd sample count the overall
//   median is excluded from both halves. Fewer than 2 samples return 0.0.

inline constexpr double kBenchmarkNoiseThresholdPercent = 5.0;

// True when every sample is finite. An empty sequence is finite by definition.
inline bool allFinite(const std::vector<double>& values) noexcept {
    for (const double value : values) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

inline double mean(const std::vector<double>& values) {
    if (values.empty() || !allFinite(values)) return 0.0;
    double sum = 0.0;
    for (const double value : values) sum += value;
    return sum / static_cast<double>(values.size());
}

inline double median(const std::vector<double>& values) {
    if (values.empty() || !allFinite(values)) return 0.0;
    std::vector<double> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    const std::size_t middle = sorted.size() / 2U;
    return sorted.size() % 2U == 0U
        ? (sorted[middle - 1U] + sorted[middle]) * 0.5
        : sorted[middle];
}

inline double sampleStdDev(const std::vector<double>& values) {
    if (values.size() < 2U || !allFinite(values)) return 0.0;
    const double average = mean(values);
    double sum = 0.0;
    for (const double value : values) {
        const double deviation = value - average;
        sum += deviation * deviation;
    }
    return std::sqrt(sum / static_cast<double>(values.size() - 1U));
}

// CV is valid only for at least two finite samples with a finite, positive
// mean, a finite standard deviation, and a finite final percentage.
namespace detail {
inline bool computeCvPercent(const std::vector<double>& values,
                             double& result) {
    if (values.size() < 2U || !allFinite(values)) return false;
    const double average = mean(values);
    if (!std::isfinite(average) || !(average > 0.0)) return false;
    const double sd = sampleStdDev(values);
    if (!std::isfinite(sd)) return false;
    const double cv = sd * 100.0 / average;
    if (!std::isfinite(cv)) return false;
    result = cv;
    return true;
}
} // namespace detail

inline bool cvDefined(const std::vector<double>& values) {
    double cv = 0.0;
    return detail::computeCvPercent(values, cv);
}

inline double cvPercent(const std::vector<double>& values) {
    double cv = 0.0;
    return detail::computeCvPercent(values, cv) ? cv : 0.0;
}

inline double p95(const std::vector<double>& values) {
    if (values.empty() || !allFinite(values)) return 0.0;
    std::vector<double> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    std::size_t rank = (95U * sorted.size() + 99U) / 100U;
    if (rank > sorted.size()) rank = sorted.size();
    return sorted[rank - 1U];
}

inline double interquartileRange(const std::vector<double>& values) {
    if (values.size() < 2U || !allFinite(values)) return 0.0;
    std::vector<double> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    const std::size_t lowerCount = sorted.size() / 2U;
    const std::vector<double> lower(
        sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(lowerCount));
    const std::vector<double> upper(
        sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() - lowerCount),
        sorted.end());
    return median(upper) - median(lower);
}

// Exactly the threshold percent is not noise; only a strict excess is.
// Callers must also require cvDefined(); an undefined CV is never noise.
inline bool noiseHigh(const double cvPercentValue,
                      const std::size_t sampleCount) noexcept {
    return sampleCount >= 2U && cvPercentValue > kBenchmarkNoiseThresholdPercent;
}

} // namespace ace::internal
