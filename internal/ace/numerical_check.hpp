#pragma once

#include <cmath>
#include <cstddef>
#include <string>

namespace ace::internal {

enum class NumericalMismatch {
    None,
    NonFiniteActual,
    NonFiniteReference,
    NonFiniteAbsoluteTolerance,
    NonFiniteRelativeTolerance,
    NegativeTolerance,
    NonFiniteTolerance,
    NonFiniteDifference,
    ExceedsTolerance,
};

struct NumericalCheck {
    bool matches = false;
    NumericalMismatch reason = NumericalMismatch::None;
    float tolerance = 0.0F;
    float difference = 0.0F;
};

inline const char* numericalMismatchReason(const NumericalMismatch reason) {
    switch (reason) {
    case NumericalMismatch::None: return "values match";
    case NumericalMismatch::NonFiniteActual: return "actual value is not finite";
    case NumericalMismatch::NonFiniteReference: return "reference value is not finite";
    case NumericalMismatch::NonFiniteAbsoluteTolerance:
        return "absolute tolerance is not finite";
    case NumericalMismatch::NonFiniteRelativeTolerance:
        return "relative tolerance is not finite";
    case NumericalMismatch::NegativeTolerance: return "tolerance is negative";
    case NumericalMismatch::NonFiniteTolerance:
        return "calculated tolerance is not finite";
    case NumericalMismatch::NonFiniteDifference:
        return "absolute difference is not finite";
    case NumericalMismatch::ExceedsTolerance:
        return "absolute difference exceeds tolerance";
    }
    return "unknown numerical mismatch";
}

inline std::string numericalValueText(const float value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0.0F ? "+Inf" : "-Inf";
    return std::to_string(value);
}

inline NumericalCheck checkNumericalMatch(const float actual,
                                          const float reference,
                                          const float absoluteTolerance,
                                          const float relativeTolerance) {
    if (!std::isfinite(actual)) {
        return {false, NumericalMismatch::NonFiniteActual, 0.0F, 0.0F};
    }
    if (!std::isfinite(reference)) {
        return {false, NumericalMismatch::NonFiniteReference, 0.0F, 0.0F};
    }
    if (!std::isfinite(absoluteTolerance)) {
        return {false, NumericalMismatch::NonFiniteAbsoluteTolerance, 0.0F, 0.0F};
    }
    if (!std::isfinite(relativeTolerance)) {
        return {false, NumericalMismatch::NonFiniteRelativeTolerance, 0.0F, 0.0F};
    }
    if (absoluteTolerance < 0.0F || relativeTolerance < 0.0F) {
        return {false, NumericalMismatch::NegativeTolerance, 0.0F, 0.0F};
    }

    const float tolerance =
        absoluteTolerance + relativeTolerance * std::fabs(reference);
    if (!std::isfinite(tolerance)) {
        return {false, NumericalMismatch::NonFiniteTolerance, tolerance, 0.0F};
    }

    const float difference = std::fabs(actual - reference);
    if (!std::isfinite(difference)) {
        return {false, NumericalMismatch::NonFiniteDifference, tolerance, difference};
    }
    if (difference > tolerance) {
        return {false, NumericalMismatch::ExceedsTolerance, tolerance, difference};
    }
    return {true, NumericalMismatch::None, tolerance, difference};
}

inline std::string numericalMismatchMessage(const std::size_t index,
                                            const float actual,
                                            const float reference,
                                            const float absoluteTolerance,
                                            const float relativeTolerance,
                                            const NumericalCheck& check) {
    return "Matmul mismatch at index " + std::to_string(index) +
           ": got " + numericalValueText(actual) +
           ", expected " + numericalValueText(reference) +
           ", tolerance " + numericalValueText(check.tolerance) +
           " (abs " + numericalValueText(absoluteTolerance) +
           ", rel " + numericalValueText(relativeTolerance) +
           "), reason: " + numericalMismatchReason(check.reason);
}

} // namespace ace::internal
