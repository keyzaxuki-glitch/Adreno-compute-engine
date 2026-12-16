#pragma once

#include <string_view>

#define ACE_VERSION_MAJOR 0
#define ACE_VERSION_MINOR 1
#define ACE_VERSION_PATCH 0

#define ACE_VERSION_STRING "0.1.0"

#ifndef ACE_DEVELOPMENT_MODE
#define ACE_DEVELOPMENT_MODE 0
#endif

#ifndef ACE_BUILD_TYPE
#ifdef NDEBUG
#define ACE_BUILD_TYPE "Release"
#else
#define ACE_BUILD_TYPE "Debug"
#endif
#endif

namespace ace {
inline constexpr bool developmentMode = ACE_DEVELOPMENT_MODE != 0;

// A benchmark campaign is only meaningful from an optimized Release build with
// every development diagnostic disabled.
inline constexpr bool isBenchmarkReleaseBuild() noexcept {
    return !developmentMode &&
           std::string_view(ACE_BUILD_TYPE) == std::string_view("Release");
}

inline constexpr const char* buildTypeName() noexcept {
    return ACE_BUILD_TYPE;
}

inline constexpr const char* buildModeName() noexcept {
    if (developmentMode) return "Development";
    return isBenchmarkReleaseBuild() ? "Production" : "Debug";
}
} // namespace ace
