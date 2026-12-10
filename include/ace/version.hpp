#pragma once

#define ACE_VERSION_MAJOR 0
#define ACE_VERSION_MINOR 1
#define ACE_VERSION_PATCH 0

#define ACE_VERSION_STRING "0.1.0"

#ifndef ACE_DEVELOPMENT_MODE
#define ACE_DEVELOPMENT_MODE 0
#endif

namespace ace {
inline constexpr bool developmentMode = ACE_DEVELOPMENT_MODE != 0;
inline constexpr const char* buildModeName() noexcept {
    return developmentMode ? "Development" : "Production";
}
} // namespace ace
