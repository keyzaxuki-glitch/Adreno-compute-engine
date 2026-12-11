#pragma once

#include <cstdint>

namespace ace {

struct DispatchSize {
    std::uint32_t x = 1;
    std::uint32_t y = 1;
    std::uint32_t z = 1;
};

// Push-constant data is copied into the command buffer during batch recording.
// The pointer only needs to remain valid for the duration of dispatchBatch().
struct DispatchCommand {
    DispatchSize groups{};
    const void* pushConstants = nullptr;
    std::uint32_t pushConstantBytes = 0;
};

} // namespace ace
