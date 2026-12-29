#pragma once

#include <luci/graph/result.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace luci::ggml {

// Wraps ggml's quantization.
class Quantizer {
public:
    // `rows` holds whole rows of `row_length` values, which fill whole blocks.
    static Result<std::vector<std::byte>> q8_0(std::span<const float> rows,
                                               std::int64_t row_length);
};

}  // namespace luci::ggml
