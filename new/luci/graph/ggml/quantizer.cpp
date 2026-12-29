#include <luci/graph/ggml/quantizer.h>

#include <ggml.h>

namespace luci::ggml {

std::vector<std::byte> Quantizer::q8_0(std::span<const float> rows, std::int64_t row_length) {
    const auto count = static_cast<std::int64_t>(rows.size()) / row_length;
    std::vector<std::byte> blocks(static_cast<std::size_t>(count) *
                                  ggml_row_size(GGML_TYPE_Q8_0, row_length));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, rows.data(), blocks.data(), 0, count, row_length, nullptr);
    return blocks;
}

}  // namespace luci::ggml
