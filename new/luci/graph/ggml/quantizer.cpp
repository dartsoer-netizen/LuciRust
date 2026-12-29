#include <luci/graph/ggml/quantizer.h>

#include <ggml.h>

#include <string>

namespace luci::ggml {

Result<std::vector<std::byte>> Quantizer::q8_0(std::span<const float> rows,
                                               std::int64_t row_length) {
    if (row_length <= 0 || row_length % ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
        return Error("the row length of q8_0 is not a multiple of " +
                     std::to_string(ggml_blck_size(GGML_TYPE_Q8_0)));
    }
    const auto size = static_cast<std::int64_t>(rows.size());
    if (size % row_length != 0) {
        return Error("the values of q8_0 are not whole rows");
    }
    const std::int64_t count = size / row_length;
    std::vector<std::byte> blocks(static_cast<std::size_t>(count) *
                                  ggml_row_size(GGML_TYPE_Q8_0, row_length));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, rows.data(), blocks.data(), 0, count, row_length, nullptr);
    return blocks;
}

}  // namespace luci::ggml
