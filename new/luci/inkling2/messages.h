#pragma once

#include <luci/graph/tensor.h>
#include <luci/inkling2/attention_input.h>

namespace luci::inkling2 {

// The loop messages of one visit, [H, 4, T]: for Q, K and V in the order of
// QkvColumn, then for the FFN.
class Messages {
public:
    explicit Messages(const Tensor & all) : all_(all) {}

    // [H, T, 3]
    Tensor qkv() const {
        const std::int64_t width = all_.shape().size(Axis::x);
        const std::int64_t tokens = all_.shape().size(Axis::z);
        return all_
            .view(Shape(width, qkv_columns, tokens), all_.stride(Axis::y), all_.stride(Axis::z),
                  0)
            .permute(Axis::x, Axis::z, Axis::y, Axis::w);
    }
    // [H, T]
    Tensor ffn() const {
        const std::int64_t width = all_.shape().size(Axis::x);
        const std::int64_t tokens = all_.shape().size(Axis::z);
        return all_.view(Shape(width, tokens), all_.stride(Axis::z),
                         static_cast<std::size_t>(qkv_columns) * all_.stride(Axis::y));
    }

private:
    static constexpr auto qkv_columns = static_cast<std::int64_t>(QkvColumn::count);

    Tensor all_;
};

}  // namespace luci::inkling2
