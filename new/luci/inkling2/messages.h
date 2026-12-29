#pragma once

#include <luci/graph/tensor.h>

namespace luci::inkling2 {

// The loop messages of one visit, [H, 4, T]: for Q, K, V and the FFN.
class Messages {
public:
    explicit Messages(const Tensor & all) : all_(all) {}

    // [H, T, 3]
    Tensor qkv() const {
        const auto sizes = all_.shape().sizes();
        const auto strides = all_.strides();
        return all_.view(Shape(sizes[0], 3, sizes[2]), strides[1], strides[2], 0)
            .permute(Axis::x, Axis::z, Axis::y, Axis::w);
    }
    // [H, T]
    Tensor ffn() const {
        const auto sizes = all_.shape().sizes();
        const auto strides = all_.strides();
        return all_.view(Shape(sizes[0], sizes[2]), strides[2], 3 * strides[1]);
    }

private:
    Tensor all_;
};

}  // namespace luci::inkling2
