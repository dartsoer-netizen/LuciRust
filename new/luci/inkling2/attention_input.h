#pragma once

#include <luci/graph/tensor.h>

namespace luci::inkling2 {

// Whether Q, K and V come from one tensor, so that one product can give all.
enum class InputSource { shared, split };

// What Q, K and V are made from, [H, T] each.
class AttentionInput {
public:
    explicit AttentionInput(const Tensor & all)
        : q_(all), k_(all), v_(all), source_(InputSource::shared) {}
    AttentionInput(const Tensor & q, const Tensor & k, const Tensor & v)
        : q_(q), k_(k), v_(v), source_(InputSource::split) {}
    // From the columns of a [H, C, T] or [H, T, C] tensor: column j is the
    // [H, T] view whose rows are `row` bytes apart, at byte j * `column`.
    static AttentionInput columns(const Tensor & all, std::int64_t tokens, std::size_t row,
                                  std::size_t column) {
        const Shape shape(all.shape().sizes()[0], tokens);
        return AttentionInput(all.view(shape, row, 0), all.view(shape, row, column),
                              all.view(shape, row, 2 * column));
    }

    InputSource source() const { return source_; }
    Tensor q() const { return q_; }
    Tensor k() const { return k_; }
    Tensor v() const { return v_; }

private:
    Tensor q_;
    Tensor k_;
    Tensor v_;
    InputSource source_;
};

}  // namespace luci::inkling2
