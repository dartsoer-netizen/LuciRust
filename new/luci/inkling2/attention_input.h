#pragma once

#include <luci/graph/tensor.h>

#include <cstdint>

namespace luci::inkling2 {

// Whether Q, K and V come from one tensor, so that one product can give all.
enum class InputSource { shared, split };

// The order of Q, K and V where one tensor holds all three side by side: the
// loop messages and the joined rows of a mix.
enum class QkvColumn : std::uint8_t { q, k, v, count };

// What Q, K and V are made from, [H, T] each.
class AttentionInput {
public:
    explicit AttentionInput(const Tensor & all)
        : q_(all), k_(all), v_(all), source_(InputSource::shared) {}
    AttentionInput(const Tensor & q, const Tensor & k, const Tensor & v)
        : q_(q), k_(k), v_(v), source_(InputSource::split) {}
    // From the columns of a [H, C, T] or [H, T, C] tensor, see QkvColumn: column
    // j is the [H, T] view whose rows are `row` bytes apart, at byte j * `column`.
    static AttentionInput columns(const Tensor & all, std::int64_t tokens, std::size_t row,
                                  std::size_t column) {
        const Shape shape(all.shape().size(Axis::x), tokens);
        const auto at = [&](QkvColumn which) {
            return all.view(shape, row, static_cast<std::size_t>(which) * column);
        };
        const Tensor q = at(QkvColumn::q);
        const Tensor k = at(QkvColumn::k);
        const Tensor v = at(QkvColumn::v);
        return AttentionInput(q, k, v);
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
