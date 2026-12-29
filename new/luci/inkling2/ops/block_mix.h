#pragma once

#include <luci/graph/tensor.h>

#include <cstdint>
#include <span>

namespace luci::inkling2::ops {

// The AttnRes mix of the stored blocks and the current stream [H, T]. `query` is
// [H, Q], `norm` its weight or NoSource for a mix without a final RMS norm. The
// result is [H, T] for one query, else [H, Q, T].
class BlockMix {
public:
    explicit BlockMix(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & stream, const Tensor & query, const NodeSource & norm,
                std::span<const Tensor> blocks) const;

private:
    enum class Parameter : std::uint8_t { blocks = 1, queries = 2, epsilon = 3 };

    float epsilon_;
};

// Each row divided by its root mean square, times a weight [H] or [H, N]. The
// rows are [H, T] or [H, T, N]. The result is three dimensional.
class RmsNorm {
public:
    explicit RmsNorm(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & rows, const Tensor & weight) const;

private:
    enum class Parameter : std::uint8_t { epsilon = 1 };

    float epsilon_;
};

}  // namespace luci::inkling2::ops
