#pragma once

#include <luci/graph/tensor.h>

#include <span>

namespace luci::inkling2::ops {

// Whether a mix ends with an RMS norm.
enum class MixNorm { given, none };

// The AttnRes mix of the stored blocks and the current stream. Sources: the
// stream [H, T], the query [H, Q], with a given norm its weight, then the
// blocks. The result is [H, T] for one query, else [H, Q, T].
class BlockMix {
public:
    BlockMix(MixNorm norm, float epsilon) : norm_(norm), epsilon_(epsilon) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    MixNorm norm_;
    float epsilon_;
};

// Each row divided by its root mean square, times a weight. Sources: the rows
// [H, T] or [H, T, N], the weight [H] or [H, N]. The result is three dimensional.
class RmsNorm {
public:
    explicit RmsNorm(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float epsilon_;
};

}  // namespace luci::inkling2::ops
