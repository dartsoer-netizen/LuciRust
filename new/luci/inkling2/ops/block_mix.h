#pragma once

#include <luci/graph/operation.h>

namespace luci::inkling2::ops {

// Whether a mix ends with an RMS norm.
enum class MixNorm { given, none };

// The AttnRes mix of the stored blocks and the current stream. Sources: the
// stream [H, T], the query [H, Q], with a given norm its weight, then the
// blocks. The result is [H, T] for one query, else [H, Q, T].
class BlockMix : public Operation {
public:
    BlockMix(MixNorm norm, float epsilon) : norm_(norm), epsilon_(epsilon) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    MixNorm norm_;
    float epsilon_;
};

// Each row divided by its root mean square, times a weight. Sources: the rows
// [H, T] or [H, T, N], the weight [H] or [H, N]. The result is three dimensional.
class RmsNorm : public Operation {
public:
    explicit RmsNorm(float epsilon) : epsilon_(epsilon) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    float epsilon_;
};

}  // namespace luci::inkling2::ops
