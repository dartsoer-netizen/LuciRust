#pragma once

#include <luci/graph/tensor.h>

#include <cstdint>
#include <span>

namespace luci::inkling2::ops {

// The most (logit, token) pairs that the kernel keeps of a row.
inline constexpr std::int64_t most_candidates = 256;
// The i32 words of a row: count, max, the softmax denominator, one unused, then
// the pairs.
inline constexpr std::int64_t candidate_words = 4 + 2 * most_candidates;

// The tokens a sampler can pick from each row of the logits [vocabulary, n],
// i32 [candidate_words, n]. Source: none but the logits.
class TopCandidates {
public:
    explicit TopCandidates(float temperature) : temperature_(temperature) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float temperature_;
};

}  // namespace luci::inkling2::ops
