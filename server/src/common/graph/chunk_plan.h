// SPDX-License-Identifier: Apache-2.0
//
// ChunkPlan: splits the tokens [0, n_tokens) of a step at position pos0 into
// consecutive chunks of chunk_size tokens; the last chunk may be shorter.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <ranges>

namespace luce::common {

// One chunk: tokens [off, off + len) of the step, at positions [pos, pos + len).
struct TokenChunk {
    int off;
    int len;
    int pos;
};

// Chunk i has off = i * chunk_size, len = min(chunk_size, n_tokens - off) and
// pos = pos0 + off. n_tokens == 0 gives no chunks. The plan is computed on
// access; it holds only its three parameters.
class ChunkPlan {
public:
    // Aborts unless chunk_size > 0 and n_tokens >= 0.
    ChunkPlan(int n_tokens, int chunk_size, int pos0)
        : n_tokens_(n_tokens), chunk_size_(chunk_size), pos0_(pos0) {
        GGML_ASSERT(chunk_size > 0);
        GGML_ASSERT(n_tokens >= 0);
    }

    int size() const { return (n_tokens_ + chunk_size_ - 1) / chunk_size_; }

    // Chunk i, 0 <= i < size().
    TokenChunk operator[](int i) const {
        const int off = i * chunk_size_;
        return { off, std::min(chunk_size_, n_tokens_ - off), pos0_ + off };
    }

    // True when chunk i has chunk_size tokens.
    bool is_full(int i) const { return (*this)[i].len == chunk_size_; }

    // Every chunk in order, as a view of TokenChunk values:
    //   for (const TokenChunk ch : plan.chunks()) { ... }
    // The view is self-contained: iota holds ints and the transform holds a
    // copy of the plan, so the view may outlive the plan it came from. Its
    // iterators refer to the view and must not outlive it.
    auto chunks() const {
        return std::views::iota(0, size()) |
               std::views::transform([plan = *this](int i) { return plan[i]; });
    }

private:
    int n_tokens_;
    int chunk_size_;
    int pos0_;
};

} // namespace luce::common
