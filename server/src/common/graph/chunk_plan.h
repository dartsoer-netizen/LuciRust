// SPDX-License-Identifier: Apache-2.0
//
// ChunkPlan: splits the tokens [0, n_tokens) of a step at position pos0 into
// consecutive chunks of chunk_size tokens; the last chunk may be shorter.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <iterator>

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
    class Iterator;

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

    Iterator begin() const;
    Iterator end() const;

private:
    int n_tokens_;
    int chunk_size_;
    int pos0_;
};

// Walks the chunks in order; dereferencing yields a TokenChunk by value. It
// holds a copy of the plan (three ints). Equality compares only the index:
// comparing iterators of different plans is not supported.
class ChunkPlan::Iterator {
public:
    using iterator_category = std::input_iterator_tag;
    using value_type        = TokenChunk;
    using difference_type   = int;
    using pointer           = void;  // chunks are values; there is no operator->
    using reference         = TokenChunk;

    Iterator(const ChunkPlan & plan, int i) : plan_(plan), i_(i) {}

    TokenChunk operator*() const { return plan_[i_]; }
    Iterator & operator++() { ++i_; return *this; }
    Iterator operator++(int) { Iterator prev = *this; ++i_; return prev; }
    bool operator==(const Iterator & o) const { return i_ == o.i_; }
    bool operator!=(const Iterator & o) const { return !(*this == o); }

private:
    ChunkPlan plan_;
    int i_;
};

inline ChunkPlan::Iterator ChunkPlan::begin() const { return Iterator(*this, 0); }
inline ChunkPlan::Iterator ChunkPlan::end() const { return Iterator(*this, size()); }

} // namespace luce::common
