// SPDX-License-Identifier: Apache-2.0
//
// 2D views into a [rows, tokens] tensor: a band of rows, or a span of tokens;
// and the join of several such tensors along the token dimension.

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::common {

// Rows [row_off, row_off + n_rows) of every column of src: [n_rows, src->ne[1]].
inline ggml_tensor * row_view_2d(ggml_context * c, ggml_tensor * src, int64_t row_off, int64_t n_rows) {
    return ggml_view_2d(c, src, n_rows, src->ne[1], src->nb[1], (size_t) row_off * src->nb[0]);
}

// Columns (tokens) [tok_off, tok_off + len) of t: [t->ne[0], len]. A null t gives null.
inline ggml_tensor * token_view(ggml_context * c, ggml_tensor * t, int tok_off, int len) {
    if (!t) return nullptr;
    return ggml_view_2d(c, t, t->ne[0], len, t->nb[1], (size_t) tok_off * t->nb[1]);
}

// parts joined along the token dimension (dim 1); parts is not empty and holds
// no null. One part returns parts[0] itself and adds no node; otherwise a left
// fold concat(concat(parts[0], parts[1]), parts[2]) ... adds size() - 1 nodes
// in order. The parts and the result are borrowed: c owns the nodes it builds,
// the caller owns c and the parts.
inline ggml_tensor * concat_tokens(ggml_context * c, const std::vector<ggml_tensor *> & parts) {
    GGML_ASSERT(!parts.empty());
    for (ggml_tensor * p : parts) GGML_ASSERT(p != nullptr);
    ggml_tensor * acc = parts[0];
    for (size_t i = 1; i < parts.size(); ++i) acc = ggml_concat(c, acc, parts[i], 1);
    return acc;
}

} // namespace luce::common
