// SPDX-License-Identifier: Apache-2.0
//
// 2D views into a [rows, tokens] tensor: a band of rows, or a span of tokens.

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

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

} // namespace luce::common
