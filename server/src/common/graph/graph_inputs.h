// SPDX-License-Identifier: Apache-2.0
//
// Uploads of small runtime graph inputs.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace luce::common {

// Writes pos0, pos0 + 1, ..., pos0 + n - 1 into the first n elements of the
// allocated I32 tensor t with one synchronous ggml_backend_tensor_set. n == 0
// writes nothing. Aborts if t is null, not I32 or holds fewer than n elements.
// t is borrowed: the caller's context and buffer own it and must outlive the call.
inline void upload_positions(ggml_tensor * t, int32_t pos0, int n) {
    GGML_ASSERT(t != nullptr);
    GGML_ASSERT(t->type == GGML_TYPE_I32);
    GGML_ASSERT(n >= 0 && n <= ggml_nelements(t));
    std::vector<int32_t> pos((size_t) n);
    std::iota(pos.begin(), pos.end(), pos0);
    ggml_backend_tensor_set(t, pos.data(), 0, (size_t) n * sizeof(int32_t));
}

} // namespace luce::common
