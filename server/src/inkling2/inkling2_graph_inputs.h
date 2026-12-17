// SPDX-License-Identifier: Apache-2.0
//
// Uploads of Inkling2-specific runtime graph inputs: the attention meta that
// ggml_inkling2_attn_rel reads.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstdint>

namespace luce::common {

// Writes the attention meta {pos0, kv_len, 0, kv_len} into the allocated
// 4-element I32 tensor meta: the step starts at pos0 and attends to the KV
// range [0, kv_len). Aborts if meta is null, not I32 or not 4 elements.
// meta is borrowed: the caller's context and buffer own it.
inline void upload_kv_meta(ggml_tensor * meta, int32_t pos0, int32_t kv_len) {
    GGML_ASSERT(meta != nullptr);
    GGML_ASSERT(meta->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_nelements(meta) == 4);
    const std::array<int32_t, 4> values = { pos0, kv_len, 0, kv_len };
    ggml_backend_tensor_set(meta, values.data(), 0, sizeof(values));
}

} // namespace luce::common
