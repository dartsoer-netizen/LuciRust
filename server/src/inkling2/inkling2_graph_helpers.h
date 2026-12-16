// SPDX-License-Identifier: Apache-2.0
//
// Graph-building helpers shared by the Inkling2 graph builders that pick
// between an Inkling2 fused op and plain ggml ops.

#pragma once

#include "ops/inkling2_ops.h"

#include "ggml.h"

namespace luce::common {

// RMSNorm of x scaled by w: the fused batched op when the shapes allow it,
// otherwise ggml_rms_norm then ggml_mul.
inline ggml_tensor * rms_norm_w(ggml_context * c, ggml_tensor * x, ggml_tensor * w, float eps) {
    if (x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
        x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) &&
        x->ne[0] == w->ne[0] && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
        (w->ne[1] == 1 || w->ne[1] == x->ne[2])) {
        ggml_tensor * out = inkling2_ops::rms_norm_batched(c, x, w, eps);
        return (x->ne[2] == 1) ? ggml_reshape_2d(c, out, x->ne[0], x->ne[1]) : out;
    }
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

} // namespace luce::common
