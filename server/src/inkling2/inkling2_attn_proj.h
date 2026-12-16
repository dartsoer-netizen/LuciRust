// SPDX-License-Identifier: Apache-2.0
//
// Inkling 2 attention input projections (Q | Gate | R | Sink, K, V, dynamic conv taps).
// Fused weights (wqkvgrs, wqgrs, wk_dyn / wv_dyn) are a loader optimization built only when the
// parts share one ggml type; every graph builder projects through here so mixed-type GGUFs take
// the same path everywhere, just without the fused GEMMs.

#pragma once

#include "inkling2_internal.h"

namespace luce::common {

struct Inkling2AttnProj {
    ggml_tensor * Q     = nullptr;
    ggml_tensor * K     = nullptr;
    ggml_tensor * V     = nullptr;
    ggml_tensor * Gate  = nullptr;
    ggml_tensor * R     = nullptr;
    ggml_tensor * Sink  = nullptr;
    ggml_tensor * k_dyn = nullptr; // null on SWA layers
    ggml_tensor * v_dyn = nullptr; // null on SWA layers

    Inkling2AttnProj() = default;

    // inputs: Q / K / V inputs [n_embd, T]; same_qkv: all three are one tensor (enables wqkvgrs).
    Inkling2AttnProj(
            ggml_context * c,
            const Inkling2Weights & w,
            const Inkling2Layer & L,
            ggml_tensor * const inputs[3],
            bool same_qkv);

    // Tokens [tok_off, tok_off + len) of every projection (wavefront streams); null stays null.
    Inkling2AttnProj tokens(ggml_context * c, int tok_off, int len) const;

private:
    struct Rows {
        int     n_head;
        int     q, kv, r;
        int64_t dyn;
        explicit Rows(const Inkling2Weights & w);
    };

    void project_qkvgrs_fused(ggml_context * c, const Rows & rows, const Inkling2Layer & L, ggml_tensor * x);
    void project_qgrs(ggml_context * c, const Rows & rows, const Inkling2Layer & L, ggml_tensor * x);
    void project_kv(ggml_context * c, const Rows & rows, const Inkling2Layer & L, ggml_tensor * xk, ggml_tensor * xv);
    void split_qgrs(ggml_context * c, const Rows & rows, ggml_tensor * proj);
    static void split_kv_dyn(ggml_context * c, const Rows & rows, ggml_tensor * proj,
                             ggml_tensor ** kv, ggml_tensor ** dyn);
};

} // namespace luce::common
