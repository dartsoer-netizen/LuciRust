// SPDX-License-Identifier: Apache-2.0
//
// Inkling 2 attention input projections shared by the chunked, wavefront and 2DSD graph builders.

#include "inkling2_attn_proj.h"

namespace luce::common {
namespace {

ggml_tensor * token_view(ggml_context * c, ggml_tensor * t, int tok_off, int len) {
    if (!t) return nullptr;
    return ggml_view_2d(c, t, t->ne[0], len, t->nb[1], (size_t) tok_off * t->nb[1]);
}

} // namespace

Inkling2AttnProj::Rows::Rows(const Inkling2Weights & w)
    : n_head(w.n_head),
      q(w.n_head * w.head_dim),
      kv(w.n_head_kv * w.head_dim),
      r(w.d_rel * w.n_head),
      dyn((int64_t) w.sconv_kernel * w.n_head_kv) {}

Inkling2AttnProj::Inkling2AttnProj(
        ggml_context * c,
        const Inkling2Weights & w,
        const Inkling2Layer & L,
        ggml_tensor * const inputs[3],
        bool same_qkv) {
    const Rows rows(w);
    if (same_qkv && L.wqkvgrs) {
        project_qkvgrs_fused(c, rows, L, inputs[0]);
        return;
    }
    project_qgrs(c, rows, L, inputs[0]);
    project_kv(c, rows, L, inputs[1], inputs[2]);
}

Inkling2AttnProj Inkling2AttnProj::tokens(ggml_context * c, int tok_off, int len) const {
    Inkling2AttnProj out;
    out.Q     = token_view(c, Q,     tok_off, len);
    out.K     = token_view(c, K,     tok_off, len);
    out.V     = token_view(c, V,     tok_off, len);
    out.Gate  = token_view(c, Gate,  tok_off, len);
    out.R     = token_view(c, R,     tok_off, len);
    out.Sink  = token_view(c, Sink,  tok_off, len);
    out.k_dyn = token_view(c, k_dyn, tok_off, len);
    out.v_dyn = token_view(c, v_dyn, tok_off, len);
    return out;
}

// SWA layer with a single shared input: one GEMM over wqkvgrs.
void Inkling2AttnProj::project_qkvgrs_fused(ggml_context * c, const Rows & rows, const Inkling2Layer & L,
                                            ggml_tensor * x) {
    const int k_off = 2 * rows.q + rows.r + rows.n_head;
    ggml_tensor * proj = ggml_mul_mat(c, L.wqkvgrs, x); // [q|gate|r|sink|k|v, T]
    split_qgrs(c, rows, proj);
    K = row_view_2d(c, proj, k_off, rows.kv);
    V = row_view_2d(c, proj, k_off + rows.kv, rows.kv);
}

// wqgrs exists only when Q/Gate/R/Sink share one type (loader); otherwise use the parts.
void Inkling2AttnProj::project_qgrs(ggml_context * c, const Rows & rows, const Inkling2Layer & L,
                                    ggml_tensor * x) {
    if (L.wqgrs) {
        split_qgrs(c, rows, ggml_mul_mat(c, L.wqgrs, x));
        return;
    }
    Q    = ggml_mul_mat(c, L.wq,             x);
    Gate = ggml_mul_mat(c, L.wqkv_gate,      x);
    R    = ggml_mul_mat(c, L.attn_rel,       x);
    Sink = ggml_mul_mat(c, L.attn_sink_proj, x);
}

// Global layers also produce dynamic conv taps; SWA layers leave k_dyn / v_dyn null.
void Inkling2AttnProj::project_kv(ggml_context * c, const Rows & rows, const Inkling2Layer & L,
                                  ggml_tensor * xk, ggml_tensor * xv) {
    if (!L.is_swa && L.wk_dyn && L.wv_dyn) {
        split_kv_dyn(c, rows, ggml_mul_mat(c, L.wk_dyn, xk), &K, &k_dyn);
        split_kv_dyn(c, rows, ggml_mul_mat(c, L.wv_dyn, xv), &V, &v_dyn);
        return;
    }
    K = ggml_mul_mat(c, L.wk, xk);
    V = ggml_mul_mat(c, L.wv, xv);
    if (L.is_swa) return;
    k_dyn = ggml_mul_mat(c, L.attn_k_conv_proj, xk);
    v_dyn = ggml_mul_mat(c, L.attn_v_conv_proj, xv);
}

// Q | Gate | R | Sink rows of a fused projection (wqgrs, or the head of wqkvgrs).
void Inkling2AttnProj::split_qgrs(ggml_context * c, const Rows & rows, ggml_tensor * proj) {
    Q    = row_view_2d(c, proj, 0, rows.q);
    Gate = row_view_2d(c, proj, rows.q, rows.q);
    R    = row_view_2d(c, proj, 2 * rows.q, rows.r);
    Sink = row_view_2d(c, proj, 2 * rows.q + rows.r, rows.n_head);
}

// K | k_conv_proj (or V | v_conv_proj) rows of wk_dyn / wv_dyn.
void Inkling2AttnProj::split_kv_dyn(ggml_context * c, const Rows & rows, ggml_tensor * proj,
                                    ggml_tensor ** kv, ggml_tensor ** dyn) {
    *kv  = row_view_2d(c, proj, 0, rows.kv);
    *dyn = row_view_2d(c, proj, rows.kv, rows.dyn);
}

} // namespace luce::common
