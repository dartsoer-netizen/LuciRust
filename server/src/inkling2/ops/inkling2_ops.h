// SPDX-License-Identifier: Apache-2.0
//
// Builders for the hub-local Inkling2 fused ops, sub-ops 24-45 of the Inkling2 ggml op
// (enum ggml_inkling2_subop in ggml.h; kernels in ggml-cuda/inkling2-ops.cu). Sub-ops
// 0-23 have their builders in ggml.c (ggml_inkling2_*).
//
// Each builder creates one tensor, sets its sources and its op_params, and holds no state.
// A source passed as nullptr stays unset. Sub-op 37 (2DSD_MARKOV_STEP) has no builder:
// nothing builds it.

#pragma once

#include "ggml.h"

#include <cstdint>

namespace luce::common::inkling2_ops {

// 31: Q-clip + R-clip + relative-position table.
struct ClipQrRelParams {
    int   head_dim, d_rel, n_head;
    float q_thresh, r_thresh, eps;
    int   log_floor;
    float log_alpha;
};

// The packed output of sub-op 31 and its two views.
struct QrRelTable {
    ggml_tensor * q;         // [head_dim, n_head, T]
    ggml_tensor * rel_table; // [rel_extent + 1, n_head, T]
    ggml_tensor * buf;       // the op node both views read
};

// 27: K and V short conv + K-clip / V-RMSNorm + KV cache write (SWA layers).
struct SconvKvWriteKvParams {
    int   head_dim, n_head_kv, swa_window;
    float threshold, eps;
    int   write_mode;
};

// 41: the tree variant of 27.
struct TreeSconvKvWriteKvParams {
    int   head_dim, n_head_kv, m_stride;
    float threshold, eps;
};

// 45: tree short conv + clip / norm + tree KV write for K (is_v = 0) or V (is_v = 1).
struct TreeSconvKvWriteParams {
    int   chan_offset, head_dim, n_head_kv, is_v, m_stride;
    float threshold, eps;
};

// 24: Q8_0 router GEMM + sigmoid top-k. Returns I32 [top_k, T, 2] (ids, weight bits), or
// [top_k, T, 3] (hot, cold, weight bits) when target_pct > 0.
ggml_tensor * fused_router_q8_topk(
        ggml_context * c, ggml_tensor * w_q8, ggml_tensor * cur, ggml_tensor * bias, ggml_tensor * flags,
        int top_k, float route_scale, float eps, int target_pct);

// 25: loop controller pre-norm + Q8_0 down-projection.
ggml_tensor * fused_loop_ctrl_pre_down(
        ggml_context * c, ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * w_q8, float eps);

// 26: dual-GPU split of routed experts. Returns I32 [top_k, T, 2] (hot, cold).
ggml_tensor * fused_dynamic_split_routes(ggml_context * c, ggml_tensor * sel, int n_expert, int target_pct);

ggml_tensor * fused_sconv_kv_write_kv(
        ggml_context * c,
        ggml_tensor * x_k, ggml_tensor * x_v,
        ggml_tensor * wk_static, ggml_tensor * wv_static,
        ggml_tensor * state_in, ggml_tensor * state_out,
        ggml_tensor * k_cache, ggml_tensor * v_cache,
        ggml_tensor * pos_buf,
        const SconvKvWriteKvParams & p);

// 28: MoE masked sum (+ peer sum) + FFN post-conv + residual add.
ggml_tensor * fused_moe_masked_sum_sconv_add(
        ggml_context * c,
        ggml_tensor * down, ggml_tensor * wsel, ggml_tensor * mask_sel, ggml_tensor * peer_sum,
        ggml_tensor * w_static, ggml_tensor * state_in, ggml_tensor * state_out, ggml_tensor * addend,
        int state_chan_offset, int write_mode);

// 29: DSpark Markov RNN step.
ggml_tensor * fused_dspark_markov_rnn_step(
        ggml_context * c,
        ggml_tensor * prev_tok, ggml_tensor * state,
        ggml_tensor * markov_w1, ggml_tensor * rnn_proj_step, ggml_tensor * rnn_ctx_s);

// 30: DSpark global + local SWA masks, F16 [kv_span, B, 2].
ggml_tensor * dspark_build_masks(ggml_context * c, ggml_tensor * draft_pos, int64_t kv_span, int B, int swa_window);

QrRelTable fused_clip_qr_rel_table(
        ggml_context * c,
        ggml_tensor * q_raw, ggml_tensor * q_clip_w,
        ggml_tensor * r_raw, ggml_tensor * r_clip_w,
        ggml_tensor * pos_buf, ggml_tensor * rel_bias, ggml_tensor * sink,
        const ClipQrRelParams & p);

// 32: exact top-candidate extraction for sampling. Turns dst, an existing I32 tensor, into
// the op over logits; called again on a cached node to change its temperature.
void exact_gpu_top_cands_into(ggml_tensor * dst, ggml_tensor * logits, float temp);

// 33: loop controller gate + blend.
ggml_tensor * fused_loop_ctrl_gf_blend(
        ggml_context * c, ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * w_q8, ggml_tensor * gate);

// 34: RMS norm over a 3-D batch with a per-batch or shared weight.
ggml_tensor * rms_norm_batched(ggml_context * c, ggml_tensor * x, ggml_tensor * nw, float eps);

// 35: tree attention with relative positions over prefix + tree KV.
ggml_tensor * tree_attn_rel(
        ggml_context * c,
        ggml_tensor * q,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        ggml_tensor * rel_table, ggml_tensor * meta, ggml_tensor * prefix_len_buf,
        ggml_tensor * gate, ggml_tensor * dep_kv,
        int swa_window, int rel_extent, int m_stride, int path_w);

// 36: commit accepted tree slots to the prefix KV and conv state.
ggml_tensor * tree_commit(
        ggml_context * c,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * commit_slots, ggml_tensor * commit_meta,
        int swa_window);

// 38: 2DSD confidence head over M slots.
ggml_tensor * conf_head_2dsd(
        ggml_context * c,
        ggml_tensor * h_spec, ggml_tensor * before_toks,
        ggml_tensor * markov_w1, ggml_tensor * conf_w, ggml_tensor * conf_b);

// 39: 2DSD multi-leaf draft mask, F16 [kv_span, B * L_b].
ggml_tensor * draft_mask_2dsd(ggml_context * c, ggml_tensor * draft_meta, int64_t kv_span, int B, int L_b);

// 40: 2DSD batched top-1024 candidate Markov argmax.
ggml_tensor * markov_topk_step_2dsd(
        ggml_context * c,
        ggml_tensor * cand_ids, ggml_tensor * base_logits, ggml_tensor * prev_tok,
        ggml_tensor * markov_w1, ggml_tensor * markov_w2, int n_vocab);

ggml_tensor * tree_sconv_kv_write_kv(
        ggml_context * c,
        ggml_tensor * x_k, ggml_tensor * x_v,
        ggml_tensor * wk_static, ggml_tensor * wv_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        const TreeSconvKvWriteKvParams & p);

// 42: MoE masked sum (+ peer sum) + tree FFN post-conv + residual add.
ggml_tensor * fused_moe_masked_sum_tree_sconv_add(
        ggml_context * c,
        ggml_tensor * down, ggml_tensor * wsel, ggml_tensor * mask_sel, ggml_tensor * peer_sum,
        ggml_tensor * w_static, ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * addend,
        int chan_offset, int m_stride);

// 43: clone the last prefill plane's KV and conv state into the other planes.
ggml_tensor * tree_prefill_clone_coda(
        ggml_context * c,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v, ggml_tensor * prefix_conv,
        ggml_tensor * dep, int pos0, int n_tokens, int swa_window);

// 44: tree short conv (+ dynamic taps, + addend).
ggml_tensor * tree_sconv(
        ggml_context * c,
        ggml_tensor * x, ggml_tensor * w_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * dyn_taps, ggml_tensor * addend,
        int chan_offset, int head_dim_dyn, int m_stride);

ggml_tensor * tree_sconv_kv_write(
        ggml_context * c,
        ggml_tensor * x, ggml_tensor * w_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * dyn_taps,
        ggml_tensor * tree_kv, ggml_tensor * prev_dep,
        const TreeSconvKvWriteParams & p);

} // namespace luce::common::inkling2_ops
