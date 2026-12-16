// SPDX-License-Identifier: Apache-2.0
//
// Builders for the hub-local Inkling2 fused ops (sub-ops 24-45); see inkling2_ops.h.

#include "inkling2_ops.h"

#include <cstring>
#include <initializer_list>

namespace luce::common::inkling2_ops {
namespace {

void set_op_i32(ggml_tensor * t, int idx, int32_t v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

void set_op_f32(ggml_tensor * t, int idx, float v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

// Makes t a GGML_OP_INKLING2_OP node of the given sub-op (op_params[0]) reading srcs in order.
ggml_tensor * make_op(ggml_tensor * t, ggml_inkling2_subop subop, std::initializer_list<ggml_tensor *> srcs) {
    t->op = GGML_OP_INKLING2_OP;
    set_op_i32(t, 0, subop);
    int i = 0;
    for (ggml_tensor * s : srcs) t->src[i++] = s;
    return t;
}

// F32 [rows, msg->ne[1]] or, for a batched msg, [rows, msg->ne[1], msg->ne[2]].
ggml_tensor * new_per_msg_f32(ggml_context * c, int64_t rows, const ggml_tensor * msg) {
    return (msg->ne[2] > 1)
        ? ggml_new_tensor_3d(c, GGML_TYPE_F32, rows, msg->ne[1], msg->ne[2])
        : ggml_new_tensor_2d(c, GGML_TYPE_F32, rows, msg->ne[1]);
}

} // namespace

ggml_tensor * fused_router_q8_topk(
        ggml_context * c, ggml_tensor * w_q8, ggml_tensor * cur, ggml_tensor * bias, ggml_tensor * flags,
        int top_k, float route_scale, float eps, int target_pct) {
    ggml_tensor * logits = ggml_mul_mat(c, w_q8, cur);
    ggml_tensor * res = make_op(
        ggml_new_tensor_3d(c, GGML_TYPE_I32, top_k, cur->ne[1], target_pct > 0 ? 3 : 2),
        GGML_INKLING2_FUSED_ROUTER_Q8_TOPK, { logits, nullptr, bias, flags });
    set_op_i32(res, 1, top_k);
    set_op_f32(res, 2, route_scale);
    set_op_f32(res, 3, eps);
    set_op_i32(res, 4, target_pct);
    return res;
}

ggml_tensor * fused_loop_ctrl_pre_down(
        ggml_context * c, ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * w_q8, float eps) {
    ggml_tensor * res = make_op(new_per_msg_f32(c, w_q8->ne[1], msg),
                                GGML_INKLING2_FUSED_LOOP_CTRL_PRE_DOWN, { cur, msg, w_q8 });
    set_op_f32(res, 1, eps);
    return res;
}

ggml_tensor * fused_dynamic_split_routes(ggml_context * c, ggml_tensor * sel, int n_expert, int target_pct) {
    ggml_tensor * res = make_op(ggml_new_tensor_3d(c, GGML_TYPE_I32, sel->ne[0], sel->ne[1], 2),
                                GGML_INKLING2_FUSED_DYNAMIC_SPLIT_ROUTES, { sel });
    set_op_i32(res, 1, n_expert);
    set_op_i32(res, 2, target_pct);
    return res;
}

ggml_tensor * fused_sconv_kv_write_kv(
        ggml_context * c,
        ggml_tensor * x_k, ggml_tensor * x_v,
        ggml_tensor * wk_static, ggml_tensor * wv_static,
        ggml_tensor * state_in, ggml_tensor * state_out,
        ggml_tensor * k_cache, ggml_tensor * v_cache,
        ggml_tensor * pos_buf,
        const SconvKvWriteKvParams & p) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), GGML_INKLING2_FUSED_SCONV_KV_WRITE_KV,
        { x_k, x_v, wk_static, wv_static, state_in, state_out, k_cache, v_cache, pos_buf });
    set_op_i32(res, 1, p.head_dim);
    set_op_i32(res, 2, p.n_head_kv);
    set_op_i32(res, 3, p.swa_window);
    set_op_f32(res, 4, p.threshold);
    set_op_f32(res, 5, p.eps);
    set_op_i32(res, 6, p.write_mode);
    return res;
}

ggml_tensor * fused_moe_masked_sum_sconv_add(
        ggml_context * c,
        ggml_tensor * down, ggml_tensor * wsel, ggml_tensor * mask_sel, ggml_tensor * peer_sum,
        ggml_tensor * w_static, ggml_tensor * state_in, ggml_tensor * state_out, ggml_tensor * addend,
        int state_chan_offset, int write_mode) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_2d(c, GGML_TYPE_F32, down->ne[0], down->ne[2]), GGML_INKLING2_FUSED_MOE_MASKED_SUM_SCONV_ADD,
        { down, wsel, mask_sel, peer_sum, w_static, state_in, state_out, addend });
    set_op_i32(res, 1, state_chan_offset);
    set_op_i32(res, 2, write_mode);
    return res;
}

ggml_tensor * fused_dspark_markov_rnn_step(
        ggml_context * c,
        ggml_tensor * prev_tok, ggml_tensor * state,
        ggml_tensor * markov_w1, ggml_tensor * rnn_proj_step, ggml_tensor * rnn_ctx_s) {
    return make_op(ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * state->ne[0], 1),
                   GGML_INKLING2_FUSED_DSPARK_MARKOV_RNN_STEP,
                   { prev_tok, state, markov_w1, rnn_proj_step, rnn_ctx_s });
}

ggml_tensor * dspark_build_masks(ggml_context * c, ggml_tensor * draft_pos, int64_t kv_span, int B, int swa_window) {
    ggml_tensor * res = make_op(ggml_new_tensor_3d(c, GGML_TYPE_F16, kv_span, B, 2),
                                GGML_INKLING2_DSPARK_BUILD_MASKS, { draft_pos });
    set_op_i32(res, 1, swa_window);
    return res;
}

QrRelTable fused_clip_qr_rel_table(
        ggml_context * c,
        ggml_tensor * q_raw, ggml_tensor * q_clip_w,
        ggml_tensor * r_raw, ggml_tensor * r_clip_w,
        ggml_tensor * pos_buf, ggml_tensor * rel_bias, ggml_tensor * sink,
        const ClipQrRelParams & p) {
    const int64_t rel_extent = rel_bias->ne[1];
    const int64_t T = q_raw->ne[1];
    const int64_t q_elems  = (int64_t) p.head_dim * p.n_head * T;
    const int64_t rt_elems = (rel_extent + 1) * p.n_head * T;
    ggml_tensor * buf = make_op(
        ggml_new_tensor_1d(c, GGML_TYPE_F32, q_elems + rt_elems), GGML_INKLING2_FUSED_CLIP_QR_REL_TABLE,
        { q_raw, q_clip_w, r_raw, r_clip_w, pos_buf, rel_bias, sink });
    set_op_i32(buf, 1, p.head_dim);
    set_op_i32(buf, 2, p.d_rel);
    set_op_i32(buf, 3, p.n_head);
    set_op_f32(buf, 4, p.q_thresh);
    set_op_f32(buf, 5, p.r_thresh);
    set_op_f32(buf, 6, p.eps);
    set_op_i32(buf, 7, p.log_floor);
    set_op_f32(buf, 8, p.log_alpha);

    QrRelTable out;
    out.buf = buf;
    out.q = ggml_view_3d(c, buf, p.head_dim, p.n_head, T,
                         (size_t) p.head_dim * sizeof(float),
                         (size_t) p.head_dim * p.n_head * sizeof(float), 0);
    out.rel_table = ggml_view_3d(c, buf, rel_extent + 1, p.n_head, T,
                                 (size_t) (rel_extent + 1) * sizeof(float),
                                 (size_t) (rel_extent + 1) * p.n_head * sizeof(float),
                                 (size_t) q_elems * sizeof(float));
    return out;
}

void exact_gpu_top_cands_into(ggml_tensor * dst, ggml_tensor * logits, float temp) {
    make_op(dst, GGML_INKLING2_EXACT_GPU_TOP_CANDS, { logits });
    set_op_f32(dst, 1, temp);
}

ggml_tensor * fused_loop_ctrl_gf_blend(
        ggml_context * c, ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * w_q8, ggml_tensor * gate) {
    return make_op(new_per_msg_f32(c, cur->ne[0], msg), GGML_INKLING2_FUSED_LOOP_CTRL_GF_BLEND,
                   { cur, msg, w_q8, gate });
}

ggml_tensor * rms_norm_batched(ggml_context * c, ggml_tensor * x, ggml_tensor * nw, float eps) {
    ggml_tensor * res = make_op(ggml_new_tensor_3d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2]),
                                GGML_INKLING2_RMS_NORM_BATCHED, { x, nw });
    set_op_f32(res, 1, eps);
    return res;
}

ggml_tensor * tree_attn_rel(
        ggml_context * c,
        ggml_tensor * q,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        ggml_tensor * rel_table, ggml_tensor * meta, ggml_tensor * prefix_len_buf,
        ggml_tensor * gate, ggml_tensor * dep_kv,
        int swa_window, int rel_extent, int m_stride, int path_w) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_2d(c, GGML_TYPE_F32, q->ne[0] * q->ne[1], q->ne[2]), GGML_INKLING2_TREE_ATTN_REL,
        { q, prefix_k, prefix_v, tree_k, tree_v, rel_table, meta, prefix_len_buf, gate, dep_kv });
    set_op_i32(res, 1, swa_window);
    set_op_i32(res, 2, rel_extent);
    set_op_i32(res, 3, m_stride);
    set_op_i32(res, 4, path_w);
    return res;
}

ggml_tensor * tree_commit(
        ggml_context * c,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * commit_slots, ggml_tensor * commit_meta,
        int swa_window) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), GGML_INKLING2_TREE_COMMIT,
        { prefix_k, prefix_v, tree_k, tree_v, prefix_conv, tree_conv, commit_slots, commit_meta });
    set_op_i32(res, 1, swa_window);
    return res;
}

ggml_tensor * conf_head_2dsd(
        ggml_context * c,
        ggml_tensor * h_spec, ggml_tensor * before_toks,
        ggml_tensor * markov_w1, ggml_tensor * conf_w, ggml_tensor * conf_b) {
    return make_op(ggml_new_tensor_1d(c, GGML_TYPE_F32, h_spec->ne[1]), GGML_INKLING2_2DSD_CONF_HEAD,
                   { h_spec, before_toks, markov_w1, conf_w, conf_b });
}

ggml_tensor * draft_mask_2dsd(ggml_context * c, ggml_tensor * draft_meta, int64_t kv_span, int B, int L_b) {
    ggml_tensor * res = make_op(ggml_new_tensor_2d(c, GGML_TYPE_F16, kv_span, (int64_t) B * L_b),
                                GGML_INKLING2_2DSD_DRAFT_MASK, { draft_meta });
    set_op_i32(res, 1, B);
    return res;
}

ggml_tensor * markov_topk_step_2dsd(
        ggml_context * c,
        ggml_tensor * cand_ids, ggml_tensor * base_logits, ggml_tensor * prev_tok,
        ggml_tensor * markov_w1, ggml_tensor * markov_w2, int n_vocab) {
    ggml_tensor * res = make_op(ggml_new_tensor_1d(c, GGML_TYPE_I32, prev_tok->ne[0]),
                                GGML_INKLING2_2DSD_MARKOV_TOPK_STEP,
                                { cand_ids, base_logits, prev_tok, markov_w1, markov_w2 });
    set_op_i32(res, 1, n_vocab);
    return res;
}

ggml_tensor * tree_sconv_kv_write_kv(
        ggml_context * c,
        ggml_tensor * x_k, ggml_tensor * x_v,
        ggml_tensor * wk_static, ggml_tensor * wv_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta,
        ggml_tensor * tree_k, ggml_tensor * tree_v,
        const TreeSconvKvWriteKvParams & p) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), GGML_INKLING2_TREE_SCONV_KV_WRITE_KV,
        { x_k, x_v, wk_static, wv_static, prefix_conv, tree_conv, meta, tree_k, tree_v });
    set_op_i32(res, 1, p.head_dim);
    set_op_i32(res, 2, p.n_head_kv);
    set_op_i32(res, 3, p.m_stride);
    set_op_f32(res, 4, p.threshold);
    set_op_f32(res, 5, p.eps);
    return res;
}

ggml_tensor * fused_moe_masked_sum_tree_sconv_add(
        ggml_context * c,
        ggml_tensor * down, ggml_tensor * wsel, ggml_tensor * mask_sel, ggml_tensor * peer_sum,
        ggml_tensor * w_static, ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * addend,
        int chan_offset, int m_stride) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_2d(c, GGML_TYPE_F32, down->ne[0], down->ne[2]),
        GGML_INKLING2_FUSED_MOE_MASKED_SUM_TREE_SCONV_ADD,
        { down, wsel, mask_sel, peer_sum, w_static, prefix_conv, tree_conv, meta, addend });
    set_op_i32(res, 1, chan_offset);
    set_op_i32(res, 2, m_stride);
    return res;
}

ggml_tensor * tree_prefill_clone_coda(
        ggml_context * c,
        ggml_tensor * prefix_k, ggml_tensor * prefix_v, ggml_tensor * prefix_conv,
        ggml_tensor * dep, int pos0, int n_tokens, int swa_window) {
    ggml_tensor * res = make_op(ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), GGML_INKLING2_TREE_PREFILL_CLONE_CODA,
                                { prefix_k, prefix_v, prefix_conv, dep });
    set_op_i32(res, 1, pos0);
    set_op_i32(res, 2, n_tokens);
    set_op_i32(res, 3, swa_window);
    return res;
}

ggml_tensor * tree_sconv(
        ggml_context * c,
        ggml_tensor * x, ggml_tensor * w_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * dyn_taps, ggml_tensor * addend,
        int chan_offset, int head_dim_dyn, int m_stride) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_2d(c, GGML_TYPE_F32, x->ne[0], x->ne[1]), GGML_INKLING2_TREE_SCONV,
        { x, w_static, prefix_conv, tree_conv, meta, dyn_taps, addend });
    set_op_i32(res, 1, chan_offset);
    set_op_i32(res, 2, head_dim_dyn);
    set_op_i32(res, 3, m_stride);
    return res;
}

ggml_tensor * tree_sconv_kv_write(
        ggml_context * c,
        ggml_tensor * x, ggml_tensor * w_static,
        ggml_tensor * prefix_conv, ggml_tensor * tree_conv,
        ggml_tensor * meta, ggml_tensor * dyn_taps,
        ggml_tensor * tree_kv, ggml_tensor * prev_dep,
        const TreeSconvKvWriteParams & p) {
    ggml_tensor * res = make_op(
        ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), GGML_INKLING2_TREE_SCONV_KV_WRITE,
        { x, w_static, prefix_conv, tree_conv, meta, dyn_taps, tree_kv, prev_dep });
    set_op_i32(res, 1, p.chan_offset);
    set_op_i32(res, 2, p.head_dim);
    set_op_i32(res, 3, p.n_head_kv);
    set_op_i32(res, 4, p.is_v);
    set_op_i32(res, 5, p.m_stride);
    set_op_f32(res, 6, p.threshold);
    set_op_f32(res, 7, p.eps);
    return res;
}

} // namespace luce::common::inkling2_ops
