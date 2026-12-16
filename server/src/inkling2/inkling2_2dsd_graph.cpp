// Mixed-depth static-bucketed 2DSD target runner (Prelude / Fused Multi-Pass Core /
// Fused Multi-Depth Coda / Commit) and 60-plane multi-depth Prefill for Inkling 2 Mini.

#include "inkling2_2dsd_graph.h"
#include "inkling2_attn_proj.h"
#include "inkling2_2dsd_draft.h"
#include "inkling2_graph_helpers.h"
#include "inkling2_step_ctx.h"
#include "ops/inkling2_ops.h"

#include "common/step_graph.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace luce::common {
namespace {

static constexpr int kDual2DSDMinRows = 6;

static ggml_tensor * make_loop_ctrl_post_flagged(
        ggml_context * c,
        ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * gf_out,
        ggml_tensor * norm_w, ggml_tensor * flags, float eps) {
    ggml_tensor * res = ggml_inkling2_loop_ctrl_post(c, cur, msg, gf_out, norm_w, eps);
    res->src[4] = flags;
    return res;
}

static int bucket_rows(int n) {
    static constexpr int kBuckets[] = { 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64 };
    for (int b : kBuckets) if (n <= b) return b;
    return ((n + 31) / 32) * 32;
}

static int bucket_path(int w) {
    static constexpr int kBuckets[] = { 8, 16, 32, 64 };
    for (int b : kBuckets) if (w <= b) return b;
    return ((w + 31) / 32) * 32;
}

// Create a zero-copy 3D/2D view of a single plane inside a 4D/3D tree.prefix_* tensor (for prefill).
static ggml_tensor * plane_view_kv(ggml_context * c, ggml_tensor * kv4d, int plane) {
    return ggml_view_3d(c, kv4d, kv4d->ne[0], kv4d->ne[1], kv4d->ne[2],
                        kv4d->nb[1], kv4d->nb[2], (size_t) plane * kv4d->nb[3]);
}
static ggml_tensor * plane_view_conv(ggml_context * c, ggml_tensor * conv3d, int plane) {
    return ggml_view_2d(c, conv3d, conv3d->ne[0], conv3d->ne[1],
                        conv3d->nb[1], (size_t) plane * conv3d->nb[2]);
}

// ─── Shared Inkling2 Layer Building Blocks (Tree, Chunk Prefill & Wavefront) ─

struct AttnInputs {
    ggml_tensor * qkv[3]   = { nullptr, nullptr, nullptr };
    ggml_tensor * messages = nullptr;
    bool          same_qkv = false;
};

static AttnInputs build_attn_qkv_inputs(
        const Inkling2StepCtx & step,
        const Inkling2Weights & w,
        int ip,
        ggml_tensor * cur,
        const std::vector<ggml_tensor *> & blocks,
        const std::vector<ggml_tensor *> * bank_blocks,
        ggml_tensor * bank_out) {
    ggml_context * c              = step.graph.ctx;
    ggml_tensor *  inp_flags      = step.in.flags;
    const bool     use_fused_ctrl = step.mode.fused_loop_ctrl;
    const int      T              = step.mode.n_tokens;
    const auto & L = w.layers[ip];
    AttnInputs out;

    const Inkling2LoopLayer * loop = nullptr;
    if (bank_out != nullptr) {
        loop = &w.loop_layers[ip - w.core_start];
        out.messages = ggml_inkling2_attn_res_mix(
            c, bank_out, loop->msg_query, nullptr,
            (bank_blocks && !bank_blocks->empty()) ? bank_blocks->data() : nullptr,
            bank_blocks ? (int) bank_blocks->size() : 0,
            w.rms_eps); // [H, 4, T]
    }
    out.same_qkv = L.is_swa && (out.messages == nullptr);

    if (out.messages == nullptr) {
        if (L.attn_res_query == nullptr) {
            out.qkv[0] = rms_norm_w(c, cur, L.attn_norm, w.rms_eps);
            out.qkv[1] = out.qkv[2] = out.qkv[0];
        } else if (L.is_swa) {
            out.qkv[0] = ggml_inkling2_attn_res_mix(
                c, cur, L.attn_res_query, L.attn_norm,
                blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
            out.qkv[1] = out.qkv[2] = out.qkv[0];
        } else {
            ggml_tensor * m3 = ggml_inkling2_attn_res_mix(
                c, cur, L.attn_res_query, L.attn_qkv_norm,
                blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
            for (int j = 0; j < 3; ++j) {
                out.qkv[j] = ggml_view_2d(c, m3, w.n_embd, T, m3->nb[2], (size_t) j * m3->nb[1]);
            }
        }
    } else {
        ggml_tensor * pre_qkv = cur;
        if (L.attn_res_query) {
            ggml_tensor * mixed = ggml_inkling2_attn_res_mix(
                c, cur, L.attn_res_query, nullptr,
                blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
            pre_qkv = L.is_swa ? mixed : ggml_permute(c, mixed, 0, 2, 1, 3);
        }
        ggml_tensor * msg_qkv_v = ggml_view_3d(c, out.messages, w.n_embd, 3, T,
                                               out.messages->nb[1], out.messages->nb[2], 0);
        ggml_tensor * msg_qkv   = ggml_permute(c, msg_qkv_v, 0, 2, 1, 3); // [H, T, 3]
        ggml_tensor * nw_qkv    = L.is_swa ? L.attn_norm : L.attn_qkv_norm;
        ggml_tensor * gate      = (use_fused_ctrl && loop->ctrl_down_qkv->type == GGML_TYPE_Q8_0 && T <= 32)
            ? inkling2_ops::fused_loop_ctrl_pre_down(c, pre_qkv, msg_qkv, loop->ctrl_down_qkv, w.rms_eps)
            : ggml_mul_mat(c, loop->ctrl_down_qkv, ggml_inkling2_loop_ctrl_pre(c, pre_qkv, msg_qkv, w.rms_eps));
        ggml_tensor * gf_o      = ggml_mul_mat(c, loop->ctrl_gf_qkv, gate);
        ggml_tensor * qkv_in    = inp_flags
            ? make_loop_ctrl_post_flagged(c, pre_qkv, msg_qkv, gf_o, nw_qkv, inp_flags, w.rms_eps)
            : ggml_inkling2_loop_ctrl_post(c, pre_qkv, msg_qkv, gf_o, nw_qkv, w.rms_eps);
        for (int j = 0; j < 3; ++j) {
            out.qkv[j] = ggml_view_2d(c, qkv_in, w.n_embd, T, qkv_in->nb[1], (size_t) j * qkv_in->nb[2]);
        }
    }
    return out;
}

using AttnProj = Inkling2AttnProj;

static ggml_tensor * build_ffn_input(
        const Inkling2StepCtx & step,
        const Inkling2Weights & w,
        int ip,
        ggml_tensor * cur,
        const std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages) {
    ggml_context * c              = step.graph.ctx;
    ggml_tensor *  inp_flags      = step.in.flags;
    const bool     use_fused_ctrl = step.mode.fused_loop_ctrl;
    const int      T              = step.mode.n_tokens;
    const auto & L = w.layers[ip];
    if (messages == nullptr) {
        return ggml_inkling2_attn_res_mix(
            c, cur, L.ffn_res_query, L.ffn_norm,
            blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
    }
    const auto & loop = w.loop_layers[ip - w.core_start];
    cur = ggml_inkling2_attn_res_mix(
        c, cur, L.ffn_res_query, nullptr,
        blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
    ggml_tensor * mf    = ggml_view_2d(c, messages, w.n_embd, T, messages->nb[2],
                                       (size_t) Inkling2LoopLayer::CTRL_FFN * messages->nb[1]);
    ggml_tensor * cd_q8 = loop.ctrl_down[Inkling2LoopLayer::CTRL_FFN];
    ggml_tensor * cd_w  = loop.ctrl_down_f16[Inkling2LoopLayer::CTRL_FFN]
        ? loop.ctrl_down_f16[Inkling2LoopLayer::CTRL_FFN]
        : cd_q8;
    ggml_tensor * gate  = (use_fused_ctrl && cd_q8 && cd_q8->type == GGML_TYPE_Q8_0 && T <= 32)
        ? inkling2_ops::fused_loop_ctrl_pre_down(c, cur, mf, cd_q8, w.rms_eps)
        : ggml_mul_mat(c, cd_w, ggml_inkling2_loop_ctrl_pre(c, cur, mf, w.rms_eps));
    ggml_tensor * gf_o  = ggml_mul_mat(c, loop.ctrl_gf[Inkling2LoopLayer::CTRL_FFN], gate);
    return inp_flags
        ? make_loop_ctrl_post_flagged(c, cur, mf, gf_o, L.ffn_norm, inp_flags, w.rms_eps)
        : ggml_inkling2_loop_ctrl_post(c, cur, mf, gf_o, L.ffn_norm, w.rms_eps);
}

static ggml_tensor * build_prefill_moe(
        ggml_context * c,
        const Inkling2Weights & w,
        const Inkling2Layer & L,
        ggml_tensor * cur,
        int T) {
    ggml_tensor * rl   = ggml_mul_mat(c, L.ffn_gate_inp_q8 ? L.ffn_gate_inp_q8 : L.ffn_gate_inp, cur);
    ggml_tensor * sel  = ggml_inkling2_sigmoid_topk_ids(c, rl, L.ffn_exp_probs_b, w.n_expert_used);
    ggml_tensor * wsel = ggml_inkling2_sigmoid_topk_wts(c, rl, sel, w.route_scale, 1e-20f);
    ggml_tensor * x3   = ggml_reshape_3d(c, cur, w.n_embd, 1, T);
    ggml_tensor * gu   = ggml_mul_mat_id(c, L.ffn_gate_up_exps, x3, sel);
    ggml_tensor * act  = ggml_inkling2_situ(c, gu, w.situ_beta, w.situ_linear_beta);
    ggml_tensor * dn   = ggml_mul_mat_id(c, L.ffn_down_exps, act, sel);
    return ggml_ds4_moe_fused_combine_shared(c, dn, wsel, nullptr);
}

static ggml_tensor * build_prefill_attn_core(
        const Inkling2StepCtx & step,
        const Inkling2Weights & w,
        const Inkling2Layer & L,
        const AttnProj & p,
        ggml_tensor * k_p, ggml_tensor * v_p, ggml_tensor * st) {
    ggml_context * c        = step.graph.ctx;
    ggml_tensor *  inp_pos  = step.in.pos;
    ggml_tensor *  inp_meta = step.in.meta;
    const int Hq = w.n_head, Hk = w.n_head_kv, D = w.head_dim;
    const int kv_sz = Hk * D;
    const int swa = L.is_swa ? w.swa_window : 0;
    ggml_tensor * Q = nullptr, * rt = nullptr;
    {
        const inkling2_ops::QrRelTable qr = inkling2_ops::fused_clip_qr_rel_table(
            c, p.Q, L.attn_q_clip, p.R, L.attn_rel_clip,
            L.is_swa ? nullptr : inp_pos, L.attn_rel_bias, p.Sink,
            inkling2_ops::ClipQrRelParams{ D, w.d_rel, Hq, w.qk_clip, w.rel_clip, w.rms_eps,
                L.is_swa ? 0 : w.log_scale_floor, L.is_swa ? 0.0f : w.log_scale_alpha });
        Q = qr.q;
        rt = qr.rel_table;
    }
    ggml_tensor * kd_dep = ggml_inkling2_sconv_kv_write(
        c, p.K, L.attn_k_conv, st, st, p.k_dyn, k_p, inp_pos,
        0, D, Hk, 0, swa, w.qk_clip, w.rms_eps, 1);
    ggml_tensor * vd_dep = ggml_inkling2_sconv_kv_write(
        c, p.V, L.attn_v_conv, st, st, p.v_dyn, v_p, inp_pos,
        kv_sz, D, Hk, 1, swa, w.qk_clip, w.rms_eps, 1);
    return ggml_inkling2_attn_rel(
        c, Q, k_p, v_p, rt, inp_meta, kd_dep, vd_dep, p.Gate, swa, w.rel_extent, 0, 1);
}

static ggml_tensor * build_prefill_layer(
        const Inkling2StepCtx & step,
        const Inkling2Weights & w,
        const Inkling2TreeCache & tc,
        int ip,
        ggml_tensor * cur,
        std::vector<ggml_tensor *> & blocks,
        const std::vector<ggml_tensor *> * bank,
        ggml_tensor * bank_out) {
    ggml_context * c        = step.graph.ctx;
    const int      plane    = step.plane;
    const int      n_tokens = step.mode.n_tokens;
    const auto & L = w.layers[ip];
    const int kv_sz = w.n_head_kv * w.head_dim;
    ggml_tensor * inpSA = cur;
    ggml_tensor * k_p = plane_view_kv(c, tc.prefix_k[ip], plane);
    ggml_tensor * v_p = plane_view_kv(c, tc.prefix_v[ip], plane);
    ggml_tensor * st  = plane_view_conv(c, tc.prefix_conv[ip], plane);

    AttnInputs ai = build_attn_qkv_inputs(step, w, ip, cur, blocks, bank, bank_out);
    AttnProj   ap(c, w, L, ai.qkv, ai.same_qkv);
    ggml_tensor * ao = build_prefill_attn_core(step, w, L, ap, k_p, v_p, st);

    cur = ggml_mul_mat(c, L.wo, ao);
    if (ip % w.attn_res_block == 0) {
        cur = ggml_inkling2_sconv(c, cur, L.attn_post_conv, st, st, nullptr, 2 * kv_sz, 0, 1);
        blocks.push_back(inpSA);
    } else {
        cur = ggml_inkling2_sconv_add(c, cur, L.attn_post_conv, st, st, nullptr, inpSA, 2 * kv_sz, 0, 1);
    }
    ggml_tensor * ffn_inp = cur;
    cur = build_ffn_input(step, w, ip, cur, blocks, ai.messages);
    cur = build_prefill_moe(c, w, L, cur, n_tokens);
    return ggml_inkling2_sconv_add(c, cur, L.ffn_post_conv, st, st, nullptr, ffn_inp, 2 * kv_sz + w.n_embd, 0, 1);
}

static void upload_prefill_pos_meta(ggml_tensor * inp_pos, ggml_tensor * inp_meta, int pos0, int len) {
    std::vector<int32_t> pos_v(len);
    for (int i = 0; i < len; ++i) pos_v[i] = pos0 + i;
    int32_t meta[4] = { pos0, pos0 + len, 0, pos0 + len };
    ggml_backend_tensor_set(inp_pos,  pos_v.data(), 0, (size_t) len * sizeof(int32_t));
    ggml_backend_tensor_set(inp_meta, meta,         0, sizeof(meta));
}

struct TailDrafterKv {
    int tail_beg = 0;
    int tail_n   = 0;
    ggml_tensor * inp_pos  = nullptr;
    ggml_tensor * inp_wpos = nullptr;

    void build(ggml_context * c, ggml_cgraph * gf,
               const Inkling2Weights & w, const Inkling2TreeCache & tc,
               ggml_tensor * const taps[5], int chunk_pos, int chunk_len) {
        tail_beg = std::max(0, tc.draft_pref_start - chunk_pos);
        tail_n   = std::max(0, chunk_len - tail_beg);
        if (tail_n <= 0) return;
        auto slice_tail = [&](ggml_tensor * t) -> ggml_tensor * {
            if (tail_beg == 0 && tail_n == chunk_len) return t;
            return ggml_view_2d(c, t, t->ne[0], tail_n, t->nb[1], (size_t) tail_beg * t->nb[1]);
        };
        ggml_tensor * f01 = ggml_concat(c, slice_tail(taps[0]), slice_tail(taps[1]), 0);
        ggml_tensor * f23 = ggml_concat(c, slice_tail(taps[2]), slice_tail(taps[3]), 0);
        ggml_tensor * feats_tail = ggml_concat(c, ggml_concat(c, f01, f23, 0), slice_tail(taps[4]), 0);
        inp_pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, tail_n);
        inp_wpos = ggml_new_tensor_1d(c, GGML_TYPE_I32, tail_n);
        ggml_set_input(inp_pos);
        ggml_set_input(inp_wpos);
        inkling2_2dsd_append_prefix_kv_graph(c, gf, w.twodsd, tc, feats_tail, inp_pos, inp_wpos);
    }

    void upload(const Inkling2TreeCache & tc, int chunk_pos) const {
        if (tail_n <= 0) return;
        std::vector<int32_t> dr_pos(tail_n), dr_wpos(tail_n);
        for (int i = 0; i < tail_n; ++i) {
            dr_pos[i]  = chunk_pos + tail_beg + i;
            dr_wpos[i] = (chunk_pos + tail_beg - tc.draft_pref_start) + i;
        }
        ggml_backend_tensor_set(inp_pos,  dr_pos.data(),  0, (size_t) tail_n * sizeof(int32_t));
        ggml_backend_tensor_set(inp_wpos, dr_wpos.data(), 0, (size_t) tail_n * sizeof(int32_t));
    }
};

static ggml_tensor * build_prefill_last_greedy(
        ggml_context * c, ggml_cgraph * gf,
        const Inkling2Weights & w,
        ggml_tensor * final_out_norm,
        int n_tokens) {
    ggml_tensor * lm_in = ggml_view_2d(c, final_out_norm, w.n_embd, 1, final_out_norm->nb[1],
                                       (size_t) (n_tokens - 1) * final_out_norm->nb[1]);
    ggml_tensor * raw_l = ggml_mul_mat(c, w.output, lm_in);
    ggml_tensor * soft  = ggml_inkling2_softcap_slice(c, raw_l, w.n_vocab_unpadded, w.logit_softcap);
    ggml_tensor * greedy_t = ggml_argmax(c, soft);
    ggml_set_output(greedy_t);
    ggml_build_forward_expand(gf, greedy_t);
    return greedy_t;
}

// Build one physical layer inside a 2DSD phase graph (Prelude / Core / Coda).
static ggml_tensor * build_tree_layer(
        const Inkling2StepCtx & step,
        const Inkling2Weights & w,
        Inkling2TreeCache & tc,
        int ip,
        ggml_tensor * cur,
        std::vector<ggml_tensor *> & blocks,
        const std::vector<ggml_tensor *> * bank_blocks,
        ggml_tensor * bank_out) {
    ggml_context *               c            = step.graph.ctx;
    ggml_cgraph *                gf           = step.graph.gf;
    std::vector<ggml_tensor *> & expert_nodes = *step.graph.expert_nodes;
    const Inkling2StepInputs &   in           = step.in;
    const bool                   has_later    = step.mode.has_later;
    const bool                   use_split    = step.mode.use_split;
    const int                    row_b        = step.mode.n_tokens;
    const int                    path_b       = step.mode.path_b;
    const auto & L = w.layers[ip];
    const int Hq = w.n_head, Hk = w.n_head_kv, D = w.head_dim;
    const int kv_sz = Hk * D;
    const int m_stride = 11 + path_b;
    const int swa = L.is_swa ? w.swa_window : 0;

    ggml_tensor * inpSA = cur;
    AttnInputs ai = build_attn_qkv_inputs(
        step, w, ip, cur, blocks,
        has_later ? bank_blocks : nullptr, has_later ? bank_out : nullptr);
    AttnProj ap(c, w, L, ai.qkv, ai.same_qkv);

    ggml_tensor * Q = nullptr, * rt = nullptr;
    {
        const inkling2_ops::QrRelTable qr = inkling2_ops::fused_clip_qr_rel_table(
            c, ap.Q, L.attn_q_clip, ap.R, L.attn_rel_clip,
            L.is_swa ? nullptr : in.pos, L.attn_rel_bias, ap.Sink,
            inkling2_ops::ClipQrRelParams{ D, w.d_rel, Hq, w.qk_clip, w.rel_clip, w.rms_eps,
                L.is_swa ? 0 : w.log_scale_floor, L.is_swa ? 0.0f : w.log_scale_alpha });
        Q = qr.q;
        rt = qr.rel_table;
    }

    // Tree K/V ShortConv + KV write:
    // SWA layers (20/24) fuse K+V into 1 launch (subop 41); Global layers keep 2 launches (dynamic taps).
    ggml_tensor * dep_kv = nullptr;
    if (L.is_swa) {
        dep_kv = inkling2_ops::tree_sconv_kv_write_kv(
            c, ap.K, ap.V, L.attn_k_conv, L.attn_v_conv,
            tc.prefix_conv[ip], tc.tree_conv[ip], in.meta,
            tc.tree_k[ip], tc.tree_v[ip],
            inkling2_ops::TreeSconvKvWriteKvParams{ D, Hk, m_stride, w.qk_clip, w.rms_eps });
    } else {
        ggml_tensor * dep_k = inkling2_ops::tree_sconv_kv_write(
            c, ap.K, L.attn_k_conv, tc.prefix_conv[ip], tc.tree_conv[ip], in.meta, ap.k_dyn,
            tc.tree_k[ip], nullptr,
            inkling2_ops::TreeSconvKvWriteParams{ 0, D, Hk, 0, m_stride, w.qk_clip, w.rms_eps });
        dep_kv = inkling2_ops::tree_sconv_kv_write(
            c, ap.V, L.attn_v_conv, tc.prefix_conv[ip], tc.tree_conv[ip], in.meta, ap.v_dyn,
            tc.tree_v[ip], dep_k,
            inkling2_ops::TreeSconvKvWriteParams{ kv_sz, D, Hk, 1, m_stride, w.qk_clip, w.rms_eps });
    }

    ggml_tensor * attn_out = inkling2_ops::tree_attn_rel(
        c, Q, tc.prefix_k[ip], tc.prefix_v[ip], tc.tree_k[ip], tc.tree_v[ip],
        rt, in.meta, in.prefix_len, ap.Gate, dep_kv, swa, w.rel_extent, m_stride, path_b);

    // Output proj + tree attn_post ShortConv
    cur = ggml_mul_mat(c, L.wo, attn_out);
    if (ip % w.attn_res_block == 0) {
        cur = inkling2_ops::tree_sconv(c, cur, L.attn_post_conv, tc.prefix_conv[ip], tc.tree_conv[ip],
                              in.meta, nullptr, nullptr, 2 * kv_sz, 0, m_stride);
        blocks.push_back(inpSA);
    } else {
        cur = inkling2_ops::tree_sconv(c, cur, L.attn_post_conv, tc.prefix_conv[ip], tc.tree_conv[ip],
                              in.meta, nullptr, inpSA, 2 * kv_sz, 0, m_stride);
    }
    ggml_tensor * ffn_inp = cur;
    cur = build_ffn_input(step, w, ip, cur, blocks, ai.messages);

    // Fused Q8_0 router (with FLAG_PADDING -> copies row 0 experts!) + MoE SITU (Single or Dual-GPU)
    const bool do_split = use_split && w.expert_backend && w.split_exp > 0 && w.split_exp < w.n_expert &&
                          L.exp_gate_up_tail && row_b <= 64 && w.n_expert == 128 && w.n_expert_used == 8;
    ggml_tensor * w_router = L.ffn_gate_inp_q8 ? L.ffn_gate_inp_q8 : L.ffn_gate_inp;

    if (do_split) {
        ggml_tensor * packed = inkling2_ops::fused_router_q8_topk(
            c, w_router, cur, L.ffn_exp_probs_b, in.flags, w.n_expert_used, w.route_scale, 1e-20f, w.split_pct);
        ggml_tensor * hot_sel  = ggml_view_2d(c, packed, w.n_expert_used, row_b, packed->nb[1], 0);
        ggml_tensor * cold_sel = ggml_view_2d(c, packed, w.n_expert_used, row_b, packed->nb[1], packed->nb[2]);
        ggml_tensor * wsel     = ggml_view_2d(c, packed, w.n_expert_used, row_b, packed->nb[1], 2 * packed->nb[2]);
        ggml_build_forward_expand(gf, hot_sel);
        ggml_build_forward_expand(gf, cold_sel);
        ggml_build_forward_expand(gf, wsel);

        ggml_tensor * x3 = ggml_reshape_3d(c, cur, w.n_embd, 1, row_b);
        ggml_tensor * hot_gu   = ggml_mul_mat_id(c, L.ffn_gate_up_exps, x3, hot_sel);
        ggml_tensor * hot_act  = ggml_inkling2_situ(c, hot_gu, w.situ_beta, w.situ_linear_beta);
        ggml_tensor * hot_down = ggml_mul_mat_id(c, L.ffn_down_exps, hot_act, hot_sel);

        const int cold_sum_f16 = (row_b > 32) ? 1 : 0;
        ggml_tensor * cold_in  = (row_b > 32) ? ggml_cast(c, cur, GGML_TYPE_F16) : cur;
        ggml_tensor * cold_f32 = (cold_in->type == GGML_TYPE_F16) ? ggml_cast(c, cold_in, GGML_TYPE_F32) : cold_in;
        if (cold_f32 != cold_in) expert_nodes.push_back(cold_f32);
        ggml_tensor * cold_x3   = ggml_reshape_3d(c, cold_f32, w.n_embd, 1, row_b);
        ggml_tensor * cold_gu   = ggml_mul_mat_id(c, L.exp_gate_up_tail, cold_x3, cold_sel);
        ggml_tensor * cold_act  = ggml_inkling2_situ(c, cold_gu, w.situ_beta, w.situ_linear_beta);
        ggml_tensor * cold_down = ggml_mul_mat_id(c, L.exp_down_tail, cold_act, cold_sel);
        ggml_tensor * cold_sum  = ggml_inkling2_moe_masked_sum(c, cold_down, wsel, cold_sel, nullptr, cold_sum_f16);
        expert_nodes.insert(expert_nodes.end(), { cold_gu, cold_act, cold_down, cold_sum });
        ggml_build_forward_expand(gf, cold_sum);
        ggml_build_forward_expand(gf, hot_down);

        // Fused MoE masked sum + peer join + tree ffn_post ShortConv + residual add (subop 42)
        return inkling2_ops::fused_moe_masked_sum_tree_sconv_add(
            c, hot_down, wsel, hot_sel, cold_sum,
            L.ffn_post_conv, tc.prefix_conv[ip], tc.tree_conv[ip], in.meta, ffn_inp,
            2 * kv_sz + w.n_embd, m_stride);
    }

    ggml_tensor * packed = inkling2_ops::fused_router_q8_topk(
        c, w_router, cur, L.ffn_exp_probs_b, in.flags, w.n_expert_used, w.route_scale, 1e-20f, 0);
    ggml_tensor * sel  = ggml_view_2d(c, packed, w.n_expert_used, row_b, packed->nb[1], 0);
    ggml_tensor * wsel = ggml_view_2d(c, packed, w.n_expert_used, row_b, packed->nb[1], packed->nb[2]);

    ggml_tensor * x3   = ggml_reshape_3d(c, cur, w.n_embd, 1, row_b);
    ggml_tensor * gu   = ggml_mul_mat_id(c, L.ffn_gate_up_exps, x3, sel);
    ggml_tensor * act  = ggml_inkling2_situ(c, gu, w.situ_beta, w.situ_linear_beta);
    ggml_tensor * down = ggml_mul_mat_id(c, L.ffn_down_exps, act, sel);
    // Fused MoE masked sum + tree ffn_post ShortConv + residual add (subop 42)
    return inkling2_ops::fused_moe_masked_sum_tree_sconv_add(
        c, down, wsel, sel, nullptr,
        L.ffn_post_conv, tc.prefix_conv[ip], tc.tree_conv[ip], in.meta, ffn_inp,
        2 * kv_sz + w.n_embd, m_stride);
}

static bool alloc_phase_graph(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        Inkling2TwoDSDPhaseGraph & g,
        size_t max_nodes,
        bool use_split) {
    const bool need_sched = use_split && !g.expert_nodes.empty() && w.expert_backend && cache.split_cpu;
    if (need_sched) {
        ggml_backend_t backends[3] = { target_backend, w.expert_backend, cache.split_cpu };
        ggml_backend_sched_t sched = g.arena->adopt_sched(
            ggml_backend_sched_new(backends, nullptr, 3, max_nodes, true, false), w.expert_backend);
        if (!sched) return false;
        ggml_backend_sched_set_late_cross_input_split(sched, true);
        ggml_backend_cuda_set_copy_tail(target_backend, true);
        ggml_backend_cuda_set_copy_tail(w.expert_backend, true);
        ggml_backend_sched_reset(sched);
        const std::unordered_set<const ggml_tensor *> on_exp(g.expert_nodes.begin(), g.expert_nodes.end());
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor * node = ggml_graph_node(g.gf, i);
            for (ggml_tensor * src : node->src) {
                for (ggml_tensor * t = src; t; t = t->view_src) {
                    if ((t->flags & GGML_TENSOR_FLAG_INPUT) && !t->buffer) {
                        ggml_backend_sched_set_tensor_backend(sched, t, target_backend);
                    }
                }
            }
            const bool is_view = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                                 node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                                 node->op == GGML_OP_TRANSPOSE;
            if (on_exp.count(node)) {
                ggml_backend_sched_set_tensor_backend(sched, node, w.expert_backend);
            } else if (!is_view && ggml_backend_supports_op(target_backend, node)) {
                ggml_backend_sched_set_tensor_backend(sched, node, target_backend);
            }
        }
        return ggml_backend_sched_alloc_graph(sched, g.gf);
    }
    ggml_gallocr_t ga = g.arena->adopt_alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend)));
    return ga && ggml_gallocr_alloc_graph(ga, g.gf);
}

static bool build_phase_graph(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        Inkling2TwoDSDPhaseGraph & g,
        int phase_id, // 0=prelude, 1=core, 2=coda
        const Inkling2StepMode & mode) {
    const int  row_b     = mode.n_tokens;
    const int  path_b    = mode.path_b;
    const bool has_later = mode.has_later;
    const bool use_split = mode.use_split;
    auto & tc = cache.tree;
    const int m_stride = 11 + path_b;
    const size_t max_nodes = (phase_id == 1) ? 12288 : 6144;
    struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + (12 << 20), nullptr, true };
    ggml_context * c = g.arena.emplace(target_backend, gp).ctx();
    g.gf = ggml_new_graph_custom(c, max_nodes, false);
    g.expert_nodes.clear();

    g.inp_meta       = ggml_new_tensor_2d(c, GGML_TYPE_I32, m_stride, row_b);
    g.inp_prefix_len = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    g.inp_pos        = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
    g.inp_flags      = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
    g.inp_slot       = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
    ggml_set_input(g.inp_meta);
    ggml_set_input(g.inp_prefix_len);
    ggml_set_input(g.inp_pos);
    ggml_set_input(g.inp_flags);
    ggml_set_input(g.inp_slot);

    // Tree layers use the fused loop-controller kernels; only core layers mix a bank.
    Inkling2StepMode layer_mode = mode;
    layer_mode.fused_loop_ctrl = true;
    layer_mode.has_later       = (phase_id == 1) && has_later;
    const Inkling2StepCtx step{ { c, g.gf, &g.expert_nodes },
                                { g.inp_pos, /*write_pos=*/nullptr, g.inp_meta, g.inp_flags, g.inp_prefix_len },
                                0, layer_mode };

    if (phase_id == 0) {
        // ── Prelude (L0..core_start-1) ─────────────────────────────────
        g.inp_tokens = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
        ggml_set_input(g.inp_tokens);

        ggml_tensor * cur = rms_norm_w(c, ggml_get_rows(c, w.tok_embd, g.inp_tokens), w.tok_norm, w.rms_eps);
        std::vector<ggml_tensor *> blocks;
        ggml_tensor * tap_l2 = nullptr;

        for (int ip = 0; ip < w.core_start; ++ip) {
            if (ip == w.twodsd.feature_layers[0]) tap_l2 = cur;
            cur = build_tree_layer(step, w, tc, ip, cur, blocks, nullptr, nullptr);
        }
        for (size_t b = 0; b < tc.pre_blocks.size() && b < blocks.size(); ++b) {
            ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.pre_blocks[b], blocks[b], g.inp_slot));
        }
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.pre_partial, cur, g.inp_slot));
        if (tap_l2) {
            ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.pre_tap, tap_l2, g.inp_slot));
        }
    } else if (phase_id == 1) {
        // ── Fused Multi-Pass Core (L6..17 across passes 0/1/2 together!) ──
        g.inp_flat_cur = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
        ggml_set_input(g.inp_flat_cur);
        if (has_later) {
            g.inp_flat_prev = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b);
            ggml_set_input(g.inp_flat_prev);
        }

        std::vector<ggml_tensor *> blocks;
        blocks.reserve(tc.pre_blocks.size() + tc.core_blocks.size());
        for (ggml_tensor * pb : tc.pre_blocks) {
            blocks.push_back(ggml_get_rows(c, pb, g.inp_slot));
        }
        ggml_tensor * cur = ggml_get_rows(c, tc.pre_partial, g.inp_slot);

        std::vector<ggml_tensor *> bank_blocks;
        ggml_tensor * bank_out = nullptr;
        if (has_later) {
            // Bank skips core_blocks[0] (= pre_partial closed at L6), keeping core_blocks[1..] + core_partial[prev]
            for (size_t b = 1; b < tc.core_blocks.size(); ++b) {
                bank_blocks.push_back(ggml_get_rows(c, tc.core_blocks[b], g.inp_flat_prev));
            }
            bank_out = ggml_get_rows(c, tc.core_partial, g.inp_flat_prev);
        }

        ggml_tensor * core_tap_out[3] = { nullptr, nullptr, nullptr };
        for (int ip = w.core_start; ip < w.core_end; ++ip) {
            for (int ti = 0; ti < 3; ++ti) {
                if (ip == w.twodsd.feature_layers[1 + ti]) core_tap_out[ti] = cur;
            }
            cur = build_tree_layer(step, w, tc, ip, cur, blocks,
                                   has_later ? &bank_blocks : nullptr, bank_out);
        }

        const size_t pre_n = tc.pre_blocks.size();
        for (size_t b = 0; b < tc.core_blocks.size() && (pre_n + b) < blocks.size(); ++b) {
            ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.core_blocks[b], blocks[pre_n + b], g.inp_flat_cur));
        }
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.core_partial, cur, g.inp_flat_cur));
        for (int ti = 0; ti < 3; ++ti) {
            if (core_tap_out[ti]) {
                ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.core_taps[ti], core_tap_out[ti], g.inp_flat_cur));
            }
        }
    } else {
        // ── Fused Multi-Depth Coda (L18..23 across depths {1, 2, 3}!) ──
        g.inp_flat_cur = ggml_new_tensor_1d(c, GGML_TYPE_I32, row_b); // depth_idx * S + slot
        ggml_set_input(g.inp_flat_cur);

        std::vector<ggml_tensor *> blocks;
        blocks.reserve(tc.pre_blocks.size() + tc.core_blocks.size() + 2);
        for (ggml_tensor * pb : tc.pre_blocks) {
            blocks.push_back(ggml_get_rows(c, pb, g.inp_slot));
        }
        for (ggml_tensor * cb : tc.core_blocks) {
            blocks.push_back(ggml_get_rows(c, cb, g.inp_flat_cur));
        }
        ggml_tensor * cur = ggml_get_rows(c, tc.core_partial, g.inp_flat_cur);

        ggml_tensor * tap_l22 = nullptr;
        for (int ip = w.core_end; ip < w.n_layer_phys; ++ip) {
            if (ip == w.twodsd.feature_layers[4]) tap_l22 = cur;
            cur = build_tree_layer(step, w, tc, ip, cur, blocks, nullptr, nullptr);
        }

        // Assemble 5-tap depth features [5*H, row_b] -> write into node_features[depth_idx*S + slot] (F16)
        ggml_tensor * t0 = ggml_get_rows(c, tc.pre_tap, g.inp_slot);
        ggml_tensor * t1 = ggml_get_rows(c, tc.core_taps[0], g.inp_flat_cur);
        ggml_tensor * t2 = ggml_get_rows(c, tc.core_taps[1], g.inp_flat_cur);
        ggml_tensor * t3 = ggml_get_rows(c, tc.core_taps[2], g.inp_flat_cur);
        ggml_tensor * f01  = ggml_concat(c, t0, t1, 0);
        ggml_tensor * f23  = ggml_concat(c, t2, t3, 0);
        ggml_tensor * f03  = ggml_concat(c, f01, f23, 0);
        ggml_tensor * f04  = ggml_concat(c, f03, tap_l22, 0); // F32 [5*H, row_b]
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, tc.node_features, f04, g.inp_flat_cur));

        // Final AttnRes mix + output_norm + LM head + softcap + argmax
        ggml_tensor * out_norm = ggml_inkling2_attn_res_mix(
            c, cur, w.output_res_query, w.output_norm,
            blocks.empty() ? nullptr : blocks.data(), (int) blocks.size(), w.rms_eps);
        ggml_tensor * raw_logits = ggml_mul_mat(c, w.output, out_norm);
        ggml_tensor * logits = ggml_inkling2_softcap_slice(c, raw_logits, w.n_vocab_unpadded, w.logit_softcap);
        g.out_greedy = ggml_argmax(c, logits);
        ggml_set_output(g.out_greedy);
        ggml_build_forward_expand(g.gf, g.out_greedy);
    }

    if (!alloc_phase_graph(target_backend, w, cache, g, max_nodes, use_split)) {
        g.arena.reset();
        g.gf = nullptr;
        return false;
    }
    g.built = true;
    return true;
}

struct StagedPhaseInputs {
    int row_b  = 0;
    int path_b = 0;
    std::vector<int32_t> meta;
    std::vector<int32_t> pos;
    std::vector<int32_t> flags;
    std::vector<int32_t> tokens;
    std::vector<int32_t> slot;
    std::vector<int32_t> flat_cur;
    std::vector<int32_t> flat_prev;
};

static StagedPhaseInputs stage_phase_rows(
        const std::vector<const Inkling2TwoDSDNodeDesc *> & rows,
        const std::vector<int> & planes,
        const std::vector<int> & flags_in,
        int max_nodes,
        int prefix_len) {
    const int n = (int) rows.size();
    int max_path = 1;
    for (const auto * nd : rows) {
        max_path = std::max(max_path, (int) nd->ancestors.size() + 1);
    }
    const int row_b  = bucket_rows(n);
    const int path_b = bucket_path(max_path);
    const int m_stride = 11 + path_b;
    const int S = max_nodes + 1;
    const int scratch = max_nodes;

    StagedPhaseInputs st;
    st.row_b  = row_b;
    st.path_b = path_b;
    st.meta.assign((size_t) row_b * m_stride, -1);
    st.pos.assign(row_b, prefix_len);
    st.flags.assign(row_b, kInkling2TwoDSDFlagsPadding);
    st.tokens.assign(row_b, rows[0]->token);
    st.slot.assign(row_b, scratch);
    st.flat_cur.assign(row_b, scratch);
    st.flat_prev.assign(row_b, scratch);

    // Map (slot -> row index in this call) for same-call ShortConv hist_row resolution
    std::unordered_map<int, int> row_of;
    row_of.reserve((size_t) n * 2);
    for (int r = 0; r < n; ++r) row_of[rows[r]->slot] = r;

    // Initialize padding rows safely: scratch slot, plane 0, prefix history (-1,-2,-3), self in path[0]
    for (int r = n; r < row_b; ++r) {
        int32_t * mt = st.meta.data() + (size_t) r * m_stride;
        mt[0] = scratch;
        mt[1] = prefix_len;
        mt[2] = 0;
        mt[3] = kInkling2TwoDSDFlagsPadding;
        mt[4] = 0;
        mt[5] = -1; mt[6] = -1; mt[7] = -1;
        mt[8] = -1; mt[9] = -2; mt[10] = -3;
        mt[11] = scratch;
    }

    for (int r = 0; r < n; ++r) {
        const auto & nd = *rows[r];
        const int plane = planes[r];
        const int flg   = flags_in[r];
        int32_t * mt = st.meta.data() + (size_t) r * m_stride;

        mt[0] = nd.slot;
        mt[1] = nd.pos;
        mt[2] = plane;
        mt[3] = flg;
        mt[4] = 0;

        const int n_anc = (int) nd.ancestors.size();
        for (int j = 0; j < 3; ++j) {
            const int behind = n_anc - 3 + j;
            if (behind >= 0) {
                const int anc_slot = nd.ancestors[behind];
                auto it = row_of.find(anc_slot);
                if (it != row_of.end() && planes[it->second] == plane) {
                    mt[5 + j] = it->second; // same-call input row
                    mt[8 + j] = anc_slot;
                } else {
                    mt[5 + j] = -1;
                    mt[8 + j] = anc_slot;   // tree_conv[plane, anc_slot]
                }
            } else {
                mt[5 + j] = -1;
                // prefix_conv index = 3 + behind in {0, 1, 2}, encoded as -(idx + 1) in {-1, -2, -3}
                const int pidx = 3 + behind;
                mt[8 + j] = -(pidx + 1);
            }
        }
        for (int e = 0; e < n_anc; ++e) mt[11 + e] = nd.ancestors[e];
        mt[11 + n_anc] = nd.slot;

        st.pos[r]       = nd.pos;
        st.flags[r]     = flg;
        st.tokens[r]    = nd.token;
        st.slot[r]      = nd.slot;
        st.flat_cur[r]  = plane * S + nd.slot;
        st.flat_prev[r] = std::max(0, plane - 1) * S + nd.slot;
    }
    return st;
}

static bool run_phase(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        int phase_id,
        const StagedPhaseInputs & st,
        bool has_later,
        bool allow_split,
        std::vector<int32_t> * out_greedy = nullptr) {
    auto & tc = cache.tree;
    const bool use_split = allow_split && w.expert_backend && w.split_exp > 0 &&
                           st.row_b >= kDual2DSDMinRows && st.row_b <= 64;
    const auto key = std::make_tuple(phase_id, st.row_b, st.path_b, has_later ? 1 : 0, use_split ? 1 : 0);
    auto & g = tc.phase_graphs[key];
    if (!g.built) {
        const Inkling2StepMode mode{ st.row_b, /*verify=*/false, use_split, /*use_split_kv=*/false,
                                     /*capture_taps=*/false, has_later, st.path_b };
        if (!build_phase_graph(target_backend, w, cache, g, phase_id, mode)) {
            return false;
        }
    }

    const int32_t pref_len = tc.prefix_len;
    ggml_backend_tensor_set(g.inp_meta,       st.meta.data(),  0, st.meta.size()  * sizeof(int32_t));
    ggml_backend_tensor_set(g.inp_prefix_len, &pref_len,       0, sizeof(pref_len));
    ggml_backend_tensor_set(g.inp_pos,        st.pos.data(),   0, st.pos.size()   * sizeof(int32_t));
    ggml_backend_tensor_set(g.inp_flags,      st.flags.data(), 0, st.flags.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.inp_slot,       st.slot.data(),  0, st.slot.size()  * sizeof(int32_t));
    if (g.inp_tokens)    ggml_backend_tensor_set(g.inp_tokens,    st.tokens.data(),    0, st.tokens.size()    * sizeof(int32_t));
    if (g.inp_flat_cur)  ggml_backend_tensor_set(g.inp_flat_cur,  st.flat_cur.data(),  0, st.flat_cur.size()  * sizeof(int32_t));
    if (g.inp_flat_prev) ggml_backend_tensor_set(g.inp_flat_prev, st.flat_prev.data(), 0, st.flat_prev.size() * sizeof(int32_t));

    ggml_status status = GGML_STATUS_SUCCESS;
    ggml_backend_sched_t sched = g.arena ? g.arena->sched() : nullptr;
    if (sched) {
        status = ggml_backend_sched_graph_compute_async(sched, g.gf);
        // Only issue Strix idle hold on Coda (or when explicitly synced) to keep Strix warm across
        // the ~2.6 ms drafter window without injecting a hold barrier between Prelude -> Core -> Coda!
        if (status == GGML_STATUS_SUCCESS && w.expert_backend && out_greedy) {
            ggml_backend_cuda_hold(w.expert_backend, 8000);
        }
        if (status == GGML_STATUS_SUCCESS && out_greedy) {
            ggml_backend_sched_synchronize(sched);
        }
    } else {
        // Chain Prelude/Core asynchronously on the same GPU stream when no host readback is requested;
        // Coda (with out_greedy) performs the single end-of-step sync!
        status = out_greedy
            ? ggml_backend_graph_compute(target_backend, g.gf)
            : ggml_backend_graph_compute_async(target_backend, g.gf);
    }
    if (status != GGML_STATUS_SUCCESS) return false;

    if (out_greedy && g.out_greedy) {
        out_greedy->resize((size_t) st.row_b);
        ggml_backend_tensor_get(g.out_greedy, out_greedy->data(), 0, (size_t) st.row_b * sizeof(int32_t));
    }
    return true;
}

} // namespace

// ─── 60-Plane Multi-Depth Prefill Chunk ─────────────────────────────────
bool inkling2_2dsd_prefill_chunk(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        const int32_t * tokens,
        int n_tokens,
        int pos0,
        bool is_last_chunk,
        int32_t & out_greedy_tok) {
    if (!w.twodsd.loaded || !cache.tree.active || n_tokens <= 0) return false;
    auto & tc = cache.tree;

    const size_t max_nodes = 24576;
    struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + (24 << 20), nullptr, true };
    ggml_context * c = ggml_init(gp);
    if (!c) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(c, max_nodes, false);

    ggml_tensor * inp_tok  = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tokens);
    ggml_tensor * inp_pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tokens);
    ggml_tensor * inp_meta = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4);
    ggml_set_input(inp_tok);
    ggml_set_input(inp_pos);
    ggml_set_input(inp_meta);
    const Inkling2StepCtx step{ { c, gf }, { inp_pos, /*write_pos=*/nullptr, inp_meta }, 0,
                                Inkling2StepMode{ n_tokens } };

    // 1. Prelude (L0..5, plane 0)
    ggml_tensor * cur = rms_norm_w(c, ggml_get_rows(c, w.tok_embd, inp_tok), w.tok_norm, w.rms_eps);
    std::vector<ggml_tensor *> prelude_blocks;
    ggml_tensor * tap_l2 = nullptr;
    for (int ip = 0; ip < w.core_start; ++ip) {
        if (ip == w.twodsd.feature_layers[0]) tap_l2 = cur;
        cur = build_prefill_layer(step, w, tc, ip, cur, prelude_blocks, nullptr, nullptr);
    }
    ggml_tensor * prelude_cur = cur;

    // 2. For each pass p in 0..n_passes-1: run Core (L6..17, plane p), then run Coda (L18..23)
    // on final depth-3 pass and clone depth-3 prefix KV/conv -> planes 0 & 1 (~40 us!).
    std::vector<ggml_tensor *> bank;
    ggml_tensor * bank_out = nullptr;
    ggml_tensor * loop3_taps[5] = { tap_l2, nullptr, nullptr, nullptr, nullptr };
    ggml_tensor * final_out_norm = nullptr;

    for (int pass = 0; pass < w.n_passes; ++pass) {
        std::vector<ggml_tensor *> blocks = prelude_blocks;
        ggml_tensor * p_cur = prelude_cur;
        const Inkling2StepCtx pass_step = step.at_plane(pass);

        for (int ip = w.core_start; ip < w.core_end; ++ip) {
            if (pass == w.n_passes - 1) {
                for (int ti = 0; ti < 3; ++ti) {
                    if (ip == w.twodsd.feature_layers[1 + ti]) loop3_taps[1 + ti] = p_cur;
                }
            }
            p_cur = build_prefill_layer(pass_step, w, tc, ip, p_cur, blocks,
                                        (pass > 0) ? &bank : nullptr, (pass > 0) ? bank_out : nullptr);
        }

        // Update bank for next pass BEFORE coda modifies `blocks`
        std::vector<ggml_tensor *> next_bank(blocks.begin() + (ptrdiff_t) prelude_blocks.size() + 1, blocks.end());
        ggml_tensor * next_bank_out = p_cur;

        if (pass == w.n_passes - 1) {
            std::vector<ggml_tensor *> coda_blocks = blocks;
            ggml_tensor * c_cur = p_cur;
            for (int ip = w.core_end; ip < w.n_layer_phys; ++ip) {
                if (ip == w.twodsd.feature_layers[4]) loop3_taps[4] = c_cur;
                c_cur = build_prefill_layer(pass_step, w, tc, ip, c_cur, coda_blocks, nullptr, nullptr);
                const int swa = w.layers[ip].is_swa ? w.swa_window : 0;
                ggml_build_forward_expand(gf, inkling2_ops::tree_prefill_clone_coda(
                    c, tc.prefix_k[ip], tc.prefix_v[ip], tc.prefix_conv[ip], c_cur, pos0, n_tokens, swa));
            }
            final_out_norm = ggml_inkling2_attn_res_mix(
                c, c_cur, w.output_res_query, w.output_norm,
                coda_blocks.empty() ? nullptr : coda_blocks.data(), (int) coda_blocks.size(), w.rms_eps);
        }

        bank = std::move(next_bank);
        bank_out = next_bank_out;
    }

    // Fused in-graph tail-only drafter prefix KV projection (zero extra gallocr / copy / sync!)
    TailDrafterKv tail_kv;
    tail_kv.build(c, gf, w, tc, loop3_taps, pos0, n_tokens);

    ggml_tensor * greedy_t = nullptr;
    if (is_last_chunk) {
        greedy_t = build_prefill_last_greedy(c, gf, w, final_out_norm, n_tokens);
    } else {
        ggml_build_forward_expand(gf, final_out_norm);
    }

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
        if (ga) ggml_gallocr_free(ga);
        ggml_free(c);
        return false;
    }

    ggml_backend_tensor_set(inp_tok, tokens, 0, (size_t) n_tokens * sizeof(int32_t));
    upload_prefill_pos_meta(inp_pos, inp_meta, pos0, n_tokens);
    tail_kv.upload(tc, pos0);

    const bool ok = (ggml_backend_graph_compute(target_backend, gf) == GGML_STATUS_SUCCESS);
    if (ok) {
        if (is_last_chunk && greedy_t) {
            ggml_backend_tensor_get(greedy_t, &out_greedy_tok, 0, sizeof(int32_t));
        }
        tc.prefix_len = pos0 + n_tokens;
        cache.cur_pos = pos0 + n_tokens;
        if (tail_kv.tail_n > 0) cache.dspark_ctx_pos = pos0 + n_tokens;
    }
    ggml_gallocr_free(ga);
    retire_cuda_graph_arena(target_backend, c, nullptr, 0);
    ggml_free(c);
    return ok;
}

// ─── 3-Pass Wavefront 60-Plane Prefill (60 -> 24 MoE Weight Reads / Chunk!) ─
bool inkling2_2dsd_prefill_wavefront(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        const int32_t * tokens,
        int n_tokens,
        int pos0,
        int chunk_size,
        int32_t & out_greedy_tok) {
    if (!w.twodsd.loaded || !cache.tree.active || n_tokens <= 0) return false;
    if (n_tokens <= chunk_size || !w.is_loop || w.n_passes != 3) {
        return inkling2_2dsd_prefill_chunk(target_backend, w, cache, tokens, n_tokens, pos0, true, out_greedy_tok);
    }

    auto & tc = cache.tree;
    const int kv_sz = w.n_head_kv * w.head_dim;
    const int blk_div = std::max(1, w.attn_res_block);
    const int max_blocks_core = (w.core_end / blk_div) + 2;
    const int max_bank = ((w.core_end - w.core_start) / blk_div) + 2;

    struct ChunkInfo { int off; int len; int pos; };
    std::vector<ChunkInfo> chunks;
    for (int off = 0; off < n_tokens; off += chunk_size) {
        const int len = std::min(chunk_size, n_tokens - off);
        chunks.push_back({ off, len, pos0 + off });
    }
    const int M = (int) chunks.size();

    struct ChunkState {
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor * prelude_cur = nullptr;
        ggml_tensor * core_cur    = nullptr;
        ggml_tensor * bank_out    = nullptr;
        ggml_tensor * tap_l2      = nullptr;
        ggml_tensor * core_taps[3] = {};
        std::vector<ggml_tensor *> blocks;
        std::vector<ggml_tensor *> bank;
        int len = 0;
        int n_prelude_blocks = 0;
        int n_blocks = 0;
        int n_bank = 0;
    };
    ChunkState ring[3];

    auto free_slot = [&](int s) {
        if (ring[s].buf) { ggml_backend_buffer_free(ring[s].buf); ring[s].buf = nullptr; }
        if (ring[s].ctx) { ggml_free(ring[s].ctx); ring[s].ctx = nullptr; }
        ring[s].blocks.clear();
        ring[s].bank.clear();
        ring[s].len = 0;
    };
    auto free_ring = [&]() { for (int s = 0; s < 3; ++s) free_slot(s); };
    auto alloc_slot = [&](int s, int len) -> bool {
        if (ring[s].len == len && ring[s].buf) return true;
        free_slot(s);
        auto & cs = ring[s];
        const size_t n_t = (size_t) (max_blocks_core + max_bank + 10);
        struct ggml_init_params gp = { n_t * ggml_tensor_overhead() + 4096, nullptr, true };
        cs.ctx = ggml_init(gp);
        if (!cs.ctx) return false;
        cs.prelude_cur = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.core_cur    = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.bank_out    = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.tap_l2      = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        for (int ti = 0; ti < 3; ++ti) cs.core_taps[ti] = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.blocks.resize(max_blocks_core, nullptr);
        for (int b = 0; b < max_blocks_core; ++b) cs.blocks[b] = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.bank.resize(max_bank, nullptr);
        for (int b = 0; b < max_bank; ++b) cs.bank[b] = ggml_new_tensor_2d(cs.ctx, GGML_TYPE_F32, w.n_embd, len);
        cs.buf = ggml_backend_alloc_ctx_tensors(cs.ctx, target_backend);
        cs.len = len;
        return cs.buf != nullptr;
    };

    // Wavefront schedule: step = 0 .. M + 1
    for (int step = 0; step <= M + 1; ++step) {
        // ── Stage 1: Prelude (L0..5, plane 0) for chunk `step` ──────────
        if (step < M) {
            const auto & ci = chunks[step];
            const int s_slot = step % 3;
            if (!alloc_slot(s_slot, ci.len)) { free_ring(); return false; }
            auto & cs = ring[s_slot];

            const size_t max_nodes = 4096;
            struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + (4 << 20), nullptr, true };
            ggml_context * c = ggml_init(gp);
            if (!c) { free_ring(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(c, max_nodes, false);

            ggml_tensor * inp_tok  = ggml_new_tensor_1d(c, GGML_TYPE_I32, ci.len);
            ggml_tensor * inp_pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, ci.len);
            ggml_tensor * inp_meta = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4);
            ggml_set_input(inp_tok);
            ggml_set_input(inp_pos);
            ggml_set_input(inp_meta);
            const Inkling2StepCtx step{ { c, gf }, { inp_pos, /*write_pos=*/nullptr, inp_meta }, 0,
                                        Inkling2StepMode{ ci.len } };

            ggml_tensor * cur = rms_norm_w(c, ggml_get_rows(c, w.tok_embd, inp_tok), w.tok_norm, w.rms_eps);
            std::vector<ggml_tensor *> blocks;
            ggml_tensor * tap_l2 = nullptr;

            for (int ip = 0; ip < w.core_start; ++ip) {
                if (ip == w.twodsd.feature_layers[0]) tap_l2 = cur;
                cur = build_prefill_layer(step, w, tc, ip, cur, blocks, nullptr, nullptr);
            }

            ggml_build_forward_expand(gf, ggml_cpy(c, cur, cs.prelude_cur));
            cs.n_prelude_blocks = (int) blocks.size();
            for (int b = 0; b < cs.n_prelude_blocks; ++b) {
                ggml_build_forward_expand(gf, ggml_cpy(c, blocks[b], cs.blocks[b]));
            }
            if (tap_l2) {
                ggml_build_forward_expand(gf, ggml_cpy(c, tap_l2, cs.tap_l2));
            }

            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
            if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
                if (ga) ggml_gallocr_free(ga);
                ggml_free(c);
                free_ring();
                return false;
            }
            ggml_backend_tensor_set(inp_tok, tokens + ci.off, 0, (size_t) ci.len * sizeof(int32_t));
            upload_prefill_pos_meta(inp_pos, inp_meta, ci.pos, ci.len);
            const bool ok = (ggml_backend_graph_compute(target_backend, gf) == GGML_STATUS_SUCCESS);
            ggml_gallocr_free(ga);
            retire_cuda_graph_arena(target_backend, c, nullptr, 0);
            ggml_free(c);
            if (!ok) { free_ring(); return false; }
        }

        // Active wavefront streams at `step`: (pass=2, cidx=step-2), (pass=1, cidx=step-1), (pass=0, cidx=step)
        struct StreamDesc { int chunk_idx; int ring_slot; int pass; int len; int pos; int tok_off; };
        std::vector<StreamDesc> streams;
        int T_tot = 0;
        for (int pass = 2; pass >= 0; --pass) {
            const int cidx = step - pass;
            if (cidx >= 0 && cidx < M) {
                streams.push_back({ cidx, cidx % 3, pass, chunks[cidx].len, chunks[cidx].pos, T_tot });
                T_tot += chunks[cidx].len;
            }
        }
        if (streams.empty()) continue;
        const int n_s = (int) streams.size();

        // ── Stage 2: Fused 3-Pass Loop Core (L6..17 ONCE for up to 3 chunks!) ──
        {
            const size_t max_nodes = 16384;
            struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + (16 << 20), nullptr, true };
            ggml_context * c = ggml_init(gp);
            if (!c) { free_ring(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(c, max_nodes, false);

            ggml_tensor * s_pos[3]      = {};
            ggml_tensor * s_meta[3]     = {};
            ggml_tensor * s_cur[3]      = {};
            ggml_tensor * s_bank_out[3] = {};
            std::vector<ggml_tensor *> s_blocks[3];
            std::vector<ggml_tensor *> s_bank[3];
            std::vector<Inkling2StepCtx> s_step; // one step per stream: its chunk at its pass
            s_step.reserve((size_t) n_s);

            for (int si = 0; si < n_s; ++si) {
                const auto & sd = streams[si];
                const auto & cs = ring[sd.ring_slot];
                s_pos[si]  = ggml_new_tensor_1d(c, GGML_TYPE_I32, sd.len);
                s_meta[si] = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4);
                ggml_set_input(s_pos[si]);
                ggml_set_input(s_meta[si]);
                s_step.push_back({ { c, gf }, { s_pos[si], /*write_pos=*/nullptr, s_meta[si] }, sd.pass,
                                   Inkling2StepMode{ sd.len } });

                s_cur[si] = cs.prelude_cur;
                for (int b = 0; b < cs.n_prelude_blocks; ++b) s_blocks[si].push_back(cs.blocks[b]);
                if (sd.pass > 0) {
                    s_bank_out[si] = cs.bank_out;
                    for (int b = 0; b < cs.n_bank; ++b) s_bank[si].push_back(cs.bank[b]);
                }
            }

            auto concat_s = [&](ggml_tensor * arr[3]) -> ggml_tensor * {
                ggml_tensor * r = arr[0];
                for (int si = 1; si < n_s; ++si) r = ggml_concat(c, r, arr[si], 1);
                return r;
            };
            auto slice_s = [&](ggml_tensor * big, int si) -> ggml_tensor * {
                if (!big || n_s == 1) return big;
                return ggml_view_2d(c, big, big->ne[0], streams[si].len, big->nb[1], (size_t) streams[si].tok_off * big->nb[1]);
            };

            ggml_tensor * s_core_taps[3][3] = {};
            for (int ip = w.core_start; ip < w.core_end; ++ip) {
                const auto & L = w.layers[ip];

                ggml_tensor * inpSA[3] = {};
                ggml_tensor * in_q[3] = {}, * in_k[3] = {}, * in_v[3] = {};
                ggml_tensor * msgs[3] = {};

                for (int si = 0; si < n_s; ++si) {
                    const auto & sd = streams[si];
                    if (sd.pass == 2) {
                        for (int ti = 0; ti < 3; ++ti) {
                            if (ip == w.twodsd.feature_layers[1 + ti]) s_core_taps[si][ti] = s_cur[si];
                        }
                    }
                    inpSA[si] = s_cur[si];
                    AttnInputs ai = build_attn_qkv_inputs(
                        s_step[si], w, ip, s_cur[si], s_blocks[si],
                        (sd.pass > 0) ? &s_bank[si] : nullptr, (sd.pass > 0) ? s_bank_out[si] : nullptr);
                    in_q[si] = ai.qkv[0];
                    in_k[si] = ai.qkv[1];
                    in_v[si] = ai.qkv[2];
                    msgs[si] = ai.messages;
                }

                // ONE FUSED Q/Gate/R/Sink, K, V GEMM ACROSS ALL 3 LOOP PASSES!
                ggml_tensor * cat_qkv[3] = { concat_s(in_q), concat_s(in_k), concat_s(in_v) };
                AttnProj ap_all(c, w, L, cat_qkv, /*same_qkv=*/false);

                ggml_tensor * ao_s[3] = {};
                for (int si = 0; si < n_s; ++si) {
                    const auto & sd = streams[si];
                    ggml_tensor * k_p = plane_view_kv(c, tc.prefix_k[ip], sd.pass);
                    ggml_tensor * v_p = plane_view_kv(c, tc.prefix_v[ip], sd.pass);
                    ggml_tensor * st  = plane_view_conv(c, tc.prefix_conv[ip], sd.pass);
                    const AttnProj ap_s = (n_s == 1) ? ap_all
                        : ap_all.tokens(c, sd.tok_off, sd.len);
                    ao_s[si] = build_prefill_attn_core(s_step[si], w, L, ap_s, k_p, v_p, st);
                }

                // ONE FUSED O-PROJ GEMM ACROSS ALL 3 LOOP PASSES!
                ggml_tensor * wo_all = ggml_mul_mat(c, L.wo, concat_s(ao_s));

                ggml_tensor * ffn_inp[3]  = {};
                ggml_tensor * ffn_in_s[3] = {};
                for (int si = 0; si < n_s; ++si) {
                    const auto & sd = streams[si];
                    ggml_tensor * st = plane_view_conv(c, tc.prefix_conv[ip], sd.pass);
                    ggml_tensor * x  = nullptr;
                    if (ip % w.attn_res_block == 0) {
                        x = ggml_inkling2_sconv(c, slice_s(wo_all, si), L.attn_post_conv, st, st, nullptr, 2 * kv_sz, 0, 1);
                        s_blocks[si].push_back(inpSA[si]);
                    } else {
                        x = ggml_inkling2_sconv_add(c, slice_s(wo_all, si), L.attn_post_conv, st, st, nullptr, inpSA[si], 2 * kv_sz, 0, 1);
                    }
                    ffn_inp[si]  = x;
                    ffn_in_s[si] = build_ffn_input(s_step[si], w, ip, x, s_blocks[si], msgs[si]);
                }

                // ONE FUSED ROUTER + 128-EXPERT MoE PASS ACROSS ALL 3 LOOP PASSES!
                ggml_tensor * moe_all = build_prefill_moe(c, w, L, concat_s(ffn_in_s), T_tot);

                for (int si = 0; si < n_s; ++si) {
                    const auto & sd = streams[si];
                    ggml_tensor * st = plane_view_conv(c, tc.prefix_conv[ip], sd.pass);
                    s_cur[si] = ggml_inkling2_sconv_add(
                        c, slice_s(moe_all, si), L.ffn_post_conv, st, st, nullptr, ffn_inp[si], 2 * kv_sz + w.n_embd, 0, 1);
                }
            }

            // Persist each stream's end-of-pass state for immediate Coda (Stage 3) and next Core pass
            for (int si = 0; si < n_s; ++si) {
                const auto & sd = streams[si];
                auto & cs = ring[sd.ring_slot];
                ggml_build_forward_expand(gf, ggml_cpy(c, s_cur[si], cs.core_cur));
                cs.n_blocks = (int) s_blocks[si].size();
                for (int b = cs.n_prelude_blocks; b < cs.n_blocks; ++b) {
                    ggml_build_forward_expand(gf, ggml_cpy(c, s_blocks[si][b], cs.blocks[b]));
                }
                if (sd.pass < 2) {
                    ggml_build_forward_expand(gf, ggml_cpy(c, s_cur[si], cs.bank_out));
                    cs.n_bank = std::max(0, cs.n_blocks - cs.n_prelude_blocks - 1);
                    for (int b = 0; b < cs.n_bank; ++b) {
                        ggml_build_forward_expand(gf, ggml_cpy(c, s_blocks[si][cs.n_prelude_blocks + 1 + b], cs.bank[b]));
                    }
                } else {
                    for (int ti = 0; ti < 3; ++ti) {
                        if (s_core_taps[si][ti]) {
                            ggml_build_forward_expand(gf, ggml_cpy(c, s_core_taps[si][ti], cs.core_taps[ti]));
                        }
                    }
                }
            }

            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
            if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
                if (ga) ggml_gallocr_free(ga);
                ggml_free(c);
                free_ring();
                return false;
            }
            for (int si = 0; si < n_s; ++si) {
                upload_prefill_pos_meta(s_pos[si], s_meta[si], streams[si].pos, streams[si].len);
            }
            const bool ok = (ggml_backend_graph_compute(target_backend, gf) == GGML_STATUS_SUCCESS);
            ggml_gallocr_free(ga);
            retire_cuda_graph_arena(target_backend, c, nullptr, 0);
            ggml_free(c);
            if (!ok) { free_ring(); return false; }
        }

        // ── Stage 3: Depth-3 Coda (L18..23) + Plane Clone + Tail Drafter KV Commit ──
        // Runs ONLY depth-3 (pass == 2, exact AR 48-layer cost!) and clones depth-3 prefix KV/conv -> planes 0 & 1.
        const StreamDesc * pass2_sd = nullptr;
        for (const auto & sd : streams) {
            if (sd.pass == 2) { pass2_sd = &sd; break; }
        }
        if (pass2_sd != nullptr) {
            const auto & sd2 = *pass2_sd;
            const auto & cs2 = ring[sd2.ring_slot];
            const bool is_last_pass2 = (sd2.chunk_idx == M - 1);

            const size_t max_nodes = 8192;
            struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + (8 << 20), nullptr, true };
            ggml_context * c = ggml_init(gp);
            if (!c) { free_ring(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(c, max_nodes, false);

            ggml_tensor * c_pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, sd2.len);
            ggml_tensor * c_meta = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4);
            ggml_set_input(c_pos);
            ggml_set_input(c_meta);
            const Inkling2StepCtx step{ { c, gf }, { c_pos, /*write_pos=*/nullptr, c_meta }, 2,
                                        Inkling2StepMode{ sd2.len } };

            ggml_tensor * c_cur = cs2.core_cur;
            std::vector<ggml_tensor *> c_blocks(cs2.blocks.begin(), cs2.blocks.begin() + cs2.n_blocks);
            ggml_tensor * tap_l22 = nullptr;

            for (int ip = w.core_end; ip < w.n_layer_phys; ++ip) {
                if (ip == w.twodsd.feature_layers[4]) tap_l22 = c_cur;
                c_cur = build_prefill_layer(step, w, tc, ip, c_cur, c_blocks, nullptr, nullptr);
                const int swa = w.layers[ip].is_swa ? w.swa_window : 0;
                ggml_build_forward_expand(gf, inkling2_ops::tree_prefill_clone_coda(
                    c, tc.prefix_k[ip], tc.prefix_v[ip], tc.prefix_conv[ip], c_cur, sd2.pos, sd2.len, swa));
            }
            ggml_build_forward_expand(gf, c_cur);

            ggml_tensor * taps[5] = { cs2.tap_l2, cs2.core_taps[0], cs2.core_taps[1], cs2.core_taps[2], tap_l22 };
            TailDrafterKv tail_kv;
            tail_kv.build(c, gf, w, tc, taps, sd2.pos, sd2.len);

            ggml_tensor * greedy_t = nullptr;
            if (is_last_pass2) {
                ggml_tensor * final_out_norm = ggml_inkling2_attn_res_mix(
                    c, c_cur, w.output_res_query, w.output_norm,
                    c_blocks.empty() ? nullptr : c_blocks.data(), (int) c_blocks.size(), w.rms_eps);
                greedy_t = build_prefill_last_greedy(c, gf, w, final_out_norm, sd2.len);
            }

            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
            if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
                if (ga) ggml_gallocr_free(ga);
                ggml_free(c);
                free_ring();
                return false;
            }
            upload_prefill_pos_meta(c_pos, c_meta, sd2.pos, sd2.len);
            tail_kv.upload(tc, sd2.pos);

            const bool ok = (ggml_backend_graph_compute(target_backend, gf) == GGML_STATUS_SUCCESS);
            if (ok) {
                if (tail_kv.tail_n > 0) cache.dspark_ctx_pos = sd2.pos + sd2.len;
                if (is_last_pass2 && greedy_t) {
                    ggml_backend_tensor_get(greedy_t, &out_greedy_tok, 0, sizeof(int32_t));
                }
            }
            ggml_gallocr_free(ga);
            retire_cuda_graph_arena(target_backend, c, nullptr, 0);
            ggml_free(c);
            if (!ok) { free_ring(); return false; }
        }
    }

    tc.prefix_len = pos0 + n_tokens;
    cache.cur_pos = pos0 + n_tokens;
    free_ring();
    return true;
}

// ─── Advance Active Tree Nodes by +1 Loop ───────────────────────────────
bool inkling2_2dsd_advance_nodes(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        const std::vector<Inkling2TwoDSDNodeDesc> & nodes,
        uint32_t readout_mask,
        bool allow_split,
        std::vector<int> & out_readout_rows,
        std::vector<int32_t> & out_readout_argmax) {
    out_readout_rows.clear();
    out_readout_argmax.clear();
    if (!cache.tree.active || nodes.empty()) return false;
    auto & tc = cache.tree;

    // 1. Prelude for fresh nodes (depth == 0)
    std::vector<const Inkling2TwoDSDNodeDesc *> fresh_rows;
    std::vector<int> fresh_planes, fresh_flags;
    for (const auto & nd : nodes) {
        if (nd.depth == 0) {
            fresh_rows.push_back(&nd);
            fresh_planes.push_back(0);
            fresh_flags.push_back(0);
        }
    }
    if (!fresh_rows.empty()) {
        auto st = stage_phase_rows(fresh_rows, fresh_planes, fresh_flags, tc.max_nodes, tc.prefix_len);
        if (!run_phase(target_backend, w, cache, /*phase_id=*/0, st, /*has_later=*/false, allow_split)) {
            return false;
        }
    }

    // 2. Fused Multi-Pass Core for ALL active nodes (passes 0, 1, 2 together!)
    std::vector<const Inkling2TwoDSDNodeDesc *> all_rows;
    std::vector<int> all_planes, all_flags;
    all_rows.reserve(nodes.size());
    all_planes.reserve(nodes.size());
    all_flags.reserve(nodes.size());
    bool any_later = false;
    for (const auto & nd : nodes) {
        all_rows.push_back(&nd);
        all_planes.push_back(nd.depth); // pass 0, 1, or 2
        const int flg = (nd.depth > 0) ? kInkling2TwoDSDFlagsLater : 0;
        if (nd.depth > 0) any_later = true;
        all_flags.push_back(flg);
    }
    {
        auto st = stage_phase_rows(all_rows, all_planes, all_flags, tc.max_nodes, tc.prefix_len);
        if (!run_phase(target_backend, w, cache, /*phase_id=*/1, st, any_later, allow_split)) {
            return false;
        }
    }

    // 3. Fused Multi-Depth Coda for nodes reaching a readout depth (depth + 1 in readout_mask)
    std::vector<const Inkling2TwoDSDNodeDesc *> read_rows;
    std::vector<int> read_planes, read_flags;
    for (int i = 0; i < (int) nodes.size(); ++i) {
        const int new_depth = nodes[i].depth + 1;
        if ((readout_mask & (1u << new_depth)) != 0u) {
            out_readout_rows.push_back(i);
            read_rows.push_back(&nodes[i]);
            read_planes.push_back(new_depth - 1); // 0, 1, or 2
            read_flags.push_back(0);
        }
    }
    if (!read_rows.empty()) {
        auto st = stage_phase_rows(read_rows, read_planes, read_flags, tc.max_nodes, tc.prefix_len);
        std::vector<int32_t> greedy_padded;
        if (!run_phase(target_backend, w, cache, /*phase_id=*/2, st, /*has_later=*/false, allow_split, &greedy_padded)) {
            return false;
        }
        out_readout_argmax.assign(greedy_padded.begin(), greedy_padded.begin() + (ptrdiff_t) read_rows.size());
    }
    return true;
}

// ─── Commit Verified Path from Tree -> 60-Plane Prefix & 5-Layer Drafter KV ──
bool inkling2_2dsd_commit_nodes(
        ggml_backend_t target_backend,
        const Inkling2Weights & w,
        Inkling2Cache & cache,
        const int * commit_slots,
        int n_commit) {
    if (!cache.tree.active || !commit_slots || n_commit <= 0) return false;
    if (n_commit > kInkling2TwoDSDMaxCommit) {
        for (int off = 0; off < n_commit; off += kInkling2TwoDSDMaxCommit) {
            const int m = std::min(kInkling2TwoDSDMaxCommit, n_commit - off);
            if (!inkling2_2dsd_commit_nodes(target_backend, w, cache, commit_slots + off, m)) return false;
        }
        return true;
    }

    auto & tc = cache.tree;
    auto & cg = tc.commit_graph;
    if (!cg.built) {
        const size_t max_nodes = (size_t) w.n_layer_phys * 16 + 64;
        struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + 65536, nullptr, true };
        ggml_context * c = cg.arena.emplace(target_backend, gp).ctx();
        cg.gf  = ggml_new_graph_custom(c, max_nodes, false);
        cg.slots = ggml_new_tensor_1d(c, GGML_TYPE_I32, kInkling2TwoDSDMaxCommit);
        cg.meta  = ggml_new_tensor_1d(c, GGML_TYPE_I32, 2);
        ggml_set_input(cg.slots);
        ggml_set_input(cg.meta);

        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int swa = w.layers[ip].is_swa ? w.swa_window : 0;
            ggml_tensor * op = inkling2_ops::tree_commit(
                c, tc.prefix_k[ip], tc.prefix_v[ip], tc.tree_k[ip], tc.tree_v[ip],
                tc.prefix_conv[ip], tc.tree_conv[ip], cg.slots, cg.meta, swa);
            ggml_build_forward_expand(cg.gf, op);
        }
        ggml_gallocr_t ga = cg.arena->adopt_alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend)));
        if (!ga || !ggml_gallocr_alloc_graph(ga, cg.gf)) {
            cg.arena.reset();
            cg.gf = nullptr;
            return false;
        }
        cg.built = true;
    }

    int32_t slots_pad[kInkling2TwoDSDMaxCommit] = {};
    for (int i = 0; i < n_commit; ++i) slots_pad[i] = commit_slots[i];
    int32_t meta[2] = { tc.prefix_len, n_commit };
    ggml_backend_tensor_set(cg.slots, slots_pad, 0, sizeof(slots_pad));
    ggml_backend_tensor_set(cg.meta,  meta,      0, sizeof(meta));

    if (ggml_backend_graph_compute_async(target_backend, cg.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    if (!inkling2_2dsd_commit_prefix_kv_from_slots(target_backend, w, cache, commit_slots, n_commit, tc.prefix_len)) {
        return false;
    }

    tc.prefix_len += n_commit;
    cache.cur_pos  = tc.prefix_len;
    return true;
}

} // namespace luce::common
