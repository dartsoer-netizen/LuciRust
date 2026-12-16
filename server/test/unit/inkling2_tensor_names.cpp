// SPDX-License-Identifier: Apache-2.0

#include "inkling2_tensor_names.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace luce::common;

namespace luce_test::inkling2_fp {

namespace {

constexpr const char * kDerivedSuffixes[] = {
    " (view)", " (reshaped)", " (permuted)", " (transposed)", " (cont)", " (copy)",
};

bool is_ggml_index_name(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() <= n || s.compare(0, n, prefix) != 0) return false;
    for (size_t i = n; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

// Sets `name` on `t` unless it already has a real (non-auto) name.
void put(ggml_tensor * t, const std::string & name) {
    if (t && is_auto_tensor_name(t->name)) ggml_set_name(t, name.c_str());
}

std::string idx(const char * base, size_t i) { return std::string(base) + "." + std::to_string(i); }

std::string blk(const char * group, size_t i, const char * field) {
    return std::string(group) + "." + std::to_string(i) + "." + field;
}

void put_all(const std::vector<ggml_tensor *> & v, const char * base) {
    for (size_t i = 0; i < v.size(); ++i) put(v[i], idx(base, i));
}

constexpr const char * kCtrl[Inkling2LoopLayer::CTRL_COUNT] = { "q", "k", "v", "ffn" };

void name_layer(Inkling2Layer & L, size_t i) {
#define LUCE_NAME_FIELD(f) put(L.f, blk("blk", i, #f))
    LUCE_NAME_FIELD(attn_norm);
    LUCE_NAME_FIELD(attn_q_inp_norm);
    LUCE_NAME_FIELD(attn_k_inp_norm);
    LUCE_NAME_FIELD(attn_v_inp_norm);
    LUCE_NAME_FIELD(attn_qkv_norm);
    LUCE_NAME_FIELD(wq);
    LUCE_NAME_FIELD(wk);
    LUCE_NAME_FIELD(wv);
    LUCE_NAME_FIELD(wqkv_gate);
    LUCE_NAME_FIELD(attn_rel);
    LUCE_NAME_FIELD(attn_sink_proj);
    LUCE_NAME_FIELD(wo);
    LUCE_NAME_FIELD(attn_k_conv_proj);
    LUCE_NAME_FIELD(attn_v_conv_proj);
    LUCE_NAME_FIELD(wqgrs);
    LUCE_NAME_FIELD(wqkvgrs);
    LUCE_NAME_FIELD(wk_dyn);
    LUCE_NAME_FIELD(wv_dyn);
    LUCE_NAME_FIELD(attn_q_clip);
    LUCE_NAME_FIELD(attn_rel_clip);
    LUCE_NAME_FIELD(attn_rel_bias);
    LUCE_NAME_FIELD(attn_k_conv);
    LUCE_NAME_FIELD(attn_v_conv);
    LUCE_NAME_FIELD(attn_post_conv);
    LUCE_NAME_FIELD(ffn_post_conv);
    LUCE_NAME_FIELD(attn_res_query);
    LUCE_NAME_FIELD(ffn_res_query);
    LUCE_NAME_FIELD(ffn_norm);
    LUCE_NAME_FIELD(ffn_gate_inp);
    LUCE_NAME_FIELD(ffn_gate_inp_q8);
    LUCE_NAME_FIELD(ffn_exp_probs_b);
    LUCE_NAME_FIELD(ffn_gate_up_exps);
    LUCE_NAME_FIELD(ffn_down_exps);
    LUCE_NAME_FIELD(exp_gate_up_tail);
    LUCE_NAME_FIELD(exp_down_tail);
#undef LUCE_NAME_FIELD
}

void name_loop_layer(Inkling2LoopLayer & L, size_t i) {
    put(L.msg_query, blk("loop", i, "msg_query"));
    for (int c = 0; c < Inkling2LoopLayer::CTRL_COUNT; ++c) {
        const std::string sfx = std::string(".") + kCtrl[c];
        put(L.ctrl_down[c], blk("loop", i, "ctrl_down") + sfx);
        put(L.ctrl_gain[c], blk("loop", i, "ctrl_gain") + sfx);
        put(L.ctrl_forget[c], blk("loop", i, "ctrl_forget") + sfx);
        put(L.ctrl_down_f16[c], blk("loop", i, "ctrl_down_f16") + sfx);
        put(L.ctrl_gf[c], blk("loop", i, "ctrl_gf") + sfx);
    }
    put(L.ctrl_down_qkv, blk("loop", i, "ctrl_down_qkv"));
    put(L.ctrl_gf_qkv, blk("loop", i, "ctrl_gf_qkv"));
}

void name_dspark(Inkling2DSparkWeights & d) {
    for (size_t i = 0; i < 4; ++i) put(d.fuse_alpha[i], idx("dspark.fuse_alpha", i));
    put(d.mask_embed, "dspark.mask_embed");
    put(d.norm, "dspark.norm");
    for (size_t i = 0; i < d.layers.size(); ++i) {
        auto & L = d.layers[i];
#define LUCE_NAME_FIELD(f) put(L.f, blk("dspark.blk", i, #f))
        LUCE_NAME_FIELD(dflare_norm);
        LUCE_NAME_FIELD(inp_norm);
        LUCE_NAME_FIELD(post_norm);
        LUCE_NAME_FIELD(q_norm);
        LUCE_NAME_FIELD(k_norm);
        LUCE_NAME_FIELD(k_norm_ctx);
        LUCE_NAME_FIELD(wqkv);
        LUCE_NAME_FIELD(wkv_ctx);
        LUCE_NAME_FIELD(wo);
        LUCE_NAME_FIELD(w_gate_up);
        LUCE_NAME_FIELD(w_down);
#undef LUCE_NAME_FIELD
    }
    put(d.markov_dflare_norm, "dspark.markov_dflare_norm");
    put(d.markov_w1, "dspark.markov_w1");
    put(d.rnn_proj_ctx, "dspark.rnn_proj_ctx");
    put(d.rnn_proj_step, "dspark.rnn_proj_step");
    put(d.rnn_bias, "dspark.rnn_bias");
    put(d.fold_weight, "dspark.fold_weight");
    put(d.fold_bias, "dspark.fold_bias");
    put(d.lm_head_q4, "dspark.lm_head_q4");
}

void name_twodsd(Inkling2TwoDSDWeights & d) {
    put(d.fc, "2dsd.fc");
    put(d.hidden_norm, "2dsd.hidden_norm");
    put(d.norm, "2dsd.norm");
    put(d.mask_embed, "2dsd.mask_embed");
    for (size_t i = 0; i < d.layers.size(); ++i) {
        auto & L = d.layers[i];
#define LUCE_NAME_FIELD(f) put(L.f, blk("2dsd.blk", i, #f))
        LUCE_NAME_FIELD(inp_norm);
        LUCE_NAME_FIELD(post_norm);
        LUCE_NAME_FIELD(q_norm);
        LUCE_NAME_FIELD(k_norm);
        LUCE_NAME_FIELD(wqkv);
        LUCE_NAME_FIELD(wo);
        LUCE_NAME_FIELD(w_gate_up);
        LUCE_NAME_FIELD(w_down);
#undef LUCE_NAME_FIELD
    }
    put(d.markov_w1, "2dsd.markov_w1");
    put(d.markov_w2, "2dsd.markov_w2");
    put(d.conf_w, "2dsd.conf_w");
    put(d.conf_b, "2dsd.conf_b");
    put(d.lm_head_q4, "2dsd.lm_head_q4");
}

void name_tree(Inkling2TreeCache & t) {
    put_all(t.prefix_k, "tree.prefix_k");
    put_all(t.prefix_v, "tree.prefix_v");
    put_all(t.tree_k, "tree.tree_k");
    put_all(t.tree_v, "tree.tree_v");
    put_all(t.prefix_conv, "tree.prefix_conv");
    put_all(t.tree_conv, "tree.tree_conv");
    put_all(t.pre_blocks, "tree.pre_blocks");
    put(t.pre_partial, "tree.pre_partial");
    put(t.pre_tap, "tree.pre_tap");
    put_all(t.core_blocks, "tree.core_blocks");
    put(t.core_partial, "tree.core_partial");
    for (size_t i = 0; i < t.core_taps.size(); ++i) put(t.core_taps[i], idx("tree.core_taps", i));
    put(t.node_features, "tree.node_features");
    put_all(t.draft_k, "tree.draft_k");
    put_all(t.draft_v, "tree.draft_v");
}

struct NamedCtx {
    const char *   name;
    ggml_context * ctx;
};

} // namespace

bool is_auto_tensor_name(const std::string & name) {
    std::string s = name;
    for (bool stripped = true; stripped;) {
        stripped = false;
        for (const char * sfx : kDerivedSuffixes) {
            const size_t n = std::strlen(sfx);
            if (s.size() >= n && s.compare(s.size() - n, n, sfx) == 0) {
                s.resize(s.size() - n);
                stripped = true;
            }
        }
    }
    return s.empty() || is_ggml_index_name(s, "leaf_") || is_ggml_index_name(s, "node_");
}

void name_inkling2_tensors(Inkling2Weights & w, Inkling2Cache & cache) {
    put(w.split_hot_lut, "split_hot_lut");
    put(w.split_cold_lut, "split_cold_lut");
    put(w.output_tail, "output_tail");
    put(w.tok_embd, "tok_embd");
    put(w.tok_norm, "tok_norm");
    put(w.output, "output");
    put(w.output_norm, "output_norm");
    put(w.output_res_query, "output_res_query");
    for (size_t i = 0; i < w.layers.size(); ++i) name_layer(w.layers[i], i);
    for (size_t i = 0; i < w.loop_layers.size(); ++i) name_loop_layer(w.loop_layers[i], i);
    name_dspark(w.dspark);
    name_twodsd(w.twodsd);

    put_all(cache.k_cache, "cache.k");
    put_all(cache.v_cache, "cache.v");
    put_all(cache.remote_k, "cache.remote_k");
    put_all(cache.remote_v, "cache.remote_v");
    put_all(cache.conv_state, "cache.conv");
    put_all(cache.conv_ring, "cache.conv_ring");
    put_all(cache.dspark_k, "cache.dspark_k");
    put_all(cache.dspark_v, "cache.dspark_v");
    put(cache.last_taps_dev, "cache.last_taps");
    name_tree(cache.tree);
}

std::vector<std::string> unnamed_inkling2_tensors(const Inkling2Weights & w, const Inkling2Cache & cache) {
    const NamedCtx ctxs[] = {
        { "weights", w.ctx },
        { "weights.derived", w.derived_ctx },
        { "weights.expert", w.expert_ctx },
        { "dspark", w.dspark.ctx },
        { "2dsd", w.twodsd.ctx },
        { "cache", cache.ctx },
        { "cache.remote", cache.remote_ctx },
        { "cache.dspark_kv", cache.dspark_kv_ctx },
        { "cache.tree_alias", cache.tree.alias_ctx },
    };
    std::vector<std::string> out;
    for (const auto & nc : ctxs) {
        if (!nc.ctx) continue;
        int i = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(nc.ctx); t; t = ggml_get_next_tensor(nc.ctx, t), ++i) {
            if (!is_auto_tensor_name(t->name)) continue;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s#%d %s %lld,%lld,%lld,%lld \"%s\"", nc.name, i,
                          ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                          (long long) t->ne[2], (long long) t->ne[3], t->name);
            out.emplace_back(buf);
        }
    }
    return out;
}

} // namespace luce_test::inkling2_fp
