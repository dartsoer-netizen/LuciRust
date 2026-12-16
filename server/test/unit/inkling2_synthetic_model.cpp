// SPDX-License-Identifier: Apache-2.0

#include "inkling2_synthetic_model.h"

#include "ggml.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace luce_test::inkling2_fp {
namespace {

using D = SyntheticDims;

// Physical layers with global attention; the rest are SWA. Prelude, each core
// block and the coda end on a global layer, which gives 8 global cache slots
// over the 48 effective layers, as in the real model.
bool is_global_layer(int il) { return il == 5 || il == 11 || il == 17 || il == 23; }

// ── GGUF ────────────────────────────────────────────────────────────────────

struct GgmlContextFree {
    void operator()(ggml_context * c) const { ggml_free(c); }
};
struct GgufContextFree {
    void operator()(gguf_context * g) const { gguf_free(g); }
};

struct GgufWriter {
    std::unique_ptr<ggml_context, GgmlContextFree> ctx;
    std::unique_ptr<gguf_context, GgufContextFree> gguf;

    GgufWriter() {
        ggml_init_params p = { (size_t) 64 << 20, nullptr, false };
        ctx.reset(ggml_init(p));
        gguf.reset(gguf_init_empty());
    }

    void add(const std::string & name, ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
        ggml_tensor * t = (ne2 > 1) ? ggml_new_tensor_3d(ctx.get(), type, ne0, ne1, ne2)
                        : (ne1 > 1) ? ggml_new_tensor_2d(ctx.get(), type, ne0, ne1)
                                    : ggml_new_tensor_1d(ctx.get(), type, ne0);
        std::memset(t->data, 0, ggml_nbytes(t));
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(gguf.get(), t);
    }
};

bool write_target_gguf(const std::string & path, Inkling2Variant variant, std::string & error) {
    GgufWriter w;
    const std::string arch = "inkling2_loop";
    auto key = [&](const char * suffix) { return arch + "." + suffix; };
    gguf_context * g = w.gguf.get(); // owned by w

    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "general.name", "inkling2-synthetic");
    gguf_set_val_u32(g, key("block_count").c_str(), D::n_layer_phys);
    gguf_set_val_u32(g, key("context_length").c_str(), 262144);
    gguf_set_val_u32(g, key("embedding_length").c_str(), D::n_embd);
    gguf_set_val_u32(g, key("attention.head_count").c_str(), D::n_head);
    gguf_set_val_u32(g, key("attention.head_count_kv").c_str(), D::n_head_kv);
    gguf_set_val_u32(g, key("attention.key_length").c_str(), D::head_dim);
    gguf_set_val_u32(g, key("expert_feed_forward_length").c_str(), D::n_ff_exp);
    gguf_set_val_u32(g, key("expert_count").c_str(), D::n_expert);
    gguf_set_val_u32(g, key("expert_used_count").c_str(), D::n_expert_used);
    gguf_set_val_u32(g, key("vocab_size").c_str(), D::vocab_padded);
    gguf_set_val_u32(g, key("vocab_size_unpadded").c_str(), D::vocab_unpadded);
    gguf_set_val_u32(g, key("attention.sliding_window").c_str(), 1024);
    gguf_set_val_u32(g, key("attention.relative_length").c_str(), D::d_rel);
    gguf_set_val_u32(g, key("attention.relative_extent").c_str(), 1024);
    gguf_set_val_u32(g, key("shortconv.l_cache").c_str(), D::sconv_kernel);
    gguf_set_val_u32(g, key("attn_res.block_size").c_str(), 6);
    gguf_set_val_u32(g, key("attention.log_scale_floor").c_str(), 8192);
    gguf_set_val_f32(g, key("attention.log_scale_alpha").c_str(), 0.1f);
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(g, key("attention.qk_clip").c_str(), 22.62741661f);
    gguf_set_val_f32(g, key("attention.relative_clip").c_str(), 8.0f);
    gguf_set_val_f32(g, key("activation.situ_beta").c_str(), 4.0f);
    gguf_set_val_f32(g, key("activation.situ_linear_beta").c_str(), 25.0f);
    gguf_set_val_f32(g, key("expert_weights_scale").c_str(), 8.0f);
    gguf_set_val_f32(g, key("final_logit_softcapping").c_str(), 30.0f);
    gguf_set_val_u32(g, key("loop.start").c_str(), D::core_start);
    gguf_set_val_u32(g, key("loop.end").c_str(), D::core_end);
    gguf_set_val_u32(g, key("loop.count").c_str(), D::n_passes);
    gguf_set_val_u32(g, key("loop.gate_rank").c_str(), D::gate_rank);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", D::vocab_unpadded - 2);
    gguf_set_val_u32(g, "tokenizer.ggml.eot_token_id", D::vocab_unpadded - 2);

    bool swa_pattern[D::n_layer_phys];
    for (int il = 0; il < D::n_layer_phys; ++il) swa_pattern[il] = !is_global_layer(il);
    gguf_set_arr_data(g, key("attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL,
                      swa_pattern, D::n_layer_phys);

    const int H = D::n_embd, Hq = D::n_head, Hk = D::n_head_kv, Dh = D::head_dim;
    const ggml_type q8 = GGML_TYPE_Q8_0;
    const ggml_type f32 = GGML_TYPE_F32;
    const ggml_type t_exp = GGML_TYPE_IQ4_NL; // as in the official IQ4_NL GGUFs

    // Attention types. Fused: everything Q8_0. Mixed: Q / Gate / R / Sink
    // differ, and K / V differ from their conv projections.
    const bool mixed = (variant == Inkling2Variant::Mixed);
    const ggml_type t_q    = q8;
    const ggml_type t_gate = mixed ? GGML_TYPE_Q4_0 : q8;
    const ggml_type t_rel  = mixed ? GGML_TYPE_F16  : q8;
    const ggml_type t_sink = mixed ? GGML_TYPE_F32  : q8;
    const ggml_type t_conv_proj = mixed ? GGML_TYPE_F16 : q8;

    w.add("token_embd.weight", q8, H, D::vocab_padded);
    w.add("token_embd_norm.weight", f32, H);
    w.add("output.weight", q8, H, D::vocab_padded);
    w.add("output_norm.weight", f32, H);
    w.add("output_res_query.weight", f32, H);

    for (int il = 0; il < D::n_layer_phys; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool global = is_global_layer(il);
        w.add(p + "attn_q.weight", t_q, H, Hq * Dh);
        w.add(p + "attn_k.weight", q8, H, Hk * Dh);
        w.add(p + "attn_v.weight", q8, H, Hk * Dh);
        w.add(p + "attn_output.weight", q8, Hq * Dh, H);
        w.add(p + "attn_gate.weight", t_gate, H, Hq * Dh);
        w.add(p + "attn_q_clip.weight", f32, Dh, Hq);
        w.add(p + "attn_sink_proj.weight", t_sink, H, Hq);
        w.add(p + "attn_rel.weight", t_rel, H, D::d_rel * Hq);
        w.add(p + "attn_rel_bias.weight", f32, D::d_rel, 1024);
        w.add(p + "attn_rel_clip.weight", f32, D::d_rel, Hq);
        w.add(p + "attn_k_conv.weight", f32, D::sconv_kernel, Hk * Dh);
        w.add(p + "attn_v_conv.weight", f32, D::sconv_kernel, Hk * Dh);
        w.add(p + "attn_post_conv.weight", f32, D::sconv_kernel, H);
        w.add(p + "ffn_post_conv.weight", f32, D::sconv_kernel, H);
        if (!global) {
            w.add(p + "attn_norm.weight", f32, H);
        } else {
            w.add(p + "attn_q_inp_norm.weight", f32, H);
            w.add(p + "attn_k_inp_norm.weight", f32, H);
            w.add(p + "attn_v_inp_norm.weight", f32, H);
            w.add(p + "attn_k_conv_proj.weight", t_conv_proj, H, D::sconv_kernel * Hk);
            w.add(p + "attn_v_conv_proj.weight", t_conv_proj, H, D::sconv_kernel * Hk);
        }
        // AttnRes queries: one query for SWA layers, three (Q, K, V) for global ones.
        if (il > 0) w.add(p + "attn_res_query.weight", f32, H, global ? 3 : 1);
        w.add(p + "ffn_res_query.weight", f32, H);
        w.add(p + "ffn_norm.weight", f32, H);
        w.add(p + "ffn_gate_inp.weight", f32, H, D::n_expert);
        w.add(p + "exp_probs_b.bias", f32, D::n_expert);
        w.add(p + "ffn_gate_up_exps.weight", t_exp, H, 2 * D::n_ff_exp, D::n_expert);
        w.add(p + "ffn_down_exps.weight", t_exp, D::n_ff_exp, H, D::n_expert);
    }

    static const char * kCtrl[4] = { "q", "k", "v", "ffn" };
    for (int il = D::core_start; il < D::core_end; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        w.add(p + "loop_msg_query.weight", f32, H, 4);
        for (const char * c : kCtrl) {
            const std::string q = p + "loop_" + c + "_ctrl_";
            w.add(q + "down.weight", f32, 2 * H, D::gate_rank);
            w.add(q + "gain.weight", f32, D::gate_rank, H);
            w.add(q + "forget.weight", f32, D::gate_rank, H);
        }
    }

    if (!gguf_write_to_file(g, path.c_str(), /*only_meta=*/false)) {
        error = "failed to write " + path;
        return false;
    }
    return true;
}

// ── safetensors ─────────────────────────────────────────────────────────────

// Writes zero-filled tensors. Shapes are PyTorch order ([out, in]).
struct SafetensorsWriter {
    struct Entry {
        std::string          dtype;
        std::vector<int64_t> shape;
    };
    std::map<std::string, Entry> entries; // sorted by name, like safetensors itself

    void add(const std::string & name, std::vector<int64_t> shape, const char * dtype = "BF16") {
        entries[name] = Entry{ dtype, std::move(shape) };
    }

    bool write(const std::string & path, std::string & error) const {
        nlohmann::ordered_json hdr = nlohmann::ordered_json::object();
        hdr["__metadata__"] = { { "format", "pt" } };
        size_t off = 0;
        std::vector<size_t> sizes;
        for (const auto & [name, e] : entries) {
            size_t n = (e.dtype == "F32") ? 4 : 2;
            for (int64_t d : e.shape) n *= (size_t) d;
            hdr[name] = { { "dtype", e.dtype }, { "shape", e.shape }, { "data_offsets", { off, off + n } } };
            sizes.push_back(n);
            off += n;
        }
        std::string text = hdr.dump();
        while (text.size() % 8 != 0) text.push_back(' ');
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            error = "failed to open " + path;
            return false;
        }
        const uint64_t hdr_len = text.size();
        f.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
        f.write(text.data(), (std::streamsize) text.size());
        const std::vector<char> zeros((size_t) 1 << 20, 0);
        for (size_t n : sizes) {
            while (n > 0) {
                const size_t k = std::min(n, zeros.size());
                f.write(zeros.data(), (std::streamsize) k);
                n -= k;
            }
        }
        if (!f) {
            error = "failed to write " + path;
            return false;
        }
        return true;
    }
};

// Bundled DSpark speculator, as load_inkling2_dspark_safetensors reads it. The
// loader fixes n_ff = 9216 and markov_rank = 256 and takes the attention widths
// from the target model.
bool write_dspark(const std::string & path, std::string & error) {
    const int64_t H = D::n_embd, Dh = D::head_dim;
    const int64_t q_sz = D::n_head * Dh, kv_sz = D::n_head_kv * Dh;
    const int64_t n_ff = 9216, R = 256, V = D::vocab_padded;
    SafetensorsWriter st;
    st.add("fuse_weight", { 4, 4 }, "F32");
    st.add("mask_embed", { H });
    st.add("norm.weight", { H });
    for (int i = 0; i < 3; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        st.add(p + "dflare_norm.weight", { H });
        st.add(p + "input_layernorm.weight", { H });
        st.add(p + "post_attention_layernorm.weight", { H });
        st.add(p + "self_attn.q_norm.weight", { Dh });
        st.add(p + "self_attn.k_norm.weight", { Dh });
        st.add(p + "self_attn.k_norm_ctx.weight", { Dh });
        st.add(p + "self_attn.q_proj.weight", { q_sz, H });
        st.add(p + "self_attn.k_proj.weight", { kv_sz, H });
        st.add(p + "self_attn.v_proj.weight", { kv_sz, H });
        st.add(p + "self_attn.k_proj_ctx.weight", { kv_sz, H });
        st.add(p + "self_attn.v_proj_ctx.weight", { kv_sz, H });
        st.add(p + "self_attn.o_proj.weight", { H, q_sz });
        st.add(p + "mlp.gate_proj.weight", { n_ff, H });
        st.add(p + "mlp.up_proj.weight", { n_ff, H });
        st.add(p + "mlp.down_proj.weight", { H, n_ff });
    }
    st.add("markov_head.dflare_norm.weight", { H });
    st.add("markov_head.markov_w1.weight", { V, R });
    st.add("markov_head.rnn_proj.weight", { 3 * R, 2 * R + 2 * H });
    st.add("markov_head.rnn_proj.bias", { 3 * R });
    st.add("markov_head.hidden_out.weight", { H, R });
    st.add("markov_head.hidden_out.bias", { H });
    return st.write(path, error);
}

// 2DSD loop-context drafter directory, as load_inkling2_2dsd_drafter reads it.
bool write_twodsd(const std::string & dir, std::string & error) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        error = "failed to create " + dir + ": " + ec.message();
        return false;
    }

    const int64_t H = D::n_embd, Dh = D::head_dim;
    const int64_t q_sz = D::n_head * Dh, kv_sz = D::n_head_kv * Dh;
    const int64_t n_ff = D::twodsd_n_ff, R = 256, V = D::vocab_unpadded, F = 5 * H;

    nlohmann::ordered_json cfg = {
        { "architectures", { "LoopedTFDrafter" } },
        { "num_hidden_layers", 5 },
        { "hidden_size", H },
        { "num_attention_heads", D::n_head },
        { "num_key_value_heads", D::n_head_kv },
        { "head_dim", Dh },
        { "intermediate_size", n_ff },
        { "block_size", 8 },
        { "vocab_size", V },
        { "rope_theta", 1000000.0 },
        { "rms_norm_eps", 1e-6 },
        { "loopedtf_drafter", {
            { "input_format", "loop-context" },
            { "target_loops", D::n_passes },
            { "feature_layers_per_loop", { 2, 7, 12, 17, 22 } },
            { "dspark", { { "markov_head_type", "vanilla" }, { "markov_rank", R } } },
        } },
    };
    {
        std::ofstream f(dir + "/config.json");
        f << cfg.dump(2) << '\n';
        if (!f) {
            error = "failed to write " + dir + "/config.json";
            return false;
        }
    }

    SafetensorsWriter st;
    st.add("fc.weight", { H, F });
    st.add("hidden_norm.weight", { H });
    st.add("norm.weight", { H });
    for (int i = 0; i < 5; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        st.add(p + "input_layernorm.weight", { H });
        st.add(p + "post_attention_layernorm.weight", { H });
        st.add(p + "self_attn.q_norm.weight", { Dh });
        st.add(p + "self_attn.k_norm.weight", { Dh });
        st.add(p + "self_attn.q_proj.weight", { q_sz, H });
        st.add(p + "self_attn.k_proj.weight", { kv_sz, H });
        st.add(p + "self_attn.v_proj.weight", { kv_sz, H });
        st.add(p + "self_attn.o_proj.weight", { H, q_sz });
        st.add(p + "mlp.gate_proj.weight", { n_ff, H });
        st.add(p + "mlp.up_proj.weight", { n_ff, H });
        st.add(p + "mlp.down_proj.weight", { H, n_ff });
    }
    st.add("markov_head.markov_w1.weight", { V, R });
    st.add("markov_head.markov_w2.weight", { V, R });
    st.add("confidence_head.proj.weight", { 1, H + R });
    st.add("confidence_head.proj.bias", { 1 });
    if (!st.write(dir + "/model.safetensors", error)) return false;

    return write_torch_f32_vector_pt(dir + "/mask_embedding.pt", (int) H, error);
}

// ── PyTorch ZIP (.pt) ───────────────────────────────────────────────────────

uint32_t crc32_of(const std::string & data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char ch : data) {
        crc ^= ch;
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void put16(std::string & out, uint16_t v) {
    out.push_back((char) (v & 0xFF));
    out.push_back((char) (v >> 8));
}

void put32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((char) ((v >> (8 * i)) & 0xFF));
}

// Pickle (protocol 2) of torch._utils._rebuild_tensor_v2 for a contiguous
// 1-D FloatStorage tensor of n elements, as torch.save emits it.
std::string torch_tensor_pickle(int n) {
    std::string p;
    auto binunicode = [&](const std::string & s) {
        p.push_back('X');
        put32(p, (uint32_t) s.size());
        p += s;
    };
    auto binint = [&](int v) {
        if (v < 256) {
            p.push_back('K');
            p.push_back((char) v);
        } else {
            p.push_back('M');
            put16(p, (uint16_t) v);
        }
    };
    int memo = 0;
    auto binput = [&]() {
        p.push_back('q');
        p.push_back((char) memo++);
    };
    p += "\x80\x02";
    p += "ctorch._utils\n_rebuild_tensor_v2\n";
    binput();
    p += "((";
    binunicode("storage");
    binput();
    p += "ctorch\nFloatStorage\n";
    binput();
    binunicode("0");
    binput();
    binunicode("cpu");
    binput();
    binint(n);
    p.push_back('t');
    binput();
    p.push_back('Q');   // BINPERSID: the storage record above
    binint(0);          // storage_offset
    binint(n);
    p.push_back('\x85'); // size = (n,)
    binput();
    binint(1);
    p.push_back('\x85'); // stride = (1,)
    binput();
    p.push_back('\x89'); // requires_grad = False
    p += "ccollections\nOrderedDict\n";
    binput();
    p += ")R";           // backward hooks = OrderedDict()
    binput();
    p.push_back('t');
    binput();
    p.push_back('R');
    binput();
    p.push_back('.');
    return p;
}

} // namespace

const char * variant_name(Inkling2Variant v) {
    return v == Inkling2Variant::Fused ? "fused" : "mixed";
}

bool write_torch_f32_vector_pt(const std::string & path, int n, std::string & error) {
    const std::vector<std::pair<std::string, std::string>> files = {
        { "archive/data.pkl", torch_tensor_pickle(n) },
        { "archive/data/0", std::string((size_t) n * sizeof(float), '\0') },
        { "archive/version", "3\n" },
    };
    std::string zip;
    std::string cdir;
    for (const auto & [name, data] : files) {
        const uint32_t crc = crc32_of(data);
        const uint32_t lfh_off = (uint32_t) zip.size();
        put32(zip, 0x04034b50u);
        put16(zip, 20);            // version needed
        put16(zip, 0);             // flags
        put16(zip, 0);             // method: stored
        put16(zip, 0);             // time
        put16(zip, 0x21);          // date (1980-01-01)
        put32(zip, crc);
        put32(zip, (uint32_t) data.size());
        put32(zip, (uint32_t) data.size());
        put16(zip, (uint16_t) name.size());
        put16(zip, 0);             // extra length
        zip += name;
        zip += data;

        put32(cdir, 0x02014b50u);
        put16(cdir, 20);           // version made by
        put16(cdir, 20);           // version needed
        put16(cdir, 0);
        put16(cdir, 0);
        put16(cdir, 0);
        put16(cdir, 0x21);
        put32(cdir, crc);
        put32(cdir, (uint32_t) data.size());
        put32(cdir, (uint32_t) data.size());
        put16(cdir, (uint16_t) name.size());
        put16(cdir, 0);            // extra
        put16(cdir, 0);            // comment
        put16(cdir, 0);            // disk
        put16(cdir, 0);            // internal attrs
        put32(cdir, 0);            // external attrs
        put32(cdir, lfh_off);
        cdir += name;
    }
    const uint32_t cd_off = (uint32_t) zip.size();
    zip += cdir;
    put32(zip, 0x06054b50u);
    put16(zip, 0);
    put16(zip, 0);
    put16(zip, (uint16_t) files.size());
    put16(zip, (uint16_t) files.size());
    put32(zip, (uint32_t) cdir.size());
    put32(zip, cd_off);
    put16(zip, 0);

    std::ofstream f(path, std::ios::binary);
    f.write(zip.data(), (std::streamsize) zip.size());
    if (!f) {
        error = "failed to write " + path;
        return false;
    }
    return true;
}

bool write_synthetic_model(const std::string & dir,
                           Inkling2Variant variant,
                           SyntheticModelPaths & out,
                           std::string & error) {
    const std::string v = variant_name(variant);
    out.gguf       = dir + "/inkling2-" + v + ".gguf";
    out.dspark     = dir + "/mtp-" + v + ".safetensors";
    out.twodsd_dir = dir + "/2dsd-" + v;
    return write_target_gguf(out.gguf, variant, error) &&
           write_dspark(out.dspark, error) &&
           write_twodsd(out.twodsd_dir, error);
}

} // namespace luce_test::inkling2_fp
