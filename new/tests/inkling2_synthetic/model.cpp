#include <tests/inkling2_synthetic/model.h>

#include <string_view>
#include <vector>

namespace luci::fixtures {
namespace {

// As in the real model.
constexpr int layers = 24;
constexpr int loop_start = 6;
constexpr int loop_end = 18;
constexpr int loop_passes = 3;
constexpr int gate_rank = 64;  // the fused loop controller kernels need 64
constexpr int block_size = 6;

// Narrower than the real model.
constexpr int width = 128;
constexpr int expert_width = 64;
constexpr int experts = 8;
constexpr int experts_used = 2;
constexpr int vocabulary = 1024;  // 2DSD drafting needs at least 1024
constexpr int padded_vocabulary = 1088;
constexpr int relative_width = 16;
constexpr int relative_extent = 1024;
constexpr int convolution = 4;

class Rules {
public:
    // Every sixth layer attends to the whole context, the others to a window.
    static bool is_global(int layer) { return layer % block_size == block_size - 1; }
    static std::string key(std::string_view name, Defect defect) {
        return std::string(defect == Defect::no_loop ? "inkling2." : "inkling2_loop.").append(name);
    }
    static std::string block(int layer) { return "blk." + std::to_string(layer) + "."; }
};

}  // namespace

Model::Model(Variant variant, FileData data, Defect defect, Heads heads)
    : variant_(variant),
      heads_(heads == Heads::computable ? 6 : 4),
      kv_heads_(2),
      head_width_(heads == Heads::computable ? 128 : 32),
      defect_(defect),
      file_(data) {
    add_metadata();
    add_tensors();
}

void Model::add_metadata() {
    const bool looped = defect_ != Defect::no_loop && defect_ != Defect::other_architecture;
    file_.text("general.architecture", looped ? "inkling2_loop"
                                       : defect_ == Defect::no_loop ? "inkling2"
                                                                    : "llama");
    file_.text("general.name", "inkling2-synthetic");
    if (defect_ == Defect::no_optional_keys) {
        add_window_pattern();
        return;
    }
    file_.number(Rules::key("block_count", defect_), layers);
    file_.number(Rules::key("context_length", defect_), 262144);
    file_.number(Rules::key("embedding_length", defect_), width);
    file_.number(Rules::key("attention.head_count", defect_), heads_);
    file_.number(Rules::key("attention.head_count_kv", defect_), kv_heads_);
    file_.number(Rules::key("attention.key_length", defect_), head_width_);
    file_.number(Rules::key("expert_feed_forward_length", defect_), expert_width);
    file_.number(Rules::key("expert_count", defect_), experts);
    file_.number(Rules::key("expert_used_count", defect_), experts_used);
    file_.number(Rules::key("vocab_size", defect_), padded_vocabulary);
    file_.number(Rules::key("vocab_size_unpadded", defect_), vocabulary);
    file_.number(Rules::key("attention.sliding_window", defect_), 1024);
    file_.number(Rules::key("attention.relative_length", defect_), relative_width);
    file_.number(Rules::key("attention.relative_extent", defect_), relative_extent);
    file_.number(Rules::key("shortconv.l_cache", defect_), convolution);
    file_.number(Rules::key("attn_res.block_size", defect_), block_size);
    file_.number(Rules::key("attention.log_scale_floor", defect_), 8192);
    file_.real(Rules::key("attention.log_scale_alpha", defect_), 0.1f);
    file_.real(Rules::key("attention.layer_norm_rms_epsilon", defect_), 1e-6f);
    file_.real(Rules::key("attention.qk_clip", defect_), 22.62741661f);
    file_.real(Rules::key("attention.relative_clip", defect_), 8.0f);
    file_.real(Rules::key("activation.situ_beta", defect_), 4.0f);
    file_.real(Rules::key("activation.situ_linear_beta", defect_), 25.0f);
    file_.real(Rules::key("expert_weights_scale", defect_), 8.0f);
    file_.real(Rules::key("final_logit_softcapping", defect_), 30.0f);
    file_.number(Rules::key("loop.start", defect_), loop_start);
    file_.number(Rules::key("loop.end", defect_),
                 defect_ == Defect::empty_core ? loop_start : loop_end);
    file_.number(Rules::key("loop.count", defect_), loop_passes);
    file_.number(Rules::key("loop.gate_rank", defect_), gate_rank);
    file_.number("tokenizer.ggml.eos_token_id", vocabulary - 2);
    file_.number("tokenizer.ggml.eot_token_id", vocabulary - 2);

    add_window_pattern();
}

void Model::add_window_pattern() {
    std::vector<bool> windowed;
    for (int layer = 0; layer < layers; ++layer) {
        windowed.push_back(!Rules::is_global(layer));
    }
    if (defect_ != Defect::no_window_pattern) {
        file_.flags(Rules::key("attention.sliding_window_pattern", defect_), windowed);
    }
}

void Model::add_tensors() {
    file_.tensor("token_embd.weight", FileType::q8_0, Shape(width, padded_vocabulary));
    file_.tensor("token_embd_norm.weight", FileType::f32, Shape(width));
    file_.tensor("output.weight", FileType::q8_0, Shape(width, padded_vocabulary));
    file_.tensor("output_norm.weight", FileType::f32,
                 Shape(defect_ == Defect::wrong_shape ? width / 2 : width));
    if (defect_ != Defect::no_tensor) {
        file_.tensor("output_res_query.weight", FileType::f32, Shape(width));
    }
    for (int layer = 0; layer < layers; ++layer) {
        add_layer(layer);
    }
    if (defect_ == Defect::no_loop) {
        return;
    }
    for (int layer = loop_start; layer < loop_end; ++layer) {
        add_loop_controllers(Rules::block(layer));
    }
}

void Model::add_layer(int layer) {
    const std::string prefix = Rules::block(layer);
    add_attention(prefix, layer);
    if (layer > 0) {
        file_.tensor(prefix + "attn_res_query.weight", FileType::f32,
                     Shape(width, Rules::is_global(layer) ? 3 : 1));
    }
    file_.tensor(prefix + "ffn_res_query.weight", FileType::f32, Shape(width));
    file_.tensor(prefix + "ffn_norm.weight", FileType::f32, Shape(width));
    add_experts(prefix);
}

void Model::add_attention(const std::string & prefix, int layer) {
    const bool mixed = variant_ == Variant::mixed;
    const FileType q8 = FileType::q8_0;
    const FileType f32 = FileType::f32;
    const Shape queries(width, heads_ * head_width_);
    const Shape keys(width, kv_heads_ * head_width_);
    const Shape key_convolution(convolution, kv_heads_ * head_width_);

    file_.tensor(prefix + "attn_q.weight", q8, queries);
    file_.tensor(prefix + "attn_k.weight", q8, keys);
    file_.tensor(prefix + "attn_v.weight", q8, keys);
    file_.tensor(prefix + "attn_output.weight", q8, Shape(heads_ * head_width_, width));
    file_.tensor(prefix + "attn_gate.weight", mixed ? FileType::q4_0 : q8, queries);
    file_.tensor(prefix + "attn_q_clip.weight", f32, Shape(head_width_, heads_));
    file_.tensor(prefix + "attn_sink_proj.weight", mixed ? f32 : q8, Shape(width, heads_));
    file_.tensor(prefix + "attn_rel.weight", mixed ? FileType::f16 : q8,
                 Shape(width, relative_width * heads_));
    file_.tensor(prefix + "attn_rel_bias.weight", f32, Shape(relative_width, relative_extent));
    file_.tensor(prefix + "attn_rel_clip.weight", f32, Shape(relative_width, heads_));
    file_.tensor(prefix + "attn_k_conv.weight", f32, key_convolution);
    file_.tensor(prefix + "attn_v_conv.weight", f32, key_convolution);
    file_.tensor(prefix + "attn_post_conv.weight", f32, Shape(convolution, width));
    file_.tensor(prefix + "ffn_post_conv.weight", f32, Shape(convolution, width));
    if (!Rules::is_global(layer)) {
        file_.tensor(prefix + "attn_norm.weight", f32, Shape(width));
        return;
    }
    file_.tensor(prefix + "attn_q_inp_norm.weight", f32, Shape(width));
    file_.tensor(prefix + "attn_k_inp_norm.weight", f32, Shape(width));
    file_.tensor(prefix + "attn_v_inp_norm.weight", f32, Shape(width));
    const Shape projection(width, convolution * kv_heads_);
    file_.tensor(prefix + "attn_k_conv_proj.weight", mixed ? FileType::f16 : q8, projection);
    file_.tensor(prefix + "attn_v_conv_proj.weight", mixed ? FileType::f16 : q8, projection);
}

void Model::add_experts(const std::string & prefix) {
    file_.tensor(prefix + "ffn_gate_inp.weight", FileType::f32, Shape(width, experts));
    file_.tensor(prefix + "exp_probs_b.bias", FileType::f32, Shape(experts));
    file_.tensor(prefix + "ffn_gate_up_exps.weight", FileType::iq4_nl,
                 Shape(width, 2 * expert_width, experts));
    file_.tensor(prefix + "ffn_down_exps.weight", FileType::iq4_nl,
                 Shape(expert_width, width, experts));
}

void Model::add_loop_controllers(const std::string & prefix) {
    file_.tensor(prefix + "loop_msg_query.weight", FileType::f32, Shape(width, 4));
    for (const std::string controller : {"q", "k", "v", "ffn"}) {
        const std::string name = prefix + "loop_" + controller + "_ctrl_";
        file_.tensor(name + "down.weight", FileType::f32, Shape(2 * width, gate_rank));
        file_.tensor(name + "gain.weight", FileType::f32, Shape(gate_rank, width));
        file_.tensor(name + "forget.weight", FileType::f32, Shape(gate_rank, width));
    }
}

}  // namespace luci::fixtures
