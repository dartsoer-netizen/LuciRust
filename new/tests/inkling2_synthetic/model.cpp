#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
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

// Query heads the attention kernels can compute, and too few and too narrow ones.
constexpr int computable_heads = 6;
constexpr int computable_head_width = 128;
constexpr int other_heads = 4;
constexpr int other_head_width = 32;

// Written to the metadata as they are.
constexpr int context_length = 262144;
constexpr int sliding_window = 1024;
constexpr int log_scale_floor = 8192;
constexpr float log_scale_alpha = 0.1f;
constexpr float norm_epsilon = 1e-6f;
constexpr float qk_clip = 22.62741661f;
constexpr float relative_clip = 8.0f;
constexpr float situ_beta = 4.0f;
constexpr float situ_linear_beta = 25.0f;
constexpr float expert_weights_scale = 8.0f;
constexpr float logit_softcapping = 30.0f;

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

Model::Model(Variant variant, FileData data, Defect defect, Heads heads,
             std::vector<Change> changes)
    : variant_(variant),
      heads_(heads == Heads::computable ? computable_heads : other_heads),
      head_width_(heads == Heads::computable ? computable_head_width : other_head_width),
      defect_(defect),
      changes_(std::move(changes)),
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
    number("block_count", layers);
    number("context_length", context_length);
    number("embedding_length", width);
    number("attention.head_count", heads_);
    number("attention.head_count_kv", kv_heads_);
    number("attention.key_length", head_width_);
    number("expert_feed_forward_length", expert_width);
    number("expert_count", experts);
    number("expert_used_count", experts_used);
    number("vocab_size", padded_vocabulary);
    number("vocab_size_unpadded", vocabulary);
    number("attention.sliding_window", sliding_window);
    number("attention.relative_length", relative_width);
    number("attention.relative_extent", relative_extent);
    number("shortconv.l_cache", convolution);
    number("attn_res.block_size", block_size);
    number("attention.log_scale_floor", log_scale_floor);
    real("attention.log_scale_alpha", log_scale_alpha);
    real("attention.layer_norm_rms_epsilon", norm_epsilon);
    real("attention.qk_clip", qk_clip);
    real("attention.relative_clip", relative_clip);
    real("activation.situ_beta", situ_beta);
    real("activation.situ_linear_beta", situ_linear_beta);
    real("expert_weights_scale", expert_weights_scale);
    real("final_logit_softcapping", logit_softcapping);
    number("loop.start", loop_start);
    number("loop.end", defect_ == Defect::empty_core ? loop_start : loop_end);
    number("loop.count", loop_passes);
    number("loop.gate_rank", gate_rank);
    number("tokenizer.ggml.eos_token_id", vocabulary - 2);
    number("tokenizer.ggml.eot_token_id", vocabulary - 2);

    add_changed_keys();
    add_window_pattern();
}

std::string Model::key(std::string_view name) const {
    return name.starts_with("tokenizer.") ? std::string(name) : Rules::key(name, defect_);
}

const Change * Model::change_of(std::string_view name) const {
    const auto found = std::ranges::find(changes_, name, &Change::name);
    return found == changes_.end() ? nullptr : &*found;
}

int Model::changed(std::string_view name, int usual) const {
    const Change * change = change_of(name);
    return change && !change->omits() ? static_cast<int>(change->value()) : usual;
}

void Model::number(std::string_view name, std::uint32_t value) {
    written_.emplace_back(name);
    const Change * change = change_of(name);
    if (!change) {
        file_.number(key(name), value);
    } else if (!change->omits()) {
        file_.number(key(name), change->value());
    }
}

void Model::real(std::string_view name, float value) {
    const Change * change = change_of(name);
    if (!change || !change->omits()) {
        file_.real(key(name), value);
    }
}

void Model::add_changed_keys() {
    for (const Change & change : changes_) {
        if (!change.omits() && std::ranges::find(written_, change.name()) == written_.end()) {
            file_.number(key(change.name()), change.value());
        }
    }
}

void Model::add_window_pattern() {
    // Sized at once: GCC 13 reports -Warray-bounds for a reserve and push_back of
    // std::vector<bool>.
    std::vector<bool> windowed(static_cast<std::size_t>(layers));
    for (int layer = 0; layer < layers; ++layer) {
        windowed[static_cast<std::size_t>(layer)] = !Rules::is_global(layer);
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
    const int end = changed("loop.end", loop_end);
    for (int layer = changed("loop.start", loop_start); layer < end; ++layer) {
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
    file_.tensor(prefix + "attn_output.weight", q8, Shape(std::int64_t{heads_} * head_width_, width));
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
        const std::string name =
            std::string(prefix).append("loop_").append(controller).append("_ctrl_");
        file_.tensor(name + "down.weight", FileType::f32, Shape(std::int64_t{2} * width, gate_rank));
        file_.tensor(name + "gain.weight", FileType::f32, Shape(gate_rank, width));
        file_.tensor(name + "forget.weight", FileType::f32, Shape(gate_rank, width));
    }
}

}  // namespace luci::fixtures
