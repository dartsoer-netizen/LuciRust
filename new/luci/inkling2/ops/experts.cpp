#include <luci/inkling2/ops/experts.h>

#include <luci/inkling2/ops/hand_made_node.h>

#include <array>

namespace luci::inkling2::ops {
namespace {
// Below this the weights of the chosen experts are not divided.
constexpr float least_weight_sum = 1e-20f;
}  // namespace

ggml_tensor * Router::node(ggml_context * context,
                           std::span<ggml_tensor * const> sources) const {
    ggml_tensor * logits = sources[0];
    ggml_tensor * bias = bias_ == RouterBias::given ? sources[1] : nullptr;
    // The third source is the flags of a split between devices.
    const std::array<ggml_tensor *, 4> placed{logits, nullptr, bias, nullptr};
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_ROUTER_Q8_TOPK, GGML_TYPE_I32,
                              Shape(used_, logits->ne[1], 2), placed)
        .integer(1, used_)
        .real(2, scale_)
        .real(3, least_weight_sum)
        .tensor();
}

ggml_tensor * Situ::node(ggml_context * context,
                         std::span<ggml_tensor * const> sources) const {
    return ggml_inkling2_situ(context, sources[0], beta_, linear_beta_);
}

ggml_tensor * ExpertSum::node(ggml_context * context,
                              std::span<ggml_tensor * const> sources) const {
    ggml_tensor * down = sources[0];
    ggml_tensor * state = sources[4];
    // The fourth source is the sum of the experts of a second device.
    const std::array<ggml_tensor *, 8> placed{down,  sources[1], sources[2], nullptr,
                                              sources[3], state, state,      sources[5]};
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_MOE_MASKED_SUM_SCONV_ADD,
                              GGML_TYPE_F32, Shape(down->ne[0], down->ne[2]), placed)
        .integer(1, channels_.offset())
        .integer(2, channels_.write_mode())
        .tensor();
}

ggml_tensor * SoftCap::node(ggml_context * context,
                            std::span<ggml_tensor * const> sources) const {
    return ggml_inkling2_softcap_slice(context, sources[0], static_cast<int>(rows_), cap_);
}

}  // namespace luci::inkling2::ops
