#include <luci/inkling2/ops/block_mix.h>

#include <luci/inkling2/ops/hand_made_node.h>

namespace luci::inkling2::ops {

ggml_tensor * BlockMix::node(ggml_context * context,
                             std::span<ggml_tensor * const> sources) const {
    const bool normed = norm_ == MixNorm::given;
    const auto blocks = sources.subspan(normed ? 3 : 2);
    return ggml_inkling2_attn_res_mix(context, sources[0], sources[1],
                                      normed ? sources[2] : nullptr,
                                      blocks.empty() ? nullptr : blocks.data(),
                                      static_cast<int>(blocks.size()), epsilon_);
}

ggml_tensor * RmsNorm::node(ggml_context * context,
                            std::span<ggml_tensor * const> sources) const {
    const ggml_tensor * rows = sources[0];
    return HandMadeNode::make(context, GGML_INKLING2_RMS_NORM_BATCHED, GGML_TYPE_F32,
                              Shape(rows->ne[0], rows->ne[1], rows->ne[2]), sources)
        .real(1, epsilon_)
        .tensor();
}

}  // namespace luci::inkling2::ops
