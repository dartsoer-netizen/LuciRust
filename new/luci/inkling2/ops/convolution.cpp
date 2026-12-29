#include <luci/inkling2/ops/convolution.h>

#include <luci/inkling2/ops/hand_made_node.h>

#include <array>

namespace luci::inkling2::ops {

ggml_tensor * Convolution::node(ggml_context * context,
                                std::span<ggml_tensor * const> sources) const {
    ggml_tensor * state = sources[2];
    return ggml_inkling2_sconv(context, sources[0], sources[1], state, state,
                               /*dyn_taps=*/nullptr, channels_.offset(),
                               /*head_dim_for_dyn=*/0, channels_.write_mode());
}

ggml_tensor * ConvolutionAdd::node(ggml_context * context,
                                   std::span<ggml_tensor * const> sources) const {
    ggml_tensor * state = sources[2];
    return ggml_inkling2_sconv_add(context, sources[0], sources[1], state, state,
                                   /*dyn_taps=*/nullptr, sources[3], channels_.offset(),
                                   /*head_dim_for_dyn=*/0, channels_.write_mode());
}

ggml_tensor * ConvolutionKvWrite::node(ggml_context * context,
                                       std::span<ggml_tensor * const> sources) const {
    ggml_tensor * state = sources[2];
    return ggml_inkling2_sconv_kv_write(
        context, sources[0], sources[1], state, state, sources[5], sources[3], sources[4],
        channels_.offset(), write_.head_width(), write_.heads(), static_cast<int>(side_),
        write_.window(), write_.clip(), write_.epsilon(), channels_.write_mode());
}

ggml_tensor * ConvolutionKvWriteBoth::node(ggml_context * context,
                                           std::span<ggml_tensor * const> sources) const {
    ggml_tensor * state = sources[4];
    const std::array<ggml_tensor *, 9> placed{sources[0], sources[1], sources[2],
                                              sources[3], state,      state,
                                              sources[5], sources[6], sources[7]};
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_SCONV_KV_WRITE_KV, GGML_TYPE_I32,
                              Shape(1), placed)
        .integer(1, write_.head_width())
        .integer(2, write_.heads())
        .integer(3, write_.window())
        .real(4, write_.clip())
        .real(5, write_.epsilon())
        .integer(6, static_cast<int>(state_))
        .tensor();
}

}  // namespace luci::inkling2::ops
