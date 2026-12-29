#include <luci/inkling2/ops/loop_control.h>

#include <luci/inkling2/ops/hand_made_node.h>

namespace luci::inkling2::ops {

ggml_tensor * ControllerDown::node(ggml_context * context,
                                   std::span<ggml_tensor * const> sources) const {
    const ggml_tensor * message = sources[1];
    const Shape shape(sources[2]->ne[1], message->ne[1], message->ne[2]);
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_LOOP_CTRL_PRE_DOWN, GGML_TYPE_F32,
                              shape, sources.first(3))
        .real(1, epsilon_)
        .tensor();
}

ggml_tensor * ControllerBlend::node(ggml_context * context,
                                    std::span<ggml_tensor * const> sources) const {
    const ggml_tensor * message = sources[1];
    const Shape shape(sources[0]->ne[0], message->ne[1], message->ne[2]);
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_LOOP_CTRL_GF_BLEND, GGML_TYPE_F32,
                              shape, sources)
        .tensor();
}

}  // namespace luci::inkling2::ops
