#include <luci/inkling2/ops/hand_made_node.h>

#include <algorithm>
#include <cstring>

namespace luci::inkling2::ops {

HandMadeNode HandMadeNode::make(ggml_context * context, ggml_inkling2_subop kind,
                                ggml_type type, const Shape & shape,
                                std::span<ggml_tensor * const> sources) {
    GGML_ASSERT(sources.size() <= GGML_MAX_SRC);
    const auto sizes = shape.sizes();
    ggml_tensor * node = ggml_new_tensor_4d(context, type, sizes[0], sizes[1], sizes[2], sizes[3]);
    node->op = GGML_OP_INKLING2_OP;
    std::ranges::copy(sources, node->src);
    HandMadeNode made(node);
    made.integer(0, kind);
    return made;
}

HandMadeNode & HandMadeNode::integer(int index, std::int32_t value) {
    std::memcpy(&node_->op_params[index], &value, sizeof(value));
    return *this;
}

HandMadeNode & HandMadeNode::real(int index, float value) {
    std::memcpy(&node_->op_params[index], &value, sizeof(value));
    return *this;
}

}  // namespace luci::inkling2::ops
