#include <luci/inkling2/ops/loop_control.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {

Tensor ControllerDown::over(const LoopInput & input, const Tensor & down_matrix) const {
    const Shape message = input.message().shape();
    const std::int64_t rank = down_matrix.shape().size(Axis::y);
    const std::int64_t tokens = message.size(Axis::y);
    const std::int64_t streams = message.size(Axis::z);
    CustomNode node = Kernels::node(Kernel::controller_down, ElementType::f32,
                                    Shape(rank, tokens, streams));
    node.real(Parameter::epsilon, epsilon_);
    const std::array<NodeSource, 2> sources{input.message(), down_matrix};
    return input.stream().custom(node, sources);
}

Tensor ControllerBlend::over(const LoopInput & input, const Tensor & gate_forget_matrix,
                             const Tensor & down) const {
    const Shape message = input.message().shape();
    const std::int64_t width = input.stream().shape().size(Axis::x);
    const std::int64_t tokens = message.size(Axis::y);
    const std::int64_t streams = message.size(Axis::z);
    const std::array<NodeSource, 3> sources{input.message(), gate_forget_matrix, down};
    return input.stream().custom(Kernels::node(Kernel::controller_blend, ElementType::f32,
                                               Shape(width, tokens, streams)),
                                 sources);
}

Tensor ControllerNorm::over(const LoopInput & input) const {
    const Shape message = input.message().shape();
    const std::int64_t width = input.stream().shape().size(Axis::x);
    const std::int64_t tokens = message.size(Axis::y);
    const std::int64_t streams = message.size(Axis::z);
    CustomNode node = Kernels::node(Kernel::controller_norm, ElementType::f32,
                                    Shape(2 * width, tokens, streams));
    node.real(Parameter::epsilon, epsilon_);
    const std::array<NodeSource, 1> sources{input.message()};
    return input.stream().custom(node, sources);
}

Tensor ControllerApply::over(const LoopInput & input, const Tensor & gate_forget,
                             const Tensor & norm_weight) const {
    const Shape message = input.message().shape();
    const std::int64_t width = input.stream().shape().size(Axis::x);
    const std::int64_t tokens = message.size(Axis::y);
    const std::int64_t streams = message.size(Axis::z);
    CustomNode node = Kernels::node(Kernel::controller_apply, ElementType::f32,
                                    Shape(width, tokens, streams));
    node.real(Parameter::epsilon, epsilon_);
    const std::array<NodeSource, 3> sources{input.message(), gate_forget, norm_weight};
    return input.stream().custom(node, sources);
}

}  // namespace luci::inkling2::ops
