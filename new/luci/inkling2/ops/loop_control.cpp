#include <luci/inkling2/ops/loop_control.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {

Tensor ControllerDown::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto message = others[0].shape().sizes();
    const Shape shape(others[1].shape().sizes()[1], message[1], message[2]);
    CustomNode node = Kernels::node(Kernel::controller_down, ElementType::f32, shape);
    node.real(1, epsilon_);
    const std::array<NodeSource, 2> sources{others[0], others[1]};
    return first.custom(node, sources);
}

Tensor ControllerBlend::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto message = others[0].shape().sizes();
    const Shape shape(first.shape().sizes()[0], message[1], message[2]);
    const std::array<NodeSource, 3> sources{others[0], others[1], others[2]};
    return first.custom(Kernels::node(Kernel::controller_blend, ElementType::f32, shape),
                        sources);
}

Tensor ControllerNorm::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto message = others[0].shape().sizes();
    const Shape shape(2 * first.shape().sizes()[0], message[1], message[2]);
    CustomNode node = Kernels::node(Kernel::controller_norm, ElementType::f32, shape);
    node.real(1, epsilon_);
    const std::array<NodeSource, 1> sources{others[0]};
    return first.custom(node, sources);
}

Tensor ControllerApply::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto message = others[0].shape().sizes();
    const Shape shape(first.shape().sizes()[0], message[1], message[2]);
    CustomNode node = Kernels::node(Kernel::controller_apply, ElementType::f32, shape);
    node.real(1, epsilon_);
    const std::array<NodeSource, 3> sources{others[0], others[1], others[2]};
    return first.custom(node, sources);
}

}  // namespace luci::inkling2::ops
