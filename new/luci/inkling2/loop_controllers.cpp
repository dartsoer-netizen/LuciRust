#include <luci/inkling2/loop_controllers.h>

#include <luci/inkling2/ops/block_mix.h>
#include <luci/inkling2/ops/loop_control.h>

#include <array>

namespace luci::inkling2 {

Tensor LoopControllers::gate(TargetStep & step, const Tensor & x,
                             const Tensor & message) const {
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    if (step.kernels().controllers() == ControllerKernels::fused &&
        down_matrix_ == ControllerMatrix::fusable) {
        const std::array down{message, step.use(down_)};
        return ops::ControllerDown(epsilon).over(x, down);
    }
    const std::array sources{message};
    const Tensor normed = ops::ControllerNorm(epsilon).over(x, sources);
    return step.use(down_).mul_mat(normed);
}

Tensor LoopControllers::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                              const StoredTensor & norm) const {
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    const Tensor gated = gate(step, x, message);
    if (blend_kernels(step) == ControllerKernels::fused) {
        const std::array blend{message, step.use(gate_forget_), gated};
        const Tensor blended = ops::ControllerBlend().over(x, blend);
        const std::array weight{step.use(norm)};
        return ops::RmsNorm(epsilon).over(blended, weight);
    }
    const Tensor gate_forget = step.use(gate_forget_).mul_mat(gated);
    const std::array apply{message, gate_forget, step.use(norm)};
    return ops::ControllerApply(epsilon).over(x, apply);
}

Tensor LoopControllers::steer_rows(TargetStep & step, const Tensor & x, const Tensor & message,
                                   const StoredTensor & norm) const {
    const Tensor steered = steer(step, x, message, norm);
    // Only the fused norm has a third dimension to drop.
    if (blend_kernels(step) == ControllerKernels::separate) {
        return steered;
    }
    return steered.reshape(Shape(steered.shape().sizes()[0], step.tokens()));
}

}  // namespace luci::inkling2
