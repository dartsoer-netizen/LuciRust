#include <luci/inkling2/loop_controllers.h>

#include <luci/inkling2/ops/block_mix.h>
#include <luci/inkling2/ops/loop_control.h>

namespace luci::inkling2 {

Tensor LoopControllers::gate(TargetStep & step, const Tensor & x,
                             const Tensor & message) const {
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    if (step.kernels().controllers() == ControllerKernels::fused &&
        down_matrix_ == ControllerMatrix::fusable) {
        const ops::LoopInput input(x, message);
        return ops::ControllerDown(epsilon).over(input, step.use(down_));
    }
    const Tensor normed = ops::ControllerNorm(epsilon).over(ops::LoopInput(x, message));
    return step.use(down_).mul_mat(normed);
}

Tensor LoopControllers::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                              const StoredTensor & norm) const {
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    const Tensor gated = gate(step, x, message);
    if (blend_kernels(step) == ControllerKernels::fused) {
        const Tensor matrix = step.use(gate_forget_);
        const Tensor blended =
            ops::ControllerBlend().over(ops::LoopInput(x, message), matrix, gated);
        return ops::RmsNorm(epsilon).over(blended, step.use(norm));
    }
    const Tensor gate_forget = step.use(gate_forget_).mul_mat(gated);
    const Tensor norm_weight = step.use(norm);
    return ops::ControllerApply(epsilon).over(ops::LoopInput(x, message), gate_forget,
                                              norm_weight);
}

Tensor LoopControllers::steer_rows(TargetStep & step, const Tensor & x, const Tensor & message,
                                   const StoredTensor & norm) const {
    const Tensor steered = steer(step, x, message, norm);
    // Only the fused norm has a third dimension to drop.
    if (blend_kernels(step) == ControllerKernels::separate) {
        return steered;
    }
    return steered.reshape(Shape(steered.shape().size(Axis::x), step.tokens()));
}

}  // namespace luci::inkling2
