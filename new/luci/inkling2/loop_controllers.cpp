#include <luci/inkling2/loop_controllers.h>

#include <luci/inkling2/ops/block_mix.h>
#include <luci/inkling2/ops/loop_control.h>

#include <array>

namespace luci::inkling2 {

Tensor LoopControllers::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                              const StoredTensor & norm) const {
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    const std::array down{message, step.use(down_)};
    const Tensor gate = ops::ControllerDown(epsilon).over(x, down);
    const std::array blend{message, step.use(gate_forget_), gate};
    const Tensor blended = ops::ControllerBlend().over(x, blend);
    const std::array weight{step.use(norm)};
    return ops::RmsNorm(epsilon).over(blended, weight);
}

}  // namespace luci::inkling2
