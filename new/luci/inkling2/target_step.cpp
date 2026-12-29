#include <luci/inkling2/target_step.h>

#include <luci/inkling2/ops/block_mix.h>

#include <array>

namespace luci::inkling2 {

Tensor TargetStep::rms_norm(const Tensor & rows, const StoredTensor & weight) {
    const auto sizes = rows.shape().sizes();
    const std::array others{use(weight)};
    return ops::RmsNorm(config_.constant(Constant::rms_epsilon))
        .over(rows, others)
        .reshape(Shape(sizes[0], sizes[1]));
}

}  // namespace luci::inkling2
