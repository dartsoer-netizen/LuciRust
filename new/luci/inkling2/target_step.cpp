#include <luci/inkling2/target_step.h>

#include <luci/inkling2/ops/block_mix.h>

namespace luci::inkling2 {

Tensor TargetStep::rms_norm(const Tensor & rows, const StoredTensor & weight) {
    const std::int64_t width = rows.shape().size(Axis::x);
    const std::int64_t tokens = rows.shape().size(Axis::y);
    return ops::RmsNorm(config_.constant(Constant::rms_epsilon))
        .over(rows, use(weight))
        .reshape(Shape(width, tokens));
}

}  // namespace luci::inkling2
