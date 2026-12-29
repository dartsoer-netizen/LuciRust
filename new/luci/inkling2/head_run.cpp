#include <luci/inkling2/head.h>

#include <luci/inkling2/ops/block_mix.h>
#include <luci/inkling2/ops/experts.h>

namespace luci::inkling2 {

Tensor Head::norm(TargetStep & step, const Stream & stream) const {
    const Tensor query = step.use(query_);
    const Tensor norm = step.use(norm_);
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(epsilon).over(stream.hidden(), query, norm, stream.blocks());
}

Tensor Head::logits(TargetStep & step, const Tensor & hidden) const {
    const ops::SoftCap cap(step.config().size(Size::vocabulary_unpadded),
                           step.config().constant(Constant::logit_softcap));
    return cap.over(step.use(output_).mul_mat(hidden));
}

}  // namespace luci::inkling2
