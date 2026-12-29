#include <luci/inkling2/head.h>

#include <luci/inkling2/ops/block_mix.h>
#include <luci/inkling2/ops/experts.h>

#include <vector>

namespace luci::inkling2 {

Tensor Head::norm(TargetStep & step, const Stream & stream) const {
    std::vector<Tensor> others{step.use(query_), step.use(norm_)};
    others.insert(others.end(), stream.blocks().begin(), stream.blocks().end());
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(ops::MixNorm::given, epsilon).over(stream.hidden(), others);
}

Tensor Head::logits(TargetStep & step, const Tensor & hidden) const {
    const ops::SoftCap cap(step.config().size(Size::vocabulary_unpadded),
                           step.config().constant(Constant::logit_softcap));
    return cap.over(step.use(output_).mul_mat(hidden), {});
}

}  // namespace luci::inkling2
