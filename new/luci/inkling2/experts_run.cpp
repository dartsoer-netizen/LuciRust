#include <luci/inkling2/experts.h>

#include <luci/inkling2/ops/experts.h>

#include <vector>

namespace luci::inkling2 {

bool Experts::decodes() const {
    const auto * core = std::get_if<LoopControllers>(&controllers_);
    return router_.type_name() == "q8_0" && (!core || core->fused());
}

Tensor Experts::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                      const StoredTensor & norm) const {
    const Tensor steered =
        std::get<LoopControllers>(controllers_).steer(step, x, message, norm);
    return steered.reshape(Shape(steered.shape().sizes()[0], step.tokens()));
}

Experts::Unsummed Experts::run(TargetStep & step, const Tensor & x) const {
    const Config & config = step.config();
    const std::int64_t used = config.size(Size::experts_used);
    const Tensor logits = step.use(router_).mul_mat(x);
    std::vector<Tensor> others;
    ops::RouterBias bias = ops::RouterBias::none;
    if (router_bias_) {
        others.push_back(step.use(*router_bias_));
        bias = ops::RouterBias::given;
    }
    const ops::Router router(bias, static_cast<int>(used),
                             config.constant(Constant::router_scale));
    const Tensor chosen = router.over(logits, others);
    const auto strides = chosen.strides();
    const Shape per_token(used, step.tokens());
    const Tensor ids = chosen.view(per_token, strides[1], 0);
    const Tensor weights = chosen.view(per_token, strides[1], strides[2]);
    const Tensor column = x.reshape(Shape(x.shape().sizes()[0], 1, step.tokens()));
    return Unsummed(bank_.run(step, column, ids), weights, ids, step.use(post_convolution_));
}

}  // namespace luci::inkling2
