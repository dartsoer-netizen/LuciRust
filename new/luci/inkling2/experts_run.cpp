#include <luci/inkling2/experts.h>

#include <luci/inkling2/ops/experts.h>

#include <array>
#include <vector>

namespace luci::inkling2 {

Tensor Experts::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                      const StoredTensor & norm) const {
    return std::get<LoopControllers>(controllers_).steer_rows(step, x, message, norm);
}

Experts::Unsummed Experts::run(TargetStep & step, const Tensor & x) const {
    const bool fused = step.kernels().router() == RouterKernel::fused &&
                       router_matrix_ == RouterMatrix::fusable;
    const Routing routing = fused ? route_fused(step, x) : route_separately(step, x);
    const Tensor column = x.reshape(Shape(x.shape().sizes()[0], 1, step.tokens()));
    const Tensor outputs = bank_.run(step, column, routing.ids());
    const SumKernel sum =
        !fused ? SumKernel::plain
        : step.kernels().expert_sum() == ExpertSumKernel::with_convolution
            ? SumKernel::with_convolution
            : SumKernel::masked;
    return Unsummed(outputs, routing, step.use(post_convolution_), sum);
}

ops::RouterBias Experts::bias() const {
    return router_bias_ ? ops::RouterBias::given : ops::RouterBias::none;
}

std::vector<Tensor> Experts::bias_sources(TargetStep & step) const {
    std::vector<Tensor> sources;
    if (router_bias_) {
        sources.push_back(step.use(*router_bias_));
    }
    return sources;
}

Experts::Routing Experts::route_fused(TargetStep & step, const Tensor & x) const {
    const Config & config = step.config();
    const std::int64_t used = config.size(Size::experts_used);
    const Tensor logits = step.use(router_).mul_mat(x);
    const std::vector<Tensor> others = bias_sources(step);
    const ops::Router router(bias(), static_cast<int>(used),
                             config.constant(Constant::router_scale));
    const Tensor chosen = router.over(logits, others);
    const auto strides = chosen.strides();
    const Shape per_token(used, step.tokens());
    return Routing(chosen.view(per_token, strides[1], 0),
                   chosen.view(per_token, strides[1], strides[2]));
}

Experts::Routing Experts::route_separately(TargetStep & step, const Tensor & x) const {
    const Config & config = step.config();
    const Tensor logits = step.use(router_).mul_mat(x);
    const std::vector<Tensor> others = bias_sources(step);
    const ops::TopIds top(bias(), static_cast<int>(config.size(Size::experts_used)));
    const Tensor ids = top.over(logits, others);
    const std::array chosen{ids};
    const Tensor weights =
        ops::TopWeights(config.constant(Constant::router_scale)).over(logits, chosen);
    return Routing(ids, weights);
}

}  // namespace luci::inkling2
