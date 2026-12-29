#include <luci/inkling2/experts.h>

#include <luci/inkling2/ops/experts.h>

#include <cstddef>

namespace luci::inkling2 {

Tensor Experts::steer(TargetStep & step, const Tensor & x, const Tensor & message,
                      const StoredTensor & norm) const {
    return std::get<LoopControllers>(controllers_).steer_rows(step, x, message, norm);
}

Experts::Unsummed Experts::run(TargetStep & step, const Tensor & x) const {
    const bool fused = step.kernels().router() == RouterKernel::fused &&
                       router_matrix_ == RouterMatrix::fusable;
    const Routing routing = fused ? route_fused(step, x) : route_separately(step, x);
    const Tensor column = x.reshape(Shape(x.shape().size(Axis::x), 1, step.tokens()));
    const Tensor outputs = bank_.run(step, column, routing.ids());
    const SumKernel sum =
        !fused ? SumKernel::plain
        : step.kernels().expert_sum() == ExpertSumKernel::with_convolution
            ? SumKernel::with_convolution
            : SumKernel::masked;
    return Unsummed(outputs, routing, step.use(post_convolution_), sum);
}

NodeSource Experts::bias_source(TargetStep & step) const {
    if (router_bias_) {
        return step.use(*router_bias_);
    }
    return NoSource();
}

Experts::Routing Experts::route_fused(TargetStep & step, const Tensor & x) const {
    const Config & config = step.config();
    const std::int64_t used = config.size(Size::experts_used);
    const Tensor logits = step.use(router_).mul_mat(x);
    const NodeSource bias = bias_source(step);
    const ops::Router router(static_cast<int>(used), config.constant(Constant::router_scale));
    const Tensor chosen = router.over(logits, bias);
    const std::size_t row = chosen.stride(Axis::y);
    // The ids are the first plane of the result, the weights the second.
    const std::size_t weights_plane = chosen.stride(Axis::z);
    const Shape per_token(used, step.tokens());
    return Routing(chosen.view(per_token, row, 0), chosen.view(per_token, row, weights_plane));
}

Experts::Routing Experts::route_separately(TargetStep & step, const Tensor & x) const {
    const Config & config = step.config();
    const Tensor logits = step.use(router_).mul_mat(x);
    const NodeSource bias = bias_source(step);
    const ops::TopIds top(static_cast<int>(config.size(Size::experts_used)));
    const Tensor ids = top.over(logits, bias);
    const Tensor weights =
        ops::TopWeights(config.constant(Constant::router_scale)).over(logits, ids);
    return Routing(ids, weights);
}

}  // namespace luci::inkling2
