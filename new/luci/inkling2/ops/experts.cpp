#include <luci/inkling2/ops/experts.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>
#include <cstdlib>

namespace luci::inkling2::ops {
namespace {
// Below this the weights of the chosen experts are not divided.
constexpr float least_weight_sum = 1e-20f;
}  // namespace

Tensor Router::over(const Tensor & logits, const NodeSource & bias) const {
    // The sources after the logits: the flags of a split between devices (none
    // here), the bias, and more flags.
    const std::array<NodeSource, 3> sources{NoSource(), bias, NoSource()};
    const std::int64_t tokens = logits.shape().size(Axis::y);
    CustomNode node = Kernels::node(Kernel::router_q8_topk, ElementType::i32,
                                    Shape(used_, tokens, 2));
    node.integer(Parameter::used, used_)
        .real(Parameter::scale, scale_)
        .real(Parameter::least_weight_sum, least_weight_sum);
    return logits.custom(node, sources);
}

Tensor TopIds::over(const Tensor & logits, const NodeSource & bias) const {
    const std::array<NodeSource, 1> sources{bias};
    const std::int64_t tokens = logits.shape().size(Axis::y);
    CustomNode node =
        Kernels::node(Kernel::top_ids, ElementType::i32, Shape(used_, tokens));
    node.integer(Parameter::used, used_);
    return logits.custom(node, sources);
}

Tensor TopWeights::over(const Tensor & logits, const Tensor & ids) const {
    const std::int64_t used = ids.shape().size(Axis::x);
    const std::int64_t tokens = ids.shape().size(Axis::y);
    CustomNode node =
        Kernels::node(Kernel::top_weights, ElementType::f32, Shape(used, tokens));
    node.real(Parameter::scale, scale_)
        .real(Parameter::least_weight_sum, least_weight_sum);
    const std::array<NodeSource, 1> sources{ids};
    return logits.custom(node, sources);
}

Tensor MaskedSum::over(const ExpertOutputs & experts) const {
    const Shape down = experts.outputs().shape();  // [H, used, T]
    const std::int64_t width = down.size(Axis::x);
    const std::int64_t tokens = down.size(Axis::z);
    CustomNode node =
        Kernels::node(Kernel::masked_sum, ElementType::f32, Shape(width, tokens));
    // The last one is the sum of the experts of a second device.
    const std::array<NodeSource, 3> sources{experts.weights(), experts.ids(), NoSource()};
    return experts.outputs().custom(node, sources);
}

Tensor Situ::over(const Tensor & gated) const {
    const Shape shape = gated.shape();
    const std::int64_t rows = shape.size(Axis::x);
    if (rows % 2 != 0) {
        std::abort();  // the rows are a gate and a value of the same size
    }
    CustomNode node = Kernels::node(
        Kernel::situ, ElementType::f32,
        Shape(rows / 2, shape.size(Axis::y), shape.size(Axis::z)));
    node.real(Parameter::beta, beta_).real(Parameter::linear_beta, linear_beta_);
    return gated.custom(node, {});
}

Tensor ExpertSum::over(const ExpertOutputs & experts, const Tensor & static_taps,
                       const WritableTensor & state, const Tensor & residual) const {
    const Shape down = experts.outputs().shape();  // [H, used, T]
    const std::int64_t width = down.size(Axis::x);
    const std::int64_t tokens = down.size(Axis::z);
    CustomNode node =
        Kernels::node(Kernel::expert_sum, ElementType::f32, Shape(width, tokens));
    node.integer(Parameter::channel_offset, channels_.offset())
        .integer(Parameter::state_write, channels_.write_mode());
    // The third one is the sum of the experts of a second device.
    const std::array<NodeSource, 7> sources{
        experts.weights(), experts.ids(),  NoSource(), static_taps,
        state.tensor(),    state.tensor(), residual};
    return experts.outputs().custom(node, sources);
}

Tensor SoftCap::over(const Tensor & logits) const {
    const Shape shape = logits.shape();
    const std::int64_t tokens = shape.size(Axis::y);
    if (rows_ <= 0 || rows_ > shape.size(Axis::x)) {
        std::abort();  // the kernel would read past the logits
    }
    CustomNode node =
        Kernels::node(Kernel::softcap_slice, ElementType::f32, Shape(rows_, tokens));
    node.real(Parameter::cap, cap_);
    return logits.custom(node, {});
}

}  // namespace luci::inkling2::ops
