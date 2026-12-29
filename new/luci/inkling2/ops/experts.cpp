#include <luci/inkling2/ops/experts.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>
#include <cstdlib>

namespace luci::inkling2::ops {
namespace {
// Below this the weights of the chosen experts are not divided.
constexpr float least_weight_sum = 1e-20f;
}  // namespace

Tensor Router::over(const Tensor & first, std::span<const Tensor> others) const {
    // The sources after the logits: the flags of a split between devices (none
    // here), the bias, and more flags.
    const std::array<NodeSource, 3> sources{
        NoSource(),
        bias_ == RouterBias::given ? NodeSource(others[0]) : NodeSource(NoSource()),
        NoSource()};
    CustomNode node = Kernels::node(Kernel::router_q8_topk, ElementType::i32,
                                    Shape(used_, first.shape().sizes()[1], 2));
    node.integer(1, used_).real(2, scale_).real(3, least_weight_sum);
    return first.custom(node, sources);
}

Tensor TopIds::over(const Tensor & first, std::span<const Tensor> others) const {
    const std::array<NodeSource, 1> sources{
        bias_ == RouterBias::given ? NodeSource(others[0]) : NodeSource(NoSource())};
    CustomNode node = Kernels::node(Kernel::top_ids, ElementType::i32,
                                    Shape(used_, first.shape().sizes()[1]));
    node.integer(1, used_);
    return first.custom(node, sources);
}

Tensor TopWeights::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto ids = others[0].shape().sizes();
    CustomNode node =
        Kernels::node(Kernel::top_weights, ElementType::f32, Shape(ids[0], ids[1]));
    node.real(1, scale_).real(2, least_weight_sum);
    const std::array<NodeSource, 1> sources{others[0]};
    return first.custom(node, sources);
}

Tensor MaskedSum::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto down = first.shape().sizes();
    CustomNode node =
        Kernels::node(Kernel::masked_sum, ElementType::f32, Shape(down[0], down[2]));
    // The last one is the sum of the experts of a second device.
    const std::array<NodeSource, 3> sources{others[0], others[1], NoSource()};
    return first.custom(node, sources);
}

Tensor Situ::over(const Tensor & first, std::span<const Tensor>) const {
    const auto sizes = first.shape().sizes();
    if (sizes[0] % 2 != 0) {
        std::abort();  // the rows are a gate and a value of the same size
    }
    CustomNode node = Kernels::node(Kernel::situ, ElementType::f32,
                                    Shape(sizes[0] / 2, sizes[1], sizes[2]));
    node.real(1, beta_).real(2, linear_beta_);
    return first.custom(node, {});
}

Tensor ExpertSum::over(const Tensor & first, std::span<const Tensor> others,
                       const WritableTensor & state) const {
    const auto down = first.shape().sizes();
    CustomNode node =
        Kernels::node(Kernel::expert_sum, ElementType::f32, Shape(down[0], down[2]));
    node.integer(1, channels_.offset()).integer(2, channels_.write_mode());
    // The third one is the sum of the experts of a second device.
    const std::array<NodeSource, 7> sources{
        others[0], others[1], NoSource(), others[2], state.tensor(), state.tensor(), others[3]};
    return first.custom(node, sources);
}

Tensor SoftCap::over(const Tensor & first, std::span<const Tensor>) const {
    const auto sizes = first.shape().sizes();
    if (rows_ <= 0 || rows_ > sizes[0]) {
        std::abort();  // the kernel would read past the logits
    }
    CustomNode node =
        Kernels::node(Kernel::softcap_slice, ElementType::f32, Shape(rows_, sizes[1]));
    node.real(1, cap_);
    return first.custom(node, {});
}

}  // namespace luci::inkling2::ops
