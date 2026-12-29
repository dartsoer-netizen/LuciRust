#include <luci/inkling2/ops/convolution.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {

// The sources of the kernel: the input, the static taps, the state read, the
// state written, the dynamic taps, the residual.
Tensor Convolution::over(const Tensor & first, const Tensor & taps,
                         const WritableTensor & state) const {
    const auto sizes = first.shape().sizes();
    CustomNode node =
        Kernels::node(Kernel::sconv, ElementType::f32, Shape(sizes[0], sizes[1]));
    // No dynamic taps, so no head width for them (2 is 0).
    node.integer(1, channels_.offset()).integer(2, 0).integer(3, channels_.write_mode());
    const std::array<NodeSource, 5> sources{taps, state.tensor(), state.tensor(), NoSource(),
                                            NoSource()};
    return first.custom(node, sources);
}

Tensor ConvolutionAdd::over(const Tensor & first, const Tensor & taps,
                            const WritableTensor & state, const Tensor & residual) const {
    const auto sizes = first.shape().sizes();
    CustomNode node =
        Kernels::node(Kernel::sconv, ElementType::f32, Shape(sizes[0], sizes[1]));
    node.integer(1, channels_.offset()).integer(2, 0).integer(3, channels_.write_mode());
    const std::array<NodeSource, 5> sources{taps, state.tensor(), state.tensor(), NoSource(),
                                            residual};
    return first.custom(node, sources);
}

// The sources of the kernel: the input, the static taps, the state twice, the
// dynamic taps, the cache, the positions.
Tensor ConvolutionKvWrite::over(const Tensor & first, std::span<const Tensor> others,
                                const CacheTarget & target, const NodeSource & taps) const {
    CustomNode node = Kernels::node(Kernel::sconv_kv_write, ElementType::f32, Shape(1));
    node.integer(1, channels_.offset())
        .integer(2, write_.head_width())
        .integer(3, write_.heads())
        .integer(4, static_cast<std::int32_t>(side_))
        .integer(5, write_.window())
        .real(6, write_.clip())
        .real(7, write_.epsilon())
        .integer(8, channels_.write_mode());
    const std::array<NodeSource, 6> sources{
        others[0], target.conv_state(), target.conv_state(), taps, target.cache(), others[1]};
    return first.custom(node, sources);
}

Tensor ConvolutionKvWriteBoth::over(const Tensor & first, std::span<const Tensor> others,
                                    const CacheTargets & targets) const {
    CustomNode node = Kernels::node(Kernel::kv_write_both, ElementType::i32, Shape(1));
    node.integer(1, write_.head_width())
        .integer(2, write_.heads())
        .integer(3, write_.window())
        .real(4, write_.clip())
        .real(5, write_.epsilon())
        .integer(6, static_cast<std::int32_t>(state_));
    const std::array<NodeSource, 8> sources{
        others[0],   others[1],   others[2], targets.conv_state(), targets.conv_state(),
        targets.k(), targets.v(), others[3]};
    return first.custom(node, sources);
}

}  // namespace luci::inkling2::ops
