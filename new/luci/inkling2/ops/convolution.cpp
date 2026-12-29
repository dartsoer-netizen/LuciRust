#include <luci/inkling2/ops/convolution.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {
namespace {
// The head width of the dynamic taps, where there are none.
constexpr std::int32_t no_dynamic_taps = 0;
}  // namespace

// The sources of the kernel: the input, the static taps, the state read, the
// state written, the dynamic taps, the residual.
Tensor Convolution::over(const Tensor & first, const Tensor & taps,
                         const WritableTensor & state) const {
    const Shape input = first.shape();
    const std::int64_t width = input.size(Axis::x);
    const std::int64_t tokens = input.size(Axis::y);
    CustomNode node = Kernels::node(Kernel::sconv, ElementType::f32, Shape(width, tokens));
    node.integer(SconvParameter::channel_offset, channels_.offset())
        .integer(SconvParameter::dynamic_head_width, no_dynamic_taps)
        .integer(SconvParameter::state_write, channels_.write_mode());
    const std::array<NodeSource, 5> sources{taps, state.tensor(), state.tensor(), NoSource(),
                                            NoSource()};
    return first.custom(node, sources);
}

Tensor ConvolutionAdd::over(const Tensor & first, const Tensor & taps,
                            const WritableTensor & state, const Tensor & residual) const {
    const Shape input = first.shape();
    const std::int64_t width = input.size(Axis::x);
    const std::int64_t tokens = input.size(Axis::y);
    CustomNode node = Kernels::node(Kernel::sconv, ElementType::f32, Shape(width, tokens));
    node.integer(SconvParameter::channel_offset, channels_.offset())
        .integer(SconvParameter::dynamic_head_width, no_dynamic_taps)
        .integer(SconvParameter::state_write, channels_.write_mode());
    const std::array<NodeSource, 5> sources{taps, state.tensor(), state.tensor(), NoSource(),
                                            residual};
    return first.custom(node, sources);
}

// The sources of the kernel: the input, the static taps, the state twice, the
// dynamic taps, the cache, the positions.
Tensor ConvolutionKvWrite::over(const Inputs & inputs, const CacheTarget & target) const {
    CustomNode node = Kernels::node(Kernel::sconv_kv_write, ElementType::f32, Shape(1));
    node.integer(Parameter::channel_offset, channels_.offset())
        .integer(Parameter::head_width, write_.head_width())
        .integer(Parameter::heads, write_.heads())
        .integer(Parameter::side, static_cast<std::int32_t>(side_))
        .integer(Parameter::window, write_.window())
        .real(Parameter::clip, write_.clip())
        .real(Parameter::epsilon, write_.epsilon())
        .integer(Parameter::state_write, channels_.write_mode());
    const std::array<NodeSource, 6> sources{inputs.static_taps(),  target.conv_state(),
                                            target.conv_state(),   inputs.dynamic_taps(),
                                            target.cache(),        inputs.positions()};
    return inputs.input().custom(node, sources);
}

// The sources of the kernel: K, V, their static taps, the state twice, the K
// cache, the V cache, the positions.
Tensor ConvolutionKvWriteBoth::over(const KvPair & inputs, const KvPair & static_taps,
                                    const Tensor & positions,
                                    const CacheTargets & targets) const {
    CustomNode node = Kernels::node(Kernel::kv_write_both, ElementType::i32, Shape(1));
    node.integer(Parameter::head_width, write_.head_width())
        .integer(Parameter::heads, write_.heads())
        .integer(Parameter::window, write_.window())
        .real(Parameter::clip, write_.clip())
        .real(Parameter::epsilon, write_.epsilon())
        .integer(Parameter::state_write, static_cast<std::int32_t>(state_));
    const std::array<NodeSource, 8> sources{
        inputs.v(),           static_taps.k(), static_taps.v(), targets.conv_state(),
        targets.conv_state(), targets.k(),     targets.v(),     positions};
    return inputs.k().custom(node, sources);
}

}  // namespace luci::inkling2::ops
