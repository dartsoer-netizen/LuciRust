#include <luci/inkling2/ops/attention.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {
namespace {
// The kernel reads the whole cache of one device, and the sink entry.
constexpr std::int32_t whole_cache = 0;
constexpr std::int32_t with_sink = 1;
}  // namespace

Tensor ClipAndRelativeTable::over(const Inputs & inputs) const {
    const std::array<NodeSource, 6> sources{
        inputs.q_clip(),
        inputs.relative(),
        inputs.relative_clip(),
        scaling_.reads_positions() ? NodeSource(inputs.positions()) : NodeSource(NoSource()),
        inputs.bias(),
        inputs.sink()};
    const std::int64_t tokens = inputs.q().shape().size(Axis::y);
    const std::int64_t extent = inputs.bias().shape().size(Axis::y);
    const std::int64_t elements =
        (sizes_.head_width() + extent + 1) * sizes_.heads() * tokens;
    CustomNode node = Kernels::node(Kernel::clip_rel_table, ElementType::f32, Shape(elements));
    node.integer(Parameter::head_width, static_cast<std::int32_t>(sizes_.head_width()))
        .integer(Parameter::relative_width, static_cast<std::int32_t>(sizes_.relative_width()))
        .integer(Parameter::heads, static_cast<std::int32_t>(sizes_.heads()))
        .real(Parameter::q_clip, clips_.q())
        .real(Parameter::relative_clip, clips_.relative())
        .real(Parameter::epsilon, clips_.epsilon())
        .integer(Parameter::scale_floor, static_cast<std::int32_t>(scaling_.floor()))
        .real(Parameter::scale_alpha, scaling_.alpha());
    return inputs.q().custom(node, sources);
}

Tensor Attend::over(const Inputs & inputs) const {
    const Shape q = inputs.q().shape();
    const std::int64_t head_width = q.size(Axis::x);
    const std::int64_t heads = q.size(Axis::y);
    const std::int64_t tokens = q.size(Axis::z);
    const std::array<NodeSource, 7> sources{
        inputs.cache().k(),  inputs.cache().v(),  inputs.table(), inputs.meta(),
        inputs.writes().k(), inputs.writes().v(), inputs.gate()};
    CustomNode node = Kernels::node(Kernel::attn_rel, ElementType::f32,
                                    Shape(head_width * heads, tokens));
    node.integer(Parameter::window, window_)
        .integer(Parameter::relative_extent, relative_extent_)
        .integer(Parameter::partial, whole_cache)
        .integer(Parameter::sink, with_sink);
    return inputs.q().custom(node, sources);
}

}  // namespace luci::inkling2::ops
