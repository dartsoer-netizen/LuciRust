#include <luci/inkling2/ops/attention.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>

namespace luci::inkling2::ops {

// The sources of the kernel: Q, its clip weight, R, its clip weight, the
// positions, the relative bias, the sink.
Tensor ClipAndRelativeTable::over(const Tensor & first, std::span<const Tensor> others) const {
    const bool positions = scaling_.reads_positions();
    const Tensor & bias = others[positions ? 4 : 3];
    const std::array<NodeSource, 6> sources{
        others[0], others[1], others[2],
        positions ? NodeSource(others[3]) : NodeSource(NoSource()), bias,
        others[positions ? 5 : 4]};
    const std::int64_t tokens = first.shape().sizes()[1];
    const std::int64_t extent = bias.shape().sizes()[1];
    const std::int64_t elements =
        (sizes_.head_width() + extent + 1) * sizes_.heads() * tokens;
    CustomNode node = Kernels::node(Kernel::clip_rel_table, ElementType::f32, Shape(elements));
    node.integer(1, static_cast<std::int32_t>(sizes_.head_width()))
        .integer(2, static_cast<std::int32_t>(sizes_.relative_width()))
        .integer(3, static_cast<std::int32_t>(sizes_.heads()))
        .real(4, clips_.q())
        .real(5, clips_.relative())
        .real(6, clips_.epsilon())
        .integer(7, static_cast<std::int32_t>(scaling_.floor()))
        .real(8, scaling_.alpha());
    return first.custom(node, sources);
}

Tensor Attend::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto q = first.shape().sizes();  // [head width, heads, tokens]
    const std::array<NodeSource, 7> sources{others[0], others[1], others[2], others[3],
                                            others[4], others[5], others[6]};
    CustomNode node =
        Kernels::node(Kernel::attn_rel, ElementType::f32, Shape(q[0] * q[1], q[2]));
    // The whole cache of one device, with the sink entry: not partial (3 is 0),
    // sink included (4 is 1).
    node.integer(1, window_).integer(2, relative_extent_).integer(3, 0).integer(4, 1);
    return first.custom(node, sources);
}

}  // namespace luci::inkling2::ops
