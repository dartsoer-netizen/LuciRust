#include <luci/inkling2/ops/block_mix.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>
#include <vector>

namespace luci::inkling2::ops {

// The sources of the kernel: the stream, the query, the norm, the blocks.
Tensor BlockMix::over(const Tensor & stream, const Tensor & query, const NodeSource & norm,
                      std::span<const Tensor> blocks) const {
    const std::int64_t width = stream.shape().size(Axis::x);
    const std::int64_t tokens = stream.shape().size(Axis::y);
    const std::int64_t queries = query.shape().size(Axis::y);
    std::vector<NodeSource> sources{query, norm};
    sources.insert(sources.end(), blocks.begin(), blocks.end());
    const Shape shape = queries == 1 ? Shape(width, tokens) : Shape(width, queries, tokens);
    CustomNode node = Kernels::node(Kernel::attn_res_mix, ElementType::f32, shape);
    node.integer(Parameter::blocks, static_cast<std::int32_t>(blocks.size()))
        .integer(Parameter::queries, static_cast<std::int32_t>(queries))
        .real(Parameter::epsilon, epsilon_);
    return stream.custom(node, sources);
}

Tensor RmsNorm::over(const Tensor & rows, const Tensor & weight) const {
    const Shape shape = rows.shape();
    CustomNode node = Kernels::node(
        Kernel::rms_norm, ElementType::f32,
        Shape(shape.size(Axis::x), shape.size(Axis::y), shape.size(Axis::z)));
    node.real(Parameter::epsilon, epsilon_);
    const std::array<NodeSource, 1> sources{weight};
    return rows.custom(node, sources);
}

}  // namespace luci::inkling2::ops
