#include <luci/inkling2/ops/block_mix.h>

#include <luci/inkling2/ops/kernel.h>

#include <array>
#include <vector>

namespace luci::inkling2::ops {

// The sources of the kernel: the stream, the query, the norm, the blocks.
Tensor BlockMix::over(const Tensor & first, std::span<const Tensor> others) const {
    const std::int64_t width = first.shape().sizes()[0];
    const std::int64_t tokens = first.shape().sizes()[1];
    const std::int64_t queries = others[0].shape().sizes()[1];
    const bool normed = norm_ == MixNorm::given;
    const auto blocks = others.subspan(normed ? 2 : 1);
    std::vector<NodeSource> sources{others[0]};
    if (normed) {
        sources.emplace_back(others[1]);
    } else {
        sources.emplace_back(NoSource());
    }
    sources.insert(sources.end(), blocks.begin(), blocks.end());
    const Shape shape = queries == 1 ? Shape(width, tokens) : Shape(width, queries, tokens);
    CustomNode node = Kernels::node(Kernel::attn_res_mix, ElementType::f32, shape);
    node.integer(1, static_cast<std::int32_t>(blocks.size()))
        .integer(2, static_cast<std::int32_t>(queries))
        .real(3, epsilon_);
    return first.custom(node, sources);
}

Tensor RmsNorm::over(const Tensor & first, std::span<const Tensor> others) const {
    const auto sizes = first.shape().sizes();
    CustomNode node = Kernels::node(Kernel::rms_norm, ElementType::f32,
                                    Shape(sizes[0], sizes[1], sizes[2]));
    node.real(1, epsilon_);
    const std::array<NodeSource, 1> sources{others[0]};
    return first.custom(node, sources);
}

}  // namespace luci::inkling2::ops
