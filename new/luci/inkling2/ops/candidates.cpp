#include <luci/inkling2/ops/candidates.h>

#include <luci/inkling2/ops/kernel.h>

namespace luci::inkling2::ops {

Tensor TopCandidates::over(const Tensor & first, std::span<const Tensor>) const {
    CustomNode node = Kernels::node(Kernel::top_candidates, ElementType::i32,
                                    Shape(candidate_words, first.shape().sizes()[1]));
    node.real(1, temperature_);
    return first.custom(node, {});
}

}  // namespace luci::inkling2::ops
