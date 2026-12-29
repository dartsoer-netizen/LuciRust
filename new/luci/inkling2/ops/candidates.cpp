#include <luci/inkling2/ops/candidates.h>

#include <luci/inkling2/ops/kernel.h>

namespace luci::inkling2::ops {

Tensor TopCandidates::over(const Tensor & logits) const {
    const std::int64_t rows = logits.shape().size(Axis::y);
    CustomNode node = Kernels::node(Kernel::top_candidates, ElementType::i32,
                                    Shape(candidate_words, rows));
    node.real(Parameter::temperature, temperature_);
    return logits.custom(node, {});
}

}  // namespace luci::inkling2::ops
