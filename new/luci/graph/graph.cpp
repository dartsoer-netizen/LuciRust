#include <luci/graph/graph.h>

#include <algorithm>

namespace luci {

Tensor Graph::input(const Shape & shape, ElementType type) {
    const Tensor input = context_.tensor(shape, type);
    inputs_.push_back(input);
    return input;
}

void Graph::result(const Tensor & tensor) {
    expand(tensor);
    Tensor kept = tensor;
    kept.keep();
    results_.push_back(kept);
}

bool Graph::holds_inputs() const {
    return std::ranges::all_of(inputs_,
                               [&](const Tensor & input) { return nodes_.contains(input); });
}

bool Graph::among(const std::vector<Tensor> & tensors, const Tensor & tensor) {
    return std::ranges::any_of(tensors, [&](const Tensor & own) { return own.same(tensor); });
}

}  // namespace luci
