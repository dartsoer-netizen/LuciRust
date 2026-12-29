#include <luci/graph/ggml/compute_graph.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-impl.h>
#include <ggml.h>

#include <algorithm>
#include <span>

namespace luci::ggml {

bool ComputeGraph::empty() const {
    return ggml_graph_n_nodes(graph_) == 0;
}

bool ComputeGraph::contains(const Tensor & tensor) const {
    const auto is_it = [&](const Tensor & own) { return own.same(tensor); };
    return std::ranges::any_of(nodes(), is_it) || std::ranges::any_of(leafs(), is_it);
}

std::vector<Tensor> ComputeGraph::nodes() const {
    std::vector<Tensor> tensors;
    tensors.reserve(static_cast<std::size_t>(ggml_graph_n_nodes(graph_)));
    for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
        tensors.emplace_back(context_, ggml_graph_node(graph_, i));
    }
    return tensors;
}

std::vector<Tensor> ComputeGraph::leafs() const {
    std::vector<Tensor> tensors;
    const std::span<ggml_tensor * const> leafs(graph_->leafs,
                                               static_cast<std::size_t>(graph_->n_leafs));
    tensors.reserve(leafs.size());
    for (ggml_tensor * leaf : leafs) {
        tensors.emplace_back(context_, leaf);
    }
    return tensors;
}

Result<void> ComputeGraph::place_with(ggml_gallocr * allocator) {
    if (!ggml_gallocr_alloc_graph(allocator, graph_)) {
        return Error("cannot allocate the memory of the graph");
    }
    return {};
}

Result<void> ComputeGraph::compute_on(ggml_backend * backend) {
    const ggml_status status = ggml_backend_graph_compute(backend, graph_);
    if (status != GGML_STATUS_SUCCESS) {
        return Error(ggml_status_to_string(status));
    }
    return {};
}

}  // namespace luci::ggml
