#include <luci/graph/ggml/compute_graph.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-impl.h>
#include <ggml.h>

#include <algorithm>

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
    for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
        tensors.emplace_back(context_, ggml_graph_node(graph_, i));
    }
    return tensors;
}

std::vector<Tensor> ComputeGraph::leafs() const {
    std::vector<Tensor> tensors;
    for (int i = 0; i < graph_->n_leafs; ++i) {
        tensors.emplace_back(context_, graph_->leafs[i]);
    }
    return tensors;
}

Result<void> ComputeGraph::place_with(ggml_gallocr * allocator) const {
    if (!ggml_gallocr_alloc_graph(allocator, graph_)) {
        return Error("cannot allocate the memory of the graph");
    }
    return {};
}

Result<void> ComputeGraph::compute_on(ggml_backend * backend) const {
    const ggml_status status = ggml_backend_graph_compute(backend, graph_);
    if (status != GGML_STATUS_SUCCESS) {
        return Error(ggml_status_to_string(status));
    }
    return {};
}

}  // namespace luci::ggml
