#pragma once

#include <luci/graph/tensor.h>

#include <optional>
#include <string_view>
#include <vector>

struct ggml_backend;
struct ggml_cgraph;
struct ggml_context;
struct ggml_gallocr;

namespace luci::ggml {

// Wraps a ggml_cgraph: the order of the nodes. It borrows its Context, which
// makes it.
class ComputeGraph {
public:
    ComputeGraph(ggml_context * context, ggml_cgraph * graph)
        : context_(context), graph_(graph) {}

    // Appends `result` and what it needs, in ggml's order.
    void expand(const Tensor & result) { result.expand_into(graph_); }
    bool empty() const;
    bool contains(const Tensor & tensor) const;
    std::vector<Tensor> nodes() const;
    // The tensors that no operation makes.
    std::vector<Tensor> leafs() const;

    // For ggml::Allocator and ggml::Device, which lend their pointer.
    bool place_with(ggml_gallocr * allocator) const;
    // Why it failed, or nothing.
    std::optional<std::string_view> compute_on(ggml_backend * backend) const;

private:
    ggml_context * context_;  // borrowed from the Context
    ggml_cgraph * graph_;     // borrowed from the Context
};

}  // namespace luci::ggml
