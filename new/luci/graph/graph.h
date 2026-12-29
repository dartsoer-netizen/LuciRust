#pragma once

#include <luci/graph/handles.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>

#include <cstddef>

struct ggml_backend_buffer;
struct ggml_cgraph;

namespace luci {

// The description of a computation: its tensors and the order of its nodes.
// It holds no element data. It adds no nodes and gives no names of its own.
class Graph {
public:
    // `capacity` bounds both the tensors and the nodes. ggml aborts beyond it.
    explicit Graph(std::size_t capacity);

    // A tensor of floats whose values are given when the graph is computed.
    Tensor input(const Shape & shape);
    // Appends `result` and what it needs to the nodes to compute, in the order
    // of ggml_build_forward_expand.
    void expand(const Tensor & result);

private:
    bool made(const Tensor & tensor) const;
    bool computes(const Tensor & tensor) const;
    // Memory for every tensor, owned by the caller. Null if it cannot be had.
    ggml_backend_buffer * allocate(ggml_backend * backend);
    // Returns a ggml_status.
    int run(ggml_backend * backend);

    ContextHandle context_;
    ggml_cgraph * graph_;  // borrowed from context_

    friend class Backend;
    friend class Feed;
};

}  // namespace luci
