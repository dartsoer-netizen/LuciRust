#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/handles.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <span>
#include <vector>

struct ggml_cgraph;

namespace luci {

class Feed;
class PersistentTensor;

// The description of a computation: its tensors and the order of its nodes.
// It holds no element data. It adds no nodes and gives no names of its own.
// Backend::compile turns it into a graph that can be computed.
class Graph {
public:
    // `capacity` bounds both the tensors and the nodes. ggml aborts beyond it.
    explicit Graph(std::size_t capacity);

    // A tensor whose values are given each time the graph is computed.
    Tensor input(const Shape & shape, ElementType type = ElementType::f32);
    // A tensor that lives outside the graph. The graph borrows it, see
    // PersistentTensor.
    Tensor use(const PersistentTensor & persistent);
    // Appends `result` and what it needs to the nodes to compute, in the order
    // of ggml_build_forward_expand.
    void expand(const Tensor & result);

private:
    bool empty() const;
    bool computes(const Tensor & tensor) const;
    bool takes(const Tensor & input) const;
    bool fed_by(std::span<const Feed> feeds) const;
    std::size_t inputs() const { return inputs_.size(); }
    // One buffer for every tensor of the graph. Null if it cannot be had, or if
    // no tensor needs memory, as in a graph of views alone.
    BufferHandle allocate(ggml_backend * backend);
    // Returns a ggml_status.
    int run(ggml_backend * backend);

    ContextHandle context_;
    ggml_cgraph * graph_;  // borrowed from context_
    std::vector<Tensor> inputs_;

    friend class Backend;
    friend class CompiledGraph;
    friend class Feed;
};

}  // namespace luci
