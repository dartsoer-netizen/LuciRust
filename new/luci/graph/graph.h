#pragma once

#include <luci/graph/device_kind.h>
#include <luci/graph/element_type.h>
#include <luci/graph/ggml/allocator.h>
#include <luci/graph/ggml/compute_graph.h>
#include <luci/graph/ggml/context.h>
#include <luci/graph/ggml/device.h>
#include <luci/graph/persistent_tensor.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>
#include <luci/graph/state_tensor.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor.h>
#include <luci/graph/writable_tensor.h>

#include <cstddef>
#include <vector>

namespace luci {

// The description of a computation: its tensors and the order of its nodes.
// It holds no element data. It adds no nodes and gives no names of its own.
// Backend::compile turns it into a graph that can be computed.
class Graph {
public:
    // `capacity` bounds both the tensors and the nodes. ggml aborts beyond it.
    // `kernels` is gpu_only for a graph with a node of Tensor::custom.
    explicit Graph(std::size_t capacity, KernelsOn kernels = KernelsOn::every_device)
        : context_(capacity, capacity), nodes_(context_.graph(capacity)), kernels_on_(kernels) {}

    KernelsOn kernels_on() const { return kernels_on_; }

    // A tensor whose values are given each time the graph is computed.
    Tensor input(const Shape & shape, ElementType type = ElementType::f32);
    // A leaf with the values of `result`, a result of a compiled graph, whose
    // memory it shares. This graph borrows it: that graph must outlive this one
    // and must not run at the same time.
    Result<Tensor> borrow(const Tensor & result) { return context_.borrow(result); }
    // A tensor that lives outside the graph. The graph borrows it, see
    // PersistentTensor.
    WritableTensor use(const PersistentTensor & persistent) { return persistent.in(context_); }
    // The same for a tensor of a StateSet.
    WritableTensor use(const StateTensor & state) { return WritableTensor(state, context_); }
    // A weight of a TensorSet. The graph only reads it.
    Tensor use(const StoredTensor & stored) { return stored.in(context_); }
    // Appends `tensor` and what it needs to the nodes to compute, in the order
    // of ggml_build_forward_expand.
    void expand(const Tensor & tensor) { nodes_.expand(tensor); }
    // Expands `tensor` and declares that its values can be read after a run.
    // Declare every result before the graph is compiled.
    void result(const Tensor & tensor);

    bool declares(const Tensor & tensor) const { return among(results_, tensor); }
    bool takes(const Tensor & input) const { return among(inputs_, input); }
    std::size_t inputs() const { return inputs_.size(); }
    const ggml::ComputeGraph & nodes() const { return nodes_; }
    // Every input is among the leafs: else it gets no memory.
    bool holds_inputs() const;
    // Gives every tensor its memory.
    Result<ggml::Allocator> allocate(const ggml::Device & device) {
        return device.allocate(nodes_);
    }
    Result<void> run(const ggml::Device & device) { return device.run(nodes_); }

private:
    static bool among(const std::vector<Tensor> & tensors, const Tensor & tensor);

    ggml::Context context_;
    ggml::ComputeGraph nodes_;
    std::vector<Tensor> inputs_;
    std::vector<Tensor> results_;
    KernelsOn kernels_on_;
};

}  // namespace luci
