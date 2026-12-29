#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/compute_graph.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <memory>

struct ggml_backend;
struct ggml_context;

namespace luci::ggml {

// Wraps a ggml_context that holds descriptions of tensors, no element data.
class Context {
public:
    // Room for `tensors` tensors and a graph of `graph_capacity` nodes.
    Context(std::size_t tensors, std::size_t graph_capacity);

    // A new tensor without memory.
    Tensor tensor(const Shape & shape, ElementType type) const;
    ComputeGraph graph(std::size_t capacity) const;
    // `tensor` as a handle whose operations make their nodes here.
    Tensor adopt(const Tensor & tensor) const { return tensor.in(context_.get()); }
    // A tensor here with the memory of `result`, see Tensor::borrowed_into.
    Result<Tensor> borrow(const Tensor & result) const {
        return result.borrowed_into(context_.get());
    }
    // One buffer on `backend`, which a Device lends, for every tensor here.
    Result<Buffer> allocate_on(ggml_backend * backend) const;

private:
    class Deleter {
    public:
        void operator()(ggml_context * context) const;
    };

    std::unique_ptr<ggml_context, Deleter> context_;
};

}  // namespace luci::ggml
