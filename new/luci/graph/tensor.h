#pragma once

#include <luci/graph/shape.h>

#include <span>
#include <vector>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace luci {

class Graph;

// A value of a graph. It is a small handle: copying it copies no data.
// The Graph that made it owns what it points to and must outlive it.
// The operations only describe nodes and compute nothing. Shapes that do not
// fit are a programming error: ggml aborts.
class Tensor {
public:
    // The product of ggml_mul_mat: for this [k, m] and `right` [k, n] the
    // result is [m, n].
    Tensor mul_mat(const Tensor & right) const;
    // Element by element. `right` may be smaller: ggml repeats it.
    Tensor add(const Tensor & right) const;
    // The same elements in another shape. It shares the memory of this tensor.
    Tensor reshape(const Shape & shape) const;
    Shape shape() const;

private:
    Tensor(ggml_context * context, ggml_tensor * tensor) : context_(context), tensor_(tensor) {}

    bool made_in(const ggml_context * context) const { return context_ == context; }
    bool is_node_of(ggml_cgraph * graph) const;
    void expand_into(ggml_cgraph * graph) const;
    // Both need memory that Backend has allocated for the whole graph.
    void upload(std::span<const float> values) const;
    std::vector<float> download() const;

    ggml_context * context_;  // borrowed from the Graph
    ggml_tensor * tensor_;    // borrowed from the Graph's context

    friend class Backend;
    friend class Feed;
    friend class Graph;
};

}  // namespace luci
