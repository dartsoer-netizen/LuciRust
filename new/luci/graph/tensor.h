#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/shape.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace luci {

class Graph;

// A value of a graph. It is a small handle: copying it copies no data.
// It is valid as long as the Graph that made it, or the CompiledGraph made from
// that Graph, and must not outlive it.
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
    // The rows of this [width, rows] that `indices` (i32) name.
    Tensor rows(const Tensor & indices) const;
    // Writes this tensor into the memory of `target`, which has as many
    // elements. The result is `target` after the write; it must be expanded.
    Tensor copy_to(const Tensor & target) const;
    Shape shape() const;
    // Where the values are, 0 before the graph is compiled. Only to compare.
    std::uintptr_t address() const;

private:
    Tensor(ggml_context * context, ggml_tensor * tensor) : context_(context), tensor_(tensor) {}

    // A new tensor of `context` without memory.
    static ggml_tensor * create(ggml_context * context, const Shape & shape, ElementType type);

    bool same(const Tensor & other) const { return tensor_ == other.tensor_; }
    bool holds(ElementType type) const;
    bool is_node_of(ggml_cgraph * graph) const;
    void expand_into(ggml_cgraph * graph) const;
    // Both need the memory of a compiled graph.
    void upload(std::span<const std::byte> bytes) const;
    std::vector<float> download() const;

    ggml_context * context_;  // borrowed from the Graph; new nodes are made in it
    ggml_tensor * tensor_;    // borrowed from the Graph or a PersistentTensor

    friend class Backend;
    friend class CompiledGraph;
    friend class Feed;
    friend class Graph;
    friend class PersistentTensor;
};

}  // namespace luci
