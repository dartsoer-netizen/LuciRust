#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

// ggml types are only declared in public headers, which include no ggml.
struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace luci {

namespace ggml {
class Allocator;
class Buffer;
}  // namespace ggml
class CustomNode;
class Tensor;
class WritableTensor;
// A source that a kernel goes without.
class NoSource {};
// A source of a custom node.
using NodeSource = std::variant<Tensor, NoSource>;

// Wraps a ggml_tensor: a value of a graph. It is a small handle: copying it
// copies no data. It is valid as long as the Graph or PersistentTensor that made
// it, or the CompiledGraph made from that Graph, and must not outlive it.
// The operations only describe nodes and compute nothing. Shapes that do not
// fit are a programming error: ggml aborts.
class Tensor {
public:
    Tensor(ggml_context * context, ggml_tensor * tensor)
        : context_(context), tensor_(tensor) {}

    // This tensor as a handle whose operations make their nodes in `context`,
    // which a ggml::Context lends.
    Tensor in(ggml_context * context) const { return {context, tensor_}; }
    // A new tensor of `context` with the type, shape and memory of this one,
    // which must be a contiguous result with memory: else an Error.
    Result<Tensor> borrowed_into(ggml_context * context) const;
    // Appends this tensor and what it needs to `graph`, which a
    // ggml::ComputeGraph lends.
    void expand_into(ggml_cgraph * graph) const;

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
    Tensor copy_to(const WritableTensor & target) const;
    // Writes row i of this tensor over row rows[i] of `target`. The result is
    // `target` after the write, like that of copy_to.
    Tensor set_rows_of(const WritableTensor & target, const Tensor & rows) const;
    // `count` elements of `axis` from `offset`, as a view of this tensor.
    Tensor slice(Axis axis, std::int64_t offset, std::int64_t count) const;
    // A contiguous copy.
    Tensor cont() const;
    // Dimension x of this tensor becomes dimension `x` of the result, and so
    // on. It is a view.
    Tensor permute(Axis x, Axis y, Axis z, Axis w) const;
    // Element by element, like add.
    Tensor mul(const Tensor & right) const;
    // Divides each row by its root mean square.
    Tensor rms_norm(float epsilon) const;
    // Rotary position embedding, GPT-NeoX layout, of the first `dimensions`
    // elements of each row. `positions` is i32.
    Tensor rope_neox(const Tensor & positions, int dimensions, float base) const;
    // The product of ggml_mul_mat_id: for this [k, m, n], the matrices that
    // `ids` (i32) names for each row of `right`.
    Tensor mul_mat_id(const Tensor & right, const Tensor & ids) const;
    // For this [width, used, n] and f32 `weights` [used, n]: the sum of the
    // `used` rows of each n, each times its weight, [width, n].
    Tensor weighted_sum(const Tensor & weights) const;
    // A view [x, y] from byte `offset`, its rows `row` bytes apart.
    Tensor view(const Shape & shape, std::size_t row, std::size_t offset) const;
    // A view [x, y, z], its planes `plane` bytes apart.
    Tensor view(const Shape & shape, std::size_t row, std::size_t plane,
                std::size_t offset) const;
    // This tensor followed by `right` along `axis`.
    Tensor concat(const Tensor & right, Axis axis) const;
    // The index of the largest element of each row, as i32.
    Tensor argmax() const;
    // The custom `node` over this tensor and `others`, in this order.
    Tensor custom(const CustomNode & node, std::span<const NodeSource> others) const;
    // Names the tensor itself, not a copy of it, and returns it. ggml keeps 63
    // bytes. An unnamed tensor gets a name from its position in Graph::expand.
    Tensor named(std::string_view name);

    Shape shape() const;
    bool holds(ElementType type) const;
    bool same(const Tensor & other) const { return tensor_ == other.tensor_; }
    bool contiguous() const;
    std::size_t bytes() const;
    // Where the values are, 0 before the graph is compiled. Only to compare.
    std::uintptr_t address() const;
    // Marks a result: its memory is not reused within a run.
    void keep();

    // Changing values needs the owner of the memory, not const: the buffer of a
    // TensorSet or the allocator of a compiled graph.
    void write(ggml::Buffer & owner, std::span<const std::byte> bytes,
               std::size_t offset = 0);
    void write(ggml::Allocator & owner, std::span<const std::byte> bytes);
    // Sets every byte of its values to zero.
    void zero(ggml::Buffer & owner);

    // These need memory: that of a compiled graph or of a TensorSet. floats()
    // is for f32, integers() for i32: an Error for another type or a tensor that
    // is not contiguous.
    std::vector<std::byte> read(std::size_t offset, std::size_t count) const;
    Result<std::vector<float>> floats() const;
    Result<std::vector<std::int32_t>> integers() const;

    // How ggml describes the node. The views live as long as the tensor.
    std::uintptr_t identity() const { return std::bit_cast<std::uintptr_t>(tensor_); }
    std::string_view name() const;
    std::string_view type_name() const;
    std::string_view operation() const;
    std::array<std::size_t, 4> strides() const;
    // The bytes from one element to the next along `axis`.
    std::size_t stride(Axis axis) const;
    std::size_t view_offset() const;
    std::optional<Tensor> view_source() const;
    // One past the last source that is set.
    int sources() const;
    std::optional<Tensor> source(int index) const;
    std::span<const std::int32_t> parameters() const;

private:
    Tensor wrap(ggml_tensor * tensor) const { return {context_, tensor}; }
    // Whether its values can be read as `type`.
    Result<void> readable(ElementType type) const;

    ggml_context * context_;  // borrowed from a ggml::Context; new nodes go there
    ggml_tensor * tensor_;    // borrowed from a ggml::Context
};

}  // namespace luci
