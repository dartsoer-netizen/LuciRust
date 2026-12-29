#include <luci/graph/tensor.h>

#include <luci/graph/custom_node.h>
#include <luci/graph/require.h>
#include <luci/graph/writable_tensor.h>
#include <luci/graph/ggml/buffer.h>

#include <luci/graph/ggml/type_map.h>

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <bit>
#include <iterator>
#include <string>

namespace luci {
void Tensor::expand_into(ggml_cgraph * graph) const {
    ggml_build_forward_expand(graph, tensor_);
}

Tensor Tensor::mul_mat(const Tensor & right) const {
    return wrap(ggml_mul_mat(context_, tensor_, right.tensor_));
}

Tensor Tensor::add(const Tensor & right) const {
    return wrap(ggml_add(context_, tensor_, right.tensor_));
}

Tensor Tensor::reshape(const Shape & shape) const {
    const auto [x, y, z, w] = shape.sizes();
    return wrap(ggml_reshape_4d(context_, tensor_, x, y, z, w));
}

Tensor Tensor::rows(const Tensor & indices) const {
    return wrap(ggml_get_rows(context_, tensor_, indices.tensor_));
}

Tensor Tensor::copy_to(const WritableTensor & target) const {
    return wrap(ggml_cpy(context_, tensor_, target.tensor().tensor_));
}

Tensor Tensor::slice(Axis axis, std::int64_t offset, std::int64_t count) const {
    const auto dimension = static_cast<std::size_t>(axis);
    std::array<std::int64_t, 4> sizes{tensor_->ne[0], tensor_->ne[1], tensor_->ne[2],
                                      tensor_->ne[3]};
    sizes.at(dimension) = count;
    const auto [x, y, z, w] = sizes;
    return wrap(ggml_view_4d(context_, tensor_, x, y, z, w, tensor_->nb[1], tensor_->nb[2],
                             tensor_->nb[3],
                             static_cast<std::size_t>(offset) * stride(axis)));
}

Tensor Tensor::cont() const {
    return wrap(ggml_cont(context_, tensor_));
}

Tensor Tensor::permute(Axis x, Axis y, Axis z, Axis w) const {
    return wrap(ggml_permute(context_, tensor_, static_cast<int>(x), static_cast<int>(y),
                             static_cast<int>(z), static_cast<int>(w)));
}

Tensor Tensor::mul(const Tensor & right) const {
    return wrap(ggml_mul(context_, tensor_, right.tensor_));
}

Tensor Tensor::rms_norm(float epsilon) const {
    return wrap(ggml_rms_norm(context_, tensor_, epsilon));
}

Tensor Tensor::rope_neox(const Tensor & positions, int dimensions, float base) const {
    // No context extension: scale 1, no extrapolation, attention factor 1.
    return wrap(ggml_rope_ext(context_, tensor_, positions.tensor_, nullptr, dimensions,
                              GGML_ROPE_TYPE_NEOX, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
}

Tensor Tensor::set_rows_of(const WritableTensor & target, const Tensor & rows) const {
    const Tensor into = target.tensor();
    return into.wrap(ggml_set_rows(into.context_, into.tensor_, tensor_, rows.tensor_));
}

Tensor Tensor::mul_mat_id(const Tensor & right, const Tensor & ids) const {
    return wrap(ggml_mul_mat_id(context_, tensor_, right.tensor_, ids.tensor_));
}

Tensor Tensor::view(const Shape & shape, std::size_t row, std::size_t offset) const {
    const auto [x, y, z, w] = shape.sizes();
    return wrap(ggml_view_2d(context_, tensor_, x, y, row, offset));
}

Tensor Tensor::view(const Shape & shape, std::size_t row, std::size_t plane,
                    std::size_t offset) const {
    const auto [x, y, z, w] = shape.sizes();
    return wrap(ggml_view_3d(context_, tensor_, x, y, z, row, plane, offset));
}

Tensor Tensor::concat(const Tensor & right, Axis axis) const {
    return wrap(ggml_concat(context_, tensor_, right.tensor_, static_cast<int>(axis)));
}

Tensor Tensor::argmax() const {
    return wrap(ggml_argmax(context_, tensor_));
}

Tensor Tensor::weighted_sum(const Tensor & weights) const {
    return wrap(ggml_ds4_moe_fused_combine_shared(context_, tensor_, weights.tensor_, nullptr));
}

Result<Tensor> Tensor::borrowed_into(ggml_context * context) const {
    if (tensor_->data == nullptr) {
        return Error("a tensor without memory cannot be borrowed");
    }
    constexpr std::uint32_t output = GGML_TENSOR_FLAG_OUTPUT;
    if (!ggml_is_contiguous(tensor_) ||
        (static_cast<std::uint32_t>(tensor_->flags) & output) == 0) {
        return Error("only a contiguous result can be borrowed");
    }
    ggml_tensor * alias = ggml_new_tensor_4d(context, tensor_->type, tensor_->ne[0],
                                             tensor_->ne[1], tensor_->ne[2], tensor_->ne[3]);
    alias->data = tensor_->data;
    alias->buffer = tensor_->buffer;
    return Tensor(context, alias);
}

Tensor Tensor::custom(const CustomNode & node, std::span<const NodeSource> others) const {
    static_assert(CustomNode::words * sizeof(std::int32_t) == GGML_MAX_OP_PARAMS);
    Require::that(others.size() < GGML_MAX_SRC);
    Require::that(node.operation() > GGML_OP_NONE && node.operation() < GGML_OP_COUNT);
    const auto [x, y, z, w] = node.shape().sizes();
    ggml_tensor * made =
        ggml_new_tensor_4d(context_, ggml::TypeMap::of(node.type()), x, y, z, w);
    made->op = static_cast<ggml_op>(node.operation());
    std::ranges::copy(node.parameters(), std::begin(made->op_params));
    made->src[0] = tensor_;
    std::ranges::transform(others, std::span(made->src).subspan(1).begin(),
                           [](const NodeSource & other) -> ggml_tensor * {
                               const Tensor * source = std::get_if<Tensor>(&other);
                               return source == nullptr ? nullptr : source->tensor_;
                           });
    return wrap(made);
}

Tensor Tensor::named(std::string_view name) {
    ggml_set_name(tensor_, std::string(name).c_str());
    return *this;
}

Shape Tensor::shape() const {
    return Shape(tensor_->ne[0], tensor_->ne[1], tensor_->ne[2], tensor_->ne[3]);
}

bool Tensor::holds(ElementType type) const {
    return tensor_->type == ggml::TypeMap::of(type);
}

bool Tensor::contiguous() const {
    return ggml_is_contiguous(tensor_);
}

std::size_t Tensor::bytes() const {
    return ggml_nbytes(tensor_);
}

std::uintptr_t Tensor::address() const {
    return std::bit_cast<std::uintptr_t>(tensor_->data);
}

void Tensor::keep() {
    ggml_set_output(tensor_);
    // ggml-alloc frees the memory of a view by the flag of its source. A source
    // with data is a persistent tensor, which is never freed.
    if (tensor_->view_src != nullptr && tensor_->view_src->data == nullptr) {
        ggml_set_output(tensor_->view_src);
    }
}

void Tensor::zero(ggml::Buffer & owner) {
    Require::that(owner.holds(tensor_->buffer));
    ggml_backend_tensor_memset(tensor_, 0, 0, ggml_nbytes(tensor_));
}

void Tensor::write(ggml::Buffer & owner, std::span<const std::byte> bytes,
                   std::size_t offset) {
    Require::that(owner.holds(tensor_->buffer));
    ggml_backend_tensor_set(tensor_, bytes.data(), offset, bytes.size());
}

// The allocator does not tell which tensors it placed.
void Tensor::write(ggml::Allocator &, std::span<const std::byte> bytes) {
    ggml_backend_tensor_set(tensor_, bytes.data(), 0, bytes.size());
}

std::vector<std::byte> Tensor::read(std::size_t offset, std::size_t count) const {
    std::vector<std::byte> bytes(count);
    ggml_backend_tensor_get(tensor_, bytes.data(), offset, count);
    return bytes;
}

Result<void> Tensor::readable(ElementType type) const {
    if (!holds(type)) {
        return Error("the tensor has another type than the one read");
    }
    if (!contiguous()) {
        return Error("the tensor is not contiguous");
    }
    return {};
}

Result<std::vector<float>> Tensor::floats() const {
    if (const Result<void> allowed = readable(ElementType::f32); !allowed) {
        return allowed.error();
    }
    std::vector<float> values(bytes() / sizeof(float));
    ggml_backend_tensor_get(tensor_, values.data(), 0, values.size() * sizeof(float));
    return values;
}

Result<std::vector<std::int32_t>> Tensor::integers() const {
    if (const Result<void> allowed = readable(ElementType::i32); !allowed) {
        return allowed.error();
    }
    std::vector<std::int32_t> values(bytes() / sizeof(std::int32_t));
    ggml_backend_tensor_get(tensor_, values.data(), 0, values.size() * sizeof(std::int32_t));
    return values;
}

std::string_view Tensor::name() const {
    return std::data(tensor_->name);
}

std::string_view Tensor::type_name() const {
    return ggml_type_name(tensor_->type);
}

std::string_view Tensor::operation() const {
    return ggml_op_desc(tensor_);
}

std::array<std::size_t, 4> Tensor::strides() const {
    return {tensor_->nb[0], tensor_->nb[1], tensor_->nb[2], tensor_->nb[3]};
}

std::size_t Tensor::stride(Axis axis) const {
    return strides().at(static_cast<std::size_t>(axis));
}

std::size_t Tensor::view_offset() const {
    return tensor_->view_offs;
}

std::optional<Tensor> Tensor::view_source() const {
    if (tensor_->view_src == nullptr) {
        return std::nullopt;
    }
    return wrap(tensor_->view_src);
}

int Tensor::sources() const {
    const auto slots = std::to_array(tensor_->src);
    const auto last = std::find_if(slots.rbegin(), slots.rend(),
                                   [](const ggml_tensor * slot) { return slot != nullptr; });
    return static_cast<int>(std::distance(last, slots.rend()));
}

std::optional<Tensor> Tensor::source(int index) const {
    ggml_tensor * found = std::to_array(tensor_->src).at(static_cast<std::size_t>(index));
    if (found == nullptr) {
        return std::nullopt;
    }
    return wrap(found);
}

std::span<const std::int32_t> Tensor::parameters() const {
    return tensor_->op_params;
}

}  // namespace luci
