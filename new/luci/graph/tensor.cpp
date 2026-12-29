#include <luci/graph/tensor.h>

#include <ggml-backend.h>
#include <ggml.h>

namespace luci {

Tensor Tensor::mul_mat(const Tensor & right) const {
    return {context_, ggml_mul_mat(context_, tensor_, right.tensor_)};
}

Tensor Tensor::add(const Tensor & right) const {
    return {context_, ggml_add(context_, tensor_, right.tensor_)};
}

Tensor Tensor::reshape(const Shape & shape) const {
    const auto sizes = shape.sizes();
    return {context_,
            ggml_reshape_4d(context_, tensor_, sizes[0], sizes[1], sizes[2], sizes[3])};
}

Shape Tensor::shape() const {
    return Shape(tensor_->ne[0], tensor_->ne[1], tensor_->ne[2], tensor_->ne[3]);
}

bool Tensor::is_node_of(ggml_cgraph * graph) const {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == tensor_) {
            return true;
        }
    }
    return false;
}

void Tensor::expand_into(ggml_cgraph * graph) const {
    ggml_build_forward_expand(graph, tensor_);
}

void Tensor::upload(std::span<const float> values) const {
    ggml_backend_tensor_set(tensor_, values.data(), 0, values.size_bytes());
}

std::vector<float> Tensor::download() const {
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(tensor_)));
    ggml_backend_tensor_get(tensor_, values.data(), 0, ggml_nbytes(tensor_));
    return values;
}

}  // namespace luci
