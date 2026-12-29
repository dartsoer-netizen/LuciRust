#include <luci/graph/graph.h>

#include <ggml-backend.h>
#include <ggml.h>

namespace luci {

Graph::Graph(std::size_t capacity)
    : context_(ggml_init({
          .mem_size = ggml_tensor_overhead() * capacity +
                      ggml_graph_overhead_custom(capacity, false),
          .mem_buffer = nullptr,
          .no_alloc = true,
      })),
      graph_(ggml_new_graph_custom(context_.get(), capacity, false)) {}

Tensor Graph::input(const Shape & shape) {
    const auto sizes = shape.sizes();
    return {context_.get(), ggml_new_tensor_4d(context_.get(), GGML_TYPE_F32, sizes[0],
                                               sizes[1], sizes[2], sizes[3])};
}

void Graph::expand(const Tensor & result) {
    result.expand_into(graph_);
}

bool Graph::made(const Tensor & tensor) const {
    return tensor.made_in(context_.get());
}

bool Graph::computes(const Tensor & tensor) const {
    return tensor.is_node_of(graph_);
}

ggml_backend_buffer * Graph::allocate(ggml_backend * backend) {
    return ggml_backend_alloc_ctx_tensors(context_.get(), backend);
}

int Graph::run(ggml_backend * backend) {
    return ggml_backend_graph_compute(backend, graph_);
}

}  // namespace luci
