#include <luci/graph/graph.h>

#include <luci/graph/compiled_graph.h>
#include <luci/graph/persistent_tensor.h>

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>

namespace luci {

Graph::Graph(std::size_t capacity)
    : context_(ggml_init({
          .mem_size = ggml_tensor_overhead() * capacity +
                      ggml_graph_overhead_custom(capacity, false),
          .mem_buffer = nullptr,
          .no_alloc = true,
      })),
      graph_(ggml_new_graph_custom(context_.get(), capacity, false)) {}

Tensor Graph::input(const Shape & shape, ElementType type) {
    const Tensor input(context_.get(), Tensor::create(context_.get(), shape, type));
    inputs_.push_back(input);
    return input;
}

Tensor Graph::use(const PersistentTensor & persistent) {
    return persistent.in(context_.get());
}

void Graph::expand(const Tensor & result) {
    result.expand_into(graph_);
}

bool Graph::empty() const {
    return ggml_graph_n_nodes(graph_) == 0;
}

bool Graph::computes(const Tensor & tensor) const {
    return tensor.is_node_of(graph_);
}

bool Graph::takes(const Tensor & input) const {
    return std::ranges::any_of(inputs_, [&](const Tensor & own) { return own.same(input); });
}

bool Graph::fed_by(std::span<const Feed> feeds) const {
    return std::ranges::all_of(inputs_, [&](const Tensor & input) {
        return std::ranges::any_of(feeds, [&](const Feed & feed) { return feed.is_for(input); });
    });
}

BufferHandle Graph::allocate(ggml_backend * backend) {
    return BufferHandle(ggml_backend_alloc_ctx_tensors(context_.get(), backend));
}

int Graph::run(ggml_backend * backend) {
    return ggml_backend_graph_compute(backend, graph_);
}

}  // namespace luci
