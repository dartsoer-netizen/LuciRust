#include <luci/graph/ggml/context.h>
#include <luci/graph/ggml/type_map.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

namespace luci::ggml {

Context::Context(std::size_t tensors, std::size_t graph_capacity)
    : context_(ggml_init({
          .mem_size = ggml_tensor_overhead() * tensors +
                      (graph_capacity == 0 ? 0
                                           : ggml_graph_overhead_custom(graph_capacity, false)),
          .mem_buffer = nullptr,
          .no_alloc = true,
      })) {}

Tensor Context::tensor(const Shape & shape, ElementType type) const {
    const auto sizes = shape.sizes();
    return {context_.get(), ggml_new_tensor_4d(context_.get(), TypeMap::of(type), sizes[0],
                                               sizes[1], sizes[2], sizes[3])};
}

ComputeGraph Context::graph(std::size_t capacity) const {
    return {context_.get(), ggml_new_graph_custom(context_.get(), capacity, false)};
}

std::optional<Buffer> Context::allocate_on(ggml_backend * backend) const {
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context_.get(), backend);
    if (buffer == nullptr) {
        return std::nullopt;
    }
    return std::optional<Buffer>(std::in_place, buffer);
}

void Context::Deleter::operator()(ggml_context * context) const {
    ggml_free(context);
}

}  // namespace luci::ggml
