#include <luci/graph/backend.h>

#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

namespace luci {

std::optional<CompiledGraph> Backend::compile(Graph graph) {
    if (graph.empty()) {
        error_ = Error("the graph has no nodes: nothing was expanded");
        return std::nullopt;
    }
    BufferHandle memory = graph.allocate(handle_.get());
    if (!memory) {
        error_ = Error("cannot allocate the memory of the graph");
        return std::nullopt;
    }
    return CompiledGraph(std::move(graph), std::move(memory), handle_.get());
}

std::optional<PersistentTensor> Backend::persistent(const Shape & shape, ElementType type) {
    ContextHandle context(ggml_init({
        .mem_size = ggml_tensor_overhead(),
        .mem_buffer = nullptr,
        .no_alloc = true,
    }));
    ggml_tensor * tensor = Tensor::create(context.get(), shape, type);
    BufferHandle memory(ggml_backend_alloc_ctx_tensors(context.get(), handle_.get()));
    if (!memory) {
        error_ = Error("cannot allocate the memory of a persistent tensor");
        return std::nullopt;
    }
    ggml_backend_buffer_clear(memory.get(), 0);
    return PersistentTensor(std::move(context), std::move(memory), tensor);
}

std::optional<Backend> Devices::cpu() {
    return opened(BackendHandle(ggml_backend_cpu_init()));
}

std::optional<Backend> Devices::gpu() {
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (device == nullptr) {
        error_ = Error("there is no GPU, or this build has no GPU backend");
        return std::nullopt;
    }
    return opened(BackendHandle(ggml_backend_dev_init(device, nullptr)));
}

std::optional<Backend> Devices::opened(BackendHandle handle) {
    if (!handle) {
        error_ = Error("cannot open the backend");
        return std::nullopt;
    }
    return Backend(std::move(handle));
}

}  // namespace luci
