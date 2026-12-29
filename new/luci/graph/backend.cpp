#include <luci/graph/backend.h>

namespace luci {

std::optional<CompiledGraph> Backend::compile(Graph graph) {
    if (graph.nodes().empty()) {
        error_ = Error("the graph has no nodes: nothing was expanded");
        return std::nullopt;
    }
    if (!graph.holds_inputs()) {
        error_ = Error("an input is not in the graph: nothing uses it");
        return std::nullopt;
    }
    std::optional<ggml::Allocator> memory = device_.allocator();
    if (!memory || !graph.allocate(*memory)) {
        error_ = Error("cannot allocate the memory of the graph");
        return std::nullopt;
    }
    return CompiledGraph(std::move(graph), std::move(*memory), device_);
}

std::optional<PersistentTensor> Backend::persistent(const Shape & shape, ElementType type,
                                                    std::string_view name) {
    ggml::Context context(1, 0);
    const Tensor tensor = context.tensor(shape, type).named(name);
    std::optional<ggml::Buffer> memory = device_.buffer(context);
    if (!memory) {
        error_ = Error("cannot allocate the memory of a persistent tensor");
        return std::nullopt;
    }
    memory->clear();
    return PersistentTensor(std::move(context), std::move(*memory), tensor);
}

std::optional<Backend> Devices::cpu() {
    return opened(ggml::Device::cpu());
}

std::optional<Backend> Devices::gpu() {
    if (!ggml::Device::has_gpu()) {
        error_ = Error("there is no GPU, or this build has no GPU backend");
        return std::nullopt;
    }
    return opened(ggml::Device::gpu());
}

std::optional<Backend> Devices::opened(std::optional<ggml::Device> device) {
    if (!device) {
        error_ = Error("cannot open the backend");
        return std::nullopt;
    }
    return Backend(std::move(*device));
}

}  // namespace luci
