#include <luci/graph/backend.h>

#include <luci/graph/tensor_filler.h>

#include <string>
#include <vector>

namespace luci {

Result<CompiledGraph> Backend::compile(Graph graph) {
    if (graph.nodes().empty()) {
        return Error("the graph has no nodes: nothing was expanded");
    }
    if (!graph.holds_inputs()) {
        return Error("an input is not in the graph: nothing uses it");
    }
    Result<ggml::Allocator> memory = device_->allocator();
    if (!memory || !graph.allocate(*memory)) {
        return Error("cannot allocate the memory of the graph");
    }
    return CompiledGraph(std::move(graph), std::move(*memory), *device_);
}

Result<PersistentTensor> Backend::persistent(const Shape & shape, ElementType type,
                                             std::string_view name) {
    const TensorSpec spec(std::string(name), shape, type);
    Result<TensorSet> memory = zeros({&spec, 1});
    if (!memory) {
        return memory.error();
    }
    return PersistentTensor(std::move(*memory));
}

Result<TensorSet> Backend::zeros(std::span<const TensorSpec> specs) {
    ggml::Context context(specs.size(), 0);
    std::vector<Tensor> tensors;
    for (const TensorSpec & spec : specs) {
        tensors.push_back(context.tensor(spec.shape(), spec.type()).named(spec.name()));
    }
    Result<ggml::Buffer> memory = device_->buffer(context);
    if (!memory) {
        return Error("cannot allocate the memory of the tensors");
    }
    memory->clear();
    std::vector<StoredTensor> stored(tensors.begin(), tensors.end());
    return TensorSet(std::move(context), std::move(*memory), std::move(stored));
}

Result<TensorSet> Backend::load(WeightFile & file, std::span<const TensorRecipe> recipes) {
    ggml::Context context(recipes.size(), 0);
    std::vector<Tensor> tensors;
    for (const TensorRecipe & recipe : recipes) {
        tensors.push_back(context.tensor(recipe.shape(), recipe.type()).named(recipe.name()));
    }
    Result<ggml::Buffer> memory = device_->buffer(context);
    if (!memory) {
        return Error("cannot allocate the memory of the weights");
    }
    TensorFiller filler(file, *memory);
    std::vector<StoredTensor> stored;
    for (std::size_t i = 0; i < recipes.size(); ++i) {
        if (const Result<void> filled = filler.fill(tensors[i], recipes[i]); !filled) {
            return filled.error();
        }
        stored.emplace_back(tensors[i]);
    }
    return TensorSet(std::move(context), std::move(*memory), std::move(stored));
}

Result<Backend> Backend::cpu() {
    Result<ggml::Device> device = ggml::Device::cpu();
    if (!device) {
        return device.error();
    }
    return Backend(std::move(*device));
}

Result<Backend> Backend::gpu() {
    Result<ggml::Device> device = ggml::Device::gpu();
    if (!device) {
        return device.error();
    }
    return Backend(std::move(*device));
}

}  // namespace luci
