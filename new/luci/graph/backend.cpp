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
    Result<ggml::Allocator> memory = graph.allocate(*device_);
    if (!memory) {
        return memory.error();
    }
    return CompiledGraph(std::move(graph), std::move(*memory), *device_);
}

Result<PersistentTensor> Backend::persistent(const Shape & shape, ElementType type,
                                             std::string_view name) {
    const TensorSpec spec(std::string(name), shape, type);
    Result<StateSet> memory = zeros({&spec, 1});
    if (!memory) {
        return memory.error();
    }
    return PersistentTensor(std::move(*memory));
}

std::vector<Tensor> Backend::describe(const ggml::Context & context,
                                     std::span<const TensorSpec> specs) {
    std::vector<Tensor> tensors;
    for (const TensorSpec & spec : specs) {
        tensors.push_back(context.tensor(spec.shape(), spec.type()).named(spec.name()));
    }
    return tensors;
}

Result<ggml::Buffer> Backend::buffer(const ggml::Context & context, std::string_view what) const {
    Result<ggml::Buffer> memory = device_->buffer(context);
    if (!memory) {
        return Error("cannot allocate the memory of the " + std::string(what) + ": " +
                     memory.error().message());
    }
    return memory;
}

Result<StateSet> Backend::zeros(std::span<const TensorSpec> specs) {
    ggml::Context context(specs.size(), 0);
    std::vector<StateTensor> states;
    for (const TensorSpec & spec : specs) {
        states.emplace_back(context, spec);
    }
    Result<ggml::Buffer> memory = buffer(context, "tensors");
    if (!memory) {
        return memory.error();
    }
    memory->clear();
    return StateSet(std::move(context), std::move(*memory), std::move(states));
}

Result<TensorSet> Backend::load(WeightFile & file, std::span<const TensorRecipe> recipes) {
    std::vector<TensorSpec> specs;
    for (const TensorRecipe & recipe : recipes) {
        specs.emplace_back(recipe.name(), recipe.shape(), recipe.type());
    }
    ggml::Context context(specs.size(), 0);
    const std::vector<Tensor> tensors = describe(context, specs);
    Result<ggml::Buffer> memory = buffer(context, "weights");
    if (!memory) {
        return memory.error();
    }
    TensorFiller filler(file, *memory);
    std::vector<StoredTensor> stored;
    // describe() gave one tensor per recipe, in their order.
    auto tensor = tensors.begin();
    for (const TensorRecipe & recipe : recipes) {
        if (const Result<void> filled = filler.fill(*tensor, recipe); !filled) {
            return filled.error();
        }
        stored.emplace_back(*tensor);
        ++tensor;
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
