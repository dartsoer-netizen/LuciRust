#pragma once

#include <luci/graph/compiled_graph.h>
#include <luci/graph/element_type.h>
#include <luci/graph/ggml/device.h>
#include <luci/graph/graph.h>
#include <luci/graph/persistent_tensor.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>
#include <luci/graph/state_set.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/tensor_spec.h>
#include <luci/graph/weight_file.h>

#include <memory>
#include <span>
#include <string_view>
#include <utility>

namespace luci {

// A device that computes graphs. It must outlive what it makes.
// It may be moved: what it made borrows the device, which stays where it is.
class Backend {
public:
    static Result<Backend> cpu();
    // The first GPU. An Error in a build without a GPU backend.
    static Result<Backend> gpu();

    explicit Backend(ggml::Device device)
        : device_(std::make_unique<ggml::Device>(std::move(device))) {}

    DeviceKind kind() const { return device_->kind(); }
    // Allocates the memory of `graph` on this device. The tensors of the graph
    // stay valid: they are now those of the result.
    Result<CompiledGraph> compile(Graph graph);
    Result<PersistentTensor> persistent(const Shape & shape,
                                               ElementType type = ElementType::f32,
                                               std::string_view name = {});
    // A set of zeroed states in one buffer, in the order of `specs`.
    Result<StateSet> zeros(std::span<const TensorSpec> specs);
    // Bytes of memory the device has free now. The CPU reports all of its memory.
    std::size_t free_memory() const { return device_->free_memory(); }
    // A set of the tensors of `recipes`, in their order, filled from `file`.
    Result<TensorSet> load(WeightFile & file, std::span<const TensorRecipe> recipes);
private:
    // A tensor without memory in `context` for each spec.
    static std::vector<Tensor> describe(const ggml::Context & context,
                                        std::span<const TensorSpec> specs);
    // Device memory for every tensor of `context`. `what` names them in the Error.
    Result<ggml::Buffer> buffer(const ggml::Context & context, std::string_view what) const;

    std::unique_ptr<ggml::Device> device_;  // on the heap: CompiledGraph borrows it
};

}  // namespace luci
