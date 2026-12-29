#pragma once

#include <luci/graph/compiled_graph.h>
#include <luci/graph/element_type.h>
#include <luci/graph/error.h>
#include <luci/graph/ggml/device.h>
#include <luci/graph/graph.h>
#include <luci/graph/persistent_tensor.h>
#include <luci/graph/shape.h>

#include <optional>
#include <string_view>
#include <utility>

namespace luci {

// A device that computes graphs. Made by Devices. It must outlive what it makes,
// and must not be moved while a CompiledGraph borrows it.
class Backend {
public:
    explicit Backend(ggml::Device device) : device_(std::move(device)) {}

    // Allocates the memory of `graph` on this device. The tensors of the graph
    // stay valid: they are now those of the result.
    std::optional<CompiledGraph> compile(Graph graph);
    std::optional<PersistentTensor> persistent(const Shape & shape,
                                               ElementType type = ElementType::f32,
                                               std::string_view name = {});
    const Error & error() const { return error_; }

private:
    ggml::Device device_;
    Error error_;
};

// Opens backends.
class Devices {
public:
    std::optional<Backend> cpu();
    // The first GPU. None in a build without a GPU backend.
    std::optional<Backend> gpu();
    const Error & error() const { return error_; }

private:
    std::optional<Backend> opened(std::optional<ggml::Device> device);

    Error error_;
};

}  // namespace luci
