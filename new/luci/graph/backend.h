#pragma once

#include <luci/graph/compiled_graph.h>
#include <luci/graph/element_type.h>
#include <luci/graph/error.h>
#include <luci/graph/graph.h>
#include <luci/graph/handles.h>
#include <luci/graph/persistent_tensor.h>
#include <luci/graph/shape.h>

#include <optional>
#include <utility>

namespace luci {

// A device that computes graphs. Made by Devices. It must outlive what it makes.
class Backend {
public:
    // Allocates the memory of `graph` on this device. The tensors of the graph
    // stay valid: they are now those of the result.
    std::optional<CompiledGraph> compile(Graph graph);
    std::optional<PersistentTensor> persistent(const Shape & shape,
                                               ElementType type = ElementType::f32);
    const Error & error() const { return error_; }

private:
    explicit Backend(BackendHandle handle) : handle_(std::move(handle)) {}

    BackendHandle handle_;
    Error error_;

    friend class Devices;
};

// Opens backends.
class Devices {
public:
    std::optional<Backend> cpu();
    // The first GPU. None in a build without a GPU backend.
    std::optional<Backend> gpu();
    const Error & error() const { return error_; }

private:
    std::optional<Backend> opened(BackendHandle handle);

    Error error_;
};

}  // namespace luci
