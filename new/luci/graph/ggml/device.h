#pragma once

#include <luci/graph/device_kind.h>
#include <luci/graph/ggml/allocator.h>
#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/compute_graph.h>
#include <luci/graph/ggml/context.h>
#include <luci/graph/result.h>

#include <cstddef>
#include <memory>

struct ggml_backend;

namespace luci::ggml {

// Wraps a ggml_backend: an open device.
class Device {
public:
    static Result<Device> cpu();
    // The first GPU. An Error in a build without a GPU backend.
    static Result<Device> gpu();

    // One buffer for every tensor of `context`.
    Result<Buffer> buffer(const Context & context) const {
        return context.allocate_on(backend_.get());
    }
    // The memory of `graph` on this device.
    Result<Allocator> allocate(ComputeGraph & graph) const;
    DeviceKind kind() const;
    // Bytes free now.
    std::size_t free_memory() const;
    // Computes the graph.
    Result<void> run(ComputeGraph & graph) const {
        return graph.compute_on(backend_.get());
    }

private:
    class Deleter {
    public:
        void operator()(ggml_backend * backend) const;
    };

    using Handle = std::unique_ptr<ggml_backend, Deleter>;

    explicit Device(Handle backend) : backend_(std::move(backend)) {}
    static Result<Device> opened(ggml_backend * backend);

    Handle backend_;
};

}  // namespace luci::ggml
