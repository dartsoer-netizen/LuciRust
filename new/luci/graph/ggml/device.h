#pragma once

#include <luci/graph/ggml/allocator.h>
#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/compute_graph.h>
#include <luci/graph/ggml/context.h>

#include <memory>
#include <optional>
#include <string_view>

struct ggml_backend;

namespace luci::ggml {

// Wraps a ggml_backend: an open device.
class Device {
public:
    explicit Device(ggml_backend * backend) : backend_(backend) {}

    static std::optional<Device> cpu();
    static bool has_gpu();
    // The first GPU.
    static std::optional<Device> gpu();

    // One buffer for every tensor of `context`.
    std::optional<Buffer> buffer(const Context & context) const {
        return context.allocate_on(backend_.get());
    }
    std::optional<Allocator> allocator() const;
    // Computes the graph. Why it failed, or nothing.
    std::optional<std::string_view> run(const ComputeGraph & graph) const {
        return graph.compute_on(backend_.get());
    }

private:
    class Deleter {
    public:
        void operator()(ggml_backend * backend) const;
    };

    static std::optional<Device> opened(ggml_backend * backend);

    std::unique_ptr<ggml_backend, Deleter> backend_;
};

}  // namespace luci::ggml
