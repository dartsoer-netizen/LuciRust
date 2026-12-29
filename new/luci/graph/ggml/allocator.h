#pragma once

#include <luci/graph/ggml/compute_graph.h>

#include <cstddef>
#include <memory>

struct ggml_backend_buffer_type;
struct ggml_gallocr;

namespace luci::ggml {

// Wraps a ggml_gallocr: the memory of one graph, in which nodes that do not
// live at the same time share space. Made by Device.
class Allocator {
public:
    // Gives every tensor of `graph` its address, in memory of `type`, which a
    // Device lends.
    static Result<Allocator> make(ggml_backend_buffer_type * type, ComputeGraph & graph);

    // Bytes allocated.
    std::size_t size() const;

private:
    class Deleter {
    public:
        void operator()(ggml_gallocr * allocator) const;
    };
    using Handle = std::unique_ptr<ggml_gallocr, Deleter>;

    explicit Allocator(Handle allocator) : allocator_(std::move(allocator)) {}

    Handle allocator_;
};

}  // namespace luci::ggml
