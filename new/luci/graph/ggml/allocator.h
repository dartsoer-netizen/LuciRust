#pragma once

#include <luci/graph/ggml/compute_graph.h>

#include <cstddef>
#include <memory>

struct ggml_gallocr;

namespace luci::ggml {

// Wraps a ggml_gallocr: the memory of one graph, in which nodes that do not
// live at the same time share space. Made by Device.
class Allocator {
public:
    explicit Allocator(ggml_gallocr * allocator) : allocator_(allocator) {}

    // Gives every tensor of `graph` its address. Call it once.
    Result<void> place(const ComputeGraph & graph) { return graph.place_with(allocator_.get()); }
    // Bytes allocated.
    std::size_t size() const;

private:
    class Deleter {
    public:
        void operator()(ggml_gallocr * allocator) const;
    };

    std::unique_ptr<ggml_gallocr, Deleter> allocator_;
};

}  // namespace luci::ggml
