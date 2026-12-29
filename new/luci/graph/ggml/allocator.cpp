#include <luci/graph/ggml/allocator.h>

#include <ggml-alloc.h>

namespace luci::ggml {

Result<Allocator> Allocator::make(ggml_backend_buffer_type * type, ComputeGraph & graph) {
    Handle allocator(ggml_gallocr_new(type));
    if (!allocator) {
        return Error("cannot make an allocator");
    }
    if (const Result<void> placed = graph.place_with(allocator.get()); !placed) {
        return placed.error();
    }
    return Allocator(std::move(allocator));
}

std::size_t Allocator::size() const {
    return ggml_gallocr_get_buffer_size(allocator_.get(), 0);
}

void Allocator::Deleter::operator()(ggml_gallocr * allocator) const {
    ggml_gallocr_free(allocator);
}

}  // namespace luci::ggml
