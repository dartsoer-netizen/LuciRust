#include <luci/graph/ggml/allocator.h>

#include <ggml-alloc.h>

namespace luci::ggml {

std::size_t Allocator::size() const {
    return ggml_gallocr_get_buffer_size(allocator_.get(), 0);
}

void Allocator::Deleter::operator()(ggml_gallocr * allocator) const {
    ggml_gallocr_free(allocator);
}

}  // namespace luci::ggml
