#include <luci/graph/ggml/buffer.h>

#include <ggml-backend.h>

namespace luci::ggml {

void Buffer::clear() {
    ggml_backend_buffer_clear(buffer_.get(), 0);
}

std::size_t Buffer::size() const {
    return ggml_backend_buffer_get_size(buffer_.get());
}

void Buffer::Deleter::operator()(ggml_backend_buffer * buffer) const {
    ggml_backend_buffer_free(buffer);
}

}  // namespace luci::ggml
