#include <luci/graph/ggml/buffer.h>

#include <ggml-backend.h>

namespace luci::ggml {

void Buffer::clear() {
    ggml_backend_buffer_clear(buffer_.get(), 0);
}

void Buffer::Deleter::operator()(ggml_backend_buffer * buffer) const {
    ggml_backend_buffer_free(buffer);
}

}  // namespace luci::ggml
