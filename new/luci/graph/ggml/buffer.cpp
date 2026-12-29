#include <luci/graph/ggml/buffer.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>

namespace luci::ggml {

Result<Buffer> Buffer::allocate(ggml_context * context, ggml_backend * backend) {
    Handle buffer(ggml_backend_alloc_ctx_tensors(context, backend));
    if (!buffer) {
        return Error("cannot allocate device memory");
    }
    return Buffer(std::move(buffer));
}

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
