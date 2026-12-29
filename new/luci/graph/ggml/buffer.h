#pragma once

#include <luci/graph/result.h>

#include <cstddef>
#include <memory>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;

namespace luci::ggml {

// Wraps a ggml_backend_buffer: memory on a device.
class Buffer {
public:
    // One buffer on `backend` for every tensor of `context`, both lent by their
    // wrappers.
    static Result<Buffer> allocate(ggml_context * context, ggml_backend * backend);

    // Fills the whole buffer with zeros.
    void clear();
    // Whether `buffer` is the one this owns.
    bool holds(const ggml_backend_buffer * buffer) const { return buffer == buffer_.get(); }
    std::size_t size() const;

private:
    class Deleter {
    public:
        void operator()(ggml_backend_buffer * buffer) const;
    };

    using Handle = std::unique_ptr<ggml_backend_buffer, Deleter>;

    explicit Buffer(Handle buffer) : buffer_(std::move(buffer)) {}

    Handle buffer_;
};

}  // namespace luci::ggml
