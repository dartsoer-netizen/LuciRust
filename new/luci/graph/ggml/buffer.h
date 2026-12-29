#pragma once

#include <cstddef>
#include <memory>

struct ggml_backend_buffer;

namespace luci::ggml {

// Wraps a ggml_backend_buffer: memory on a device.
class Buffer {
public:
    explicit Buffer(ggml_backend_buffer * buffer) : buffer_(buffer) {}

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

    std::unique_ptr<ggml_backend_buffer, Deleter> buffer_;
};

}  // namespace luci::ggml
