#pragma once

#include <memory>

// ggml types are only declared here, so that no public header of graph/
// includes ggml.
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;

namespace luci {

class ContextDeleter {
public:
    void operator()(ggml_context * context) const;
};

class BackendDeleter {
public:
    void operator()(ggml_backend * backend) const;
};

class BufferDeleter {
public:
    void operator()(ggml_backend_buffer * buffer) const;
};

using ContextHandle = std::unique_ptr<ggml_context, ContextDeleter>;
using BackendHandle = std::unique_ptr<ggml_backend, BackendDeleter>;
using BufferHandle = std::unique_ptr<ggml_backend_buffer, BufferDeleter>;

}  // namespace luci
