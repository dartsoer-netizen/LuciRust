#pragma once

#include <luci/graph/handles.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>

#include <utility>

namespace luci {

// A tensor with its own memory, for values that several graphs share and that
// stay between their runs. Made by Backend::persistent, filled with zeros.
// It owns the memory. Graphs that use it only borrow it (in Rust a borrow with
// its lifetime): it must outlive every Graph and CompiledGraph that uses it,
// and those must be computed by the Backend that made it.
class PersistentTensor {
public:
    Shape shape() const { return in(context_.get()).shape(); }

private:
    PersistentTensor(ContextHandle context, BufferHandle memory, ggml_tensor * tensor)
        : context_(std::move(context)), memory_(std::move(memory)), tensor_(tensor) {}

    // This tensor as a handle whose operations make their nodes in `context`.
    Tensor in(ggml_context * context) const { return {context, tensor_}; }

    ContextHandle context_;
    BufferHandle memory_;
    ggml_tensor * tensor_;  // borrowed from context_

    friend class Backend;
    friend class Graph;
};

}  // namespace luci
