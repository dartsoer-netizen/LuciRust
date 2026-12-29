#pragma once

#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/context.h>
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
    // `tensor` is a tensor of `context` with its memory in `memory`.
    PersistentTensor(ggml::Context context, ggml::Buffer memory, const Tensor & tensor)
        : context_(std::move(context)), memory_(std::move(memory)), tensor_(tensor) {}

    Shape shape() const { return tensor_.shape(); }
    // Its handle for a graph, whose operations make their nodes in `context`.
    Tensor in(const ggml::Context & context) const { return context.adopt(tensor_); }

private:
    ggml::Context context_;
    ggml::Buffer memory_;
    Tensor tensor_;  // borrows context_
};

}  // namespace luci
