#pragma once

#include <luci/graph/ggml/context.h>
#include <luci/graph/shape.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_set.h>

#include <utility>

namespace luci {

// A tensor with its own memory, for values that several graphs share and that
// stay between their runs. Made by Backend::persistent, filled with zeros.
// It owns the memory. Graphs that use it only borrow it, see TensorSet.
class PersistentTensor {
public:
    explicit PersistentTensor(TensorSet memory) : memory_(std::move(memory)) {}

    Shape shape() const { return memory_.tensors().front().shape(); }
    // Its handle for a graph, whose operations make their nodes in `context`.
    Tensor in(const ggml::Context & context) const {
        return memory_.tensors().front().in(context);
    }

private:
    TensorSet memory_;  // of one tensor
};

}  // namespace luci
