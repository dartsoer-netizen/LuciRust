#pragma once

#include <luci/graph/ggml/context.h>
#include <luci/graph/shape.h>
#include <luci/graph/state_set.h>
#include <luci/graph/writable_tensor.h>

#include <utility>

namespace luci {

// A tensor with its own memory, for values that several graphs share and that
// stay between their runs. Made by Backend::persistent, filled with zeros.
// It owns the memory. Graphs that use it only borrow it, see StateSet.
class PersistentTensor {
public:
    explicit PersistentTensor(StateSet memory) : memory_(std::move(memory)) {}

    Shape shape() const { return memory_.tensors().front().shape(); }
    // Its handle for a graph, whose operations make their nodes in `context`.
    WritableTensor in(const ggml::Context & context) const {
        return WritableTensor(memory_.tensors().front(), context);
    }

private:
    StateSet memory_;  // of one tensor
};

}  // namespace luci
