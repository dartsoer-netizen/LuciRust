#pragma once

#include <luci/graph/ggml/context.h>
#include <luci/graph/state_tensor.h>
#include <luci/graph/tensor.h>

namespace luci {

// A tensor of a graph that the graph may write. It is made from a StateTensor
// only, so no weight becomes a target of Tensor::copy_to or set_rows_of. A
// custom node writes sources too: the class that builds such a node takes each
// written one as a WritableTensor.
class WritableTensor {
public:
    // The handle of `state` for a graph that makes its nodes in `context`.
    WritableTensor(const StateTensor & state, const ggml::Context & context)
        : tensor_(state.in(context)) {}

    // To read it. It has the validity of this handle.
    Tensor tensor() const { return tensor_; }

private:
    Tensor tensor_;
};

}  // namespace luci
