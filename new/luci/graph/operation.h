#pragma once

#include <luci/graph/tensor.h>

#include <span>

struct ggml_context;
struct ggml_tensor;

namespace luci {

// A node that Tensor has no method for. The ops/ of a model implement it, and
// Tensor::apply lends the handles of the sources for that one call.
class Operation {
public:
    virtual ~Operation() = default;
    // The node over `first` and `others`.
    Tensor over(const Tensor & first, std::span<const Tensor> others) const {
        return first.apply(*this, others);
    }
    // The new node over `sources`, made in `context`.
    virtual ggml_tensor * node(ggml_context * context,
                               std::span<ggml_tensor * const> sources) const = 0;
};

}  // namespace luci
