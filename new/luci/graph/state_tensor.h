#pragma once

#include <luci/graph/ggml/context.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>
#include <luci/graph/tensor_spec.h>

#include <cstddef>
#include <string_view>
#include <vector>

namespace luci {

// A tensor that has its memory outside any graph and that graphs may write,
// such as a KV cache. It borrows the StateSet that holds it.
class StateTensor {
public:
    // A new tensor of `context`, without memory: it is never one of a TensorSet.
    StateTensor(const ggml::Context & context, const TensorSpec & spec)
        : tensor_(context.tensor(spec.shape(), spec.type()).named(spec.name())) {}

    std::string_view name() const { return tensor_.name(); }
    std::string_view type_name() const { return tensor_.type_name(); }
    Shape shape() const { return tensor_.shape(); }
    std::size_t bytes() const { return tensor_.bytes(); }
    // `count` bytes of its values from `offset`, copied from the device.
    std::vector<std::byte> read(std::size_t offset, std::size_t count) const {
        return tensor_.read(offset, count);
    }
    // Its handle for a graph, whose operations make their nodes in `context`.
    Tensor in(const ggml::Context & context) const { return context.adopt(tensor_); }

private:
    Tensor tensor_;  // borrows the context of the StateSet
};

}  // namespace luci
