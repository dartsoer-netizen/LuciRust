#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/ggml/context.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <string_view>
#include <vector>

namespace luci {

// A weight: a tensor that has its memory outside any graph and that graphs only
// read. It borrows the TensorSet that
// holds it (in Rust a borrow with its lifetime). Graphs use it with Graph::use.
class StoredTensor {
public:
    explicit StoredTensor(const Tensor & tensor) : tensor_(tensor) {}

    std::string_view name() const { return tensor_.name(); }
    std::string_view type_name() const { return tensor_.type_name(); }
    bool holds(ElementType type) const { return tensor_.holds(type); }
    Shape shape() const { return tensor_.shape(); }
    std::size_t bytes() const { return tensor_.bytes(); }
    // `count` bytes of its values from `offset`, copied from the device.
    std::vector<std::byte> read(std::size_t offset, std::size_t count) const {
        return tensor_.read(offset, count);
    }
    // Its handle for a graph, whose operations make their nodes in `context`.
    Tensor in(const ggml::Context & context) const { return context.adopt(tensor_); }

private:
    Tensor tensor_;  // borrows the context of the TensorSet
};

}  // namespace luci
