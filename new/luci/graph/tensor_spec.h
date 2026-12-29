#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/shape.h>

#include <cstddef>
#include <string>
#include <utility>

namespace luci {

// One tensor of a TensorSet that starts as zeros.
class TensorSpec {
public:
    TensorSpec(std::string name, const Shape & shape, ElementType type)
        : name_(std::move(name)), shape_(shape), type_(type) {}

    const std::string & name() const { return name_; }
    const Shape & shape() const { return shape_; }
    ElementType type() const { return type_; }
    // Bytes its values take on a device, without padding.
    std::size_t bytes() const;

private:
    std::string name_;
    Shape shape_;
    ElementType type_;
};

}  // namespace luci
