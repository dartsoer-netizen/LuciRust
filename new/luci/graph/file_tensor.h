#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/shape.h>

#include <cstddef>
#include <string>
#include <utility>

namespace luci {

// Where one tensor of a weight file is, and what it holds.
class FileTensor {
public:
    FileTensor(std::string name, ElementType type, const Shape & shape, std::size_t offset,
               std::size_t bytes)
        : name_(std::move(name)), type_(type), shape_(shape), offset_(offset), bytes_(bytes) {}

    const std::string & name() const { return name_; }
    ElementType type() const { return type_; }
    const Shape & shape() const { return shape_; }
    // From the start of the file.
    std::size_t offset() const { return offset_; }
    std::size_t bytes() const { return bytes_; }

private:
    std::string name_;
    ElementType type_;
    Shape shape_;
    std::size_t offset_;
    std::size_t bytes_;
};

}  // namespace luci
