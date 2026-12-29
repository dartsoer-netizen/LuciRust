#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/file_tensor.h>
#include <luci/graph/shape.h>

#include <string>
#include <utility>
#include <vector>

namespace luci {

// How the values of a tensor are made from those of the file.
enum class Encoding {
    // The bytes of the sources, one after another.
    copy,
    // The f32 values of the sources, one after another, as q8_0.
    q8_0,
};

// One tensor of a TensorSet that is filled from a weight file.
class TensorRecipe {
public:
    TensorRecipe(std::string name, ElementType type, const Shape & shape,
                 std::vector<FileTensor> sources, Encoding encoding)
        : name_(std::move(name)),
          type_(type),
          shape_(shape),
          sources_(std::move(sources)),
          encoding_(encoding) {}

    const std::string & name() const { return name_; }
    ElementType type() const { return type_; }
    const Shape & shape() const { return shape_; }
    const std::vector<FileTensor> & sources() const { return sources_; }
    Encoding encoding() const { return encoding_; }

private:
    std::string name_;
    ElementType type_;
    Shape shape_;
    std::vector<FileTensor> sources_;
    Encoding encoding_;
};

}  // namespace luci
