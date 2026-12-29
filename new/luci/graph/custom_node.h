#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/shape.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace luci {

// What a custom node is, apart from its sources: a node whose kernel a model
// added to the vendored library. Tensor::custom makes it.
class CustomNode {
public:
    // The words of a node's parameters. The first one is the kernel number.
    static constexpr std::size_t words = 16;

    // `operation` is the library's number of the operation that holds the
    // kernels, `kernel` the number of this one.
    CustomNode(std::int32_t operation, std::int32_t kernel, ElementType type,
               const Shape & shape)
        : operation_(operation), type_(type), shape_(shape), parameters_{kernel} {}

    // Sets the parameter at `index`, from 1.
    CustomNode & integer(std::size_t index, std::int32_t value) {
        parameters_.at(index) = value;
        return *this;
    }
    CustomNode & real(std::size_t index, float value) {
        return integer(index, std::bit_cast<std::int32_t>(value));
    }
    // The same for a kernel that names its parameters in an enum.
    template <class Parameter>
        requires std::is_enum_v<Parameter>
    CustomNode & integer(Parameter parameter, std::int32_t value) {
        return integer(static_cast<std::size_t>(parameter), value);
    }
    template <class Parameter>
        requires std::is_enum_v<Parameter>
    CustomNode & real(Parameter parameter, float value) {
        return real(static_cast<std::size_t>(parameter), value);
    }

    std::int32_t operation() const { return operation_; }
    ElementType type() const { return type_; }
    const Shape & shape() const { return shape_; }
    std::span<const std::int32_t, words> parameters() const { return parameters_; }

private:
    std::int32_t operation_;
    ElementType type_;
    Shape shape_;
    std::array<std::int32_t, words> parameters_;
};

}  // namespace luci
