#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <functional>

namespace luci {

// A dimension of a Shape: x is the contiguous one.
enum class Axis { x, y, z, w };

// Sizes of a tensor in ggml order: the first one is contiguous in memory.
// There are always four; the ones not given are 1.
class Shape {
public:
    template <std::convertible_to<std::int64_t>... Rest>
        requires(sizeof...(Rest) < 4)
    explicit Shape(std::int64_t first, Rest... rest)
        : sizes_{first, static_cast<std::int64_t>(rest)...} {
        for (std::int64_t & size : std::span(sizes_).subspan(1 + sizeof...(Rest))) {
            size = 1;
        }
    }

    std::array<std::int64_t, 4> sizes() const { return sizes_; }
    std::int64_t size(Axis axis) const { return sizes_.at(static_cast<std::size_t>(axis)); }
    std::int64_t elements() const {
        return std::accumulate(sizes_.begin(), sizes_.end(), std::int64_t{1}, std::multiplies<>());
    }
    bool operator==(const Shape &) const = default;

private:
    std::array<std::int64_t, 4> sizes_;
};

}  // namespace luci
