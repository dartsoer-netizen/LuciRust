#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <span>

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
        for (auto i = 1 + sizeof...(Rest); i < sizes_.size(); ++i) {
            sizes_[i] = 1;
        }
    }

    std::span<const std::int64_t, 4> sizes() const { return sizes_; }
    std::int64_t elements() const { return sizes_[0] * sizes_[1] * sizes_[2] * sizes_[3]; }
    bool operator==(const Shape &) const = default;

private:
    std::array<std::int64_t, 4> sizes_;
};

}  // namespace luci
