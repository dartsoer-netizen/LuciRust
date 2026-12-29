#pragma once

#include <luci/graph/tensor.h>

#include <span>

namespace luci::inkling2::ops {

// The norm of stream and message and the down matrix of a loop controller in
// one. Sources: the stream [H, T] or [H, T, N], the message of the same size,
// the down matrix [2H, rank] (q8_0).
class ControllerDown {
public:
    explicit ControllerDown(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float epsilon_;
};

// The gate and forget matrix of a loop controller and the blend of stream and
// message in one. Sources: the stream, the message, the matrix [rank, 2H]
// (q8_0), the result of ControllerDown.
class ControllerBlend {
public:
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;
};

// Where ControllerDown is not used: the norms of stream and message in one
// vector of 2H, for a product with the down matrix. Sources: the stream, the
// message.
class ControllerNorm {
public:
    explicit ControllerNorm(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float epsilon_;
};

// Where ControllerBlend is not used: the blend and its RMS norm from the
// product with the gate and forget matrix. Sources: the stream, the message,
// that product [2H, ...], the norm weight.
class ControllerApply {
public:
    explicit ControllerApply(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float epsilon_;
};

}  // namespace luci::inkling2::ops
