#pragma once

#include <luci/graph/tensor.h>

#include <cstdint>

namespace luci::inkling2::ops {

// The stream and the loop message of the same size, [H, T] or [H, T, N].
class LoopInput {
public:
    LoopInput(const Tensor & stream, const Tensor & message)
        : stream_(stream), message_(message) {}
    const Tensor & stream() const { return stream_; }
    const Tensor & message() const { return message_; }

private:
    Tensor stream_;
    Tensor message_;
};

// The norm of stream and message and the down matrix of a loop controller in
// one. The down matrix is [2H, rank] (q8_0).
class ControllerDown {
public:
    explicit ControllerDown(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const LoopInput & input, const Tensor & down_matrix) const;

private:
    enum class Parameter : std::uint8_t { epsilon = 1 };

    float epsilon_;
};

// The gate and forget matrix of a loop controller and the blend of stream and
// message in one. The matrix is [rank, 2H] (q8_0), `down` the result of
// ControllerDown.
class ControllerBlend {
public:
    Tensor over(const LoopInput & input, const Tensor & gate_forget_matrix,
                const Tensor & down) const;
};

// Where ControllerDown is not used: the norms of stream and message in one
// vector of 2H, for a product with the down matrix.
class ControllerNorm {
public:
    explicit ControllerNorm(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const LoopInput & input) const;

private:
    enum class Parameter : std::uint8_t { epsilon = 1 };

    float epsilon_;
};

// Where ControllerBlend is not used: the blend and its RMS norm from the
// product with the gate and forget matrix [2H, ...] and the norm weight.
class ControllerApply {
public:
    explicit ControllerApply(float epsilon) : epsilon_(epsilon) {}
    Tensor over(const LoopInput & input, const Tensor & gate_forget,
                const Tensor & norm_weight) const;

private:
    enum class Parameter : std::uint8_t { epsilon = 1 };

    float epsilon_;
};

}  // namespace luci::inkling2::ops
