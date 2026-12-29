#pragma once

#include <luci/graph/operation.h>

namespace luci::inkling2::ops {

// The norm of stream and message and the down matrix of a loop controller in
// one. Sources: the stream [H, T] or [H, T, N], the message of the same size,
// the down matrix [2H, rank] (q8_0).
class ControllerDown : public Operation {
public:
    explicit ControllerDown(float epsilon) : epsilon_(epsilon) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    float epsilon_;
};

// The gate and forget matrix of a loop controller and the blend of stream and
// message in one. Sources: the stream, the message, the matrix [rank, 2H]
// (q8_0), the result of ControllerDown.
class ControllerBlend : public Operation {
public:
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;
};

}  // namespace luci::inkling2::ops
