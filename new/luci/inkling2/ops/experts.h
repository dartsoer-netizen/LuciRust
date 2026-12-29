#pragma once

#include <luci/graph/operation.h>
#include <luci/inkling2/ops/convolution.h>

#include <cstdint>

namespace luci::inkling2::ops {

// Whether the router adds a bias before it selects.
enum class RouterBias { given, none };

// The experts of each token and their weights. Sources: the logits [E, T] of
// the q8_0 router matrix, with a bias that one. The result is i32 [used, T, 2]:
// the ids, then the f32 weights.
class Router : public Operation {
public:
    Router(RouterBias bias, int used, float scale) : bias_(bias), used_(used), scale_(scale) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    RouterBias bias_;
    int used_;
    float scale_;
};

// The SITU gate of the experts. Source: the product with gate_up.
class Situ : public Operation {
public:
    Situ(float beta, float linear_beta) : beta_(beta), linear_beta_(linear_beta) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    float beta_;
    float linear_beta_;
};

// The weighted sum of the experts, its convolution and the residual, for one
// token on one device. Sources: the expert outputs, their weights, their ids,
// the static taps, the conv state, the residual.
class ExpertSum : public Operation {
public:
    explicit ExpertSum(const Channels & channels) : channels_(channels) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    Channels channels_;
};

// The soft cap of the logits, for the first `rows` of the vocabulary.
class SoftCap : public Operation {
public:
    SoftCap(std::int64_t rows, float cap) : rows_(rows), cap_(cap) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    std::int64_t rows_;
    float cap_;
};

}  // namespace luci::inkling2::ops
