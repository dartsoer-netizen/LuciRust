#pragma once

#include <luci/graph/tensor.h>
#include <luci/inkling2/ops/convolution.h>

#include <cstdint>
#include <span>

namespace luci::inkling2::ops {

// Whether the router adds a bias before it selects.
enum class RouterBias { given, none };

// The experts of each token and their weights. Sources: the logits [E, T] of
// the q8_0 router matrix, with a bias that one. The result is i32 [used, T, 2]:
// the ids, then the f32 weights.
class Router {
public:
    Router(RouterBias bias, int used, float scale) : bias_(bias), used_(used), scale_(scale) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    RouterBias bias_;
    int used_;
    float scale_;
};

// The same where the fused router is not used, in two kernels: the ids of the
// experts, i32 [used, T], from the logits [E, T] and with a bias that one.
class TopIds {
public:
    TopIds(RouterBias bias, int used) : bias_(bias), used_(used) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    RouterBias bias_;
    int used_;
};

// The f32 weights [used, T] of those experts. Sources: the logits, the ids.
class TopWeights {
public:
    explicit TopWeights(float scale) : scale_(scale) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float scale_;
};

// The weighted sum of the chosen experts, f32 [H, T], for one device. Sources:
// the expert outputs, their weights, their ids.
class MaskedSum {
public:
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;
};

// The SITU gate of the experts. Source: the product with gate_up.
class Situ {
public:
    Situ(float beta, float linear_beta) : beta_(beta), linear_beta_(linear_beta) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    float beta_;
    float linear_beta_;
};

// The weighted sum of the experts, its convolution and the residual, for one
// token on one device. Sources: the expert outputs, their weights, their ids,
// the static taps, the conv state, the residual. `others` are all but the conv
// state.
class ExpertSum {
public:
    explicit ExpertSum(const Channels & channels) : channels_(channels) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others,
                const WritableTensor & state) const;

private:
    Channels channels_;
};

// The soft cap of the logits, for the first `rows` of the vocabulary.
class SoftCap {
public:
    SoftCap(std::int64_t rows, float cap) : rows_(rows), cap_(cap) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others) const;

private:
    std::int64_t rows_;
    float cap_;
};

}  // namespace luci::inkling2::ops
