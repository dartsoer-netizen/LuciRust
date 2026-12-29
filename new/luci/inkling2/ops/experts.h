#pragma once

#include <luci/graph/tensor.h>
#include <luci/inkling2/ops/convolution.h>

#include <cstdint>

namespace luci::inkling2::ops {

// The outputs of the chosen experts, their weights and their ids.
class ExpertOutputs {
public:
    ExpertOutputs(const Tensor & outputs, const Tensor & weights, const Tensor & ids)
        : outputs_(outputs), weights_(weights), ids_(ids) {}
    const Tensor & outputs() const { return outputs_; }
    const Tensor & weights() const { return weights_; }
    const Tensor & ids() const { return ids_; }

private:
    Tensor outputs_;
    Tensor weights_;
    Tensor ids_;
};

// The experts of each token and their weights. The logits [E, T] are those of
// the q8_0 router matrix, `bias` that of the router or NoSource. The result is
// i32 [used, T, 2]: the ids, then the f32 weights.
class Router {
public:
    Router(int used, float scale) : used_(used), scale_(scale) {}
    Tensor over(const Tensor & logits, const NodeSource & bias) const;

private:
    enum class Parameter : std::uint8_t { used = 1, scale = 2, least_weight_sum = 3 };

    int used_;
    float scale_;
};

// The same where the fused router is not used, in two kernels: the ids of the
// experts, i32 [used, T], from the logits [E, T] and the bias or NoSource.
class TopIds {
public:
    explicit TopIds(int used) : used_(used) {}
    Tensor over(const Tensor & logits, const NodeSource & bias) const;

private:
    enum class Parameter : std::uint8_t { used = 1 };

    int used_;
};

// The f32 weights [used, T] of those experts.
class TopWeights {
public:
    explicit TopWeights(float scale) : scale_(scale) {}
    Tensor over(const Tensor & logits, const Tensor & ids) const;

private:
    enum class Parameter : std::uint8_t { scale = 1, least_weight_sum = 2 };

    float scale_;
};

// The weighted sum of the chosen experts, f32 [H, T], for one device.
class MaskedSum {
public:
    Tensor over(const ExpertOutputs & experts) const;
};

// The SITU gate of the experts, over the product with gate_up.
class Situ {
public:
    Situ(float beta, float linear_beta) : beta_(beta), linear_beta_(linear_beta) {}
    Tensor over(const Tensor & gated) const;

private:
    enum class Parameter : std::uint8_t { beta = 1, linear_beta = 2 };

    float beta_;
    float linear_beta_;
};

// The weighted sum of the experts, its convolution and the residual, for one
// token on one device.
class ExpertSum {
public:
    explicit ExpertSum(const Channels & channels) : channels_(channels) {}
    Tensor over(const ExpertOutputs & experts, const Tensor & static_taps,
                const WritableTensor & state, const Tensor & residual) const;

private:
    enum class Parameter : std::uint8_t { channel_offset = 1, state_write = 2 };

    Channels channels_;
};

// The soft cap of the logits, for the first `rows` of the vocabulary.
class SoftCap {
public:
    SoftCap(std::int64_t rows, float cap) : rows_(rows), cap_(cap) {}
    Tensor over(const Tensor & logits) const;

private:
    enum class Parameter : std::uint8_t { cap = 1 };

    std::int64_t rows_;
    float cap_;
};

}  // namespace luci::inkling2::ops
