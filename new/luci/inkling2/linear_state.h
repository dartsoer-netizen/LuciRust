#pragma once

#include <luci/graph/state_tensor.h>

#include <span>

namespace luci::inkling2 {

// The KV and convolution state of one visit in a plain sequence. It is a view:
// its tensors borrow the KvStorage, which must outlive it.
class LinearState {
public:
    // The tensors of one state, in the order of the accessors.
    static constexpr std::size_t tensors = 4;
    static constexpr std::size_t conv_state_index = 2;

    explicit LinearState(std::span<const StateTensor, tensors> state)
        : k_(state[0]), v_(state[1]), conv_state_(state[conv_state_index]), conv_ring_(state[3]) {}

    const StateTensor & k() const { return k_; }
    const StateTensor & v() const { return v_; }
    // The last three inputs of each convolution channel.
    const StateTensor & conv_state() const { return conv_state_; }
    // The conv state after each token of a verification.
    const StateTensor & conv_ring() const { return conv_ring_; }

private:
    StateTensor k_;
    StateTensor v_;
    StateTensor conv_state_;
    StateTensor conv_ring_;
};

}  // namespace luci::inkling2
