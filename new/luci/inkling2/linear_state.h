#pragma once

#include <luci/graph/stored_tensor.h>

#include <span>

namespace luci::inkling2 {

// The KV and convolution state of one visit in a plain sequence. It is a view:
// its tensors borrow the KvStorage, which must outlive it.
class LinearState {
public:
    // The tensors of one state, in the order of the accessors.
    static constexpr std::size_t tensors = 4;
    static constexpr std::size_t conv_state_index = 2;

    explicit LinearState(std::span<const StoredTensor, tensors> state)
        : k_(state[0]), v_(state[1]), conv_state_(state[conv_state_index]), conv_ring_(state[3]) {}

    const StoredTensor & k() const { return k_; }
    const StoredTensor & v() const { return v_; }
    // The last three inputs of each convolution channel.
    const StoredTensor & conv_state() const { return conv_state_; }
    // The conv state after each token of a verification.
    const StoredTensor & conv_ring() const { return conv_ring_; }

private:
    StoredTensor k_;
    StoredTensor v_;
    StoredTensor conv_state_;
    StoredTensor conv_ring_;
};

}  // namespace luci::inkling2
