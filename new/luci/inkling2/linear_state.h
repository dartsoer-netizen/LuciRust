#pragma once

#include <luci/graph/state_tensor.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace luci::inkling2 {

// The tensors of one state, in the order KvStorage allocates them.
enum class StatePart : std::uint8_t { k, v, conv_state, conv_ring, count };

// The KV and convolution state of one visit in a plain sequence. It is a view:
// its tensors borrow the KvStorage, which must outlive it.
class LinearState {
public:
    static constexpr auto tensors = static_cast<std::size_t>(StatePart::count);

    explicit LinearState(std::span<const StateTensor, tensors> state)
        : k_(part(state, StatePart::k)), v_(part(state, StatePart::v)),
          conv_state_(part(state, StatePart::conv_state)),
          conv_ring_(part(state, StatePart::conv_ring)) {}

    const StateTensor & k() const { return k_; }
    const StateTensor & v() const { return v_; }
    // The last three inputs of each convolution channel.
    const StateTensor & conv_state() const { return conv_state_; }
    // The conv state after each token of a verification.
    const StateTensor & conv_ring() const { return conv_ring_; }

private:
    static const StateTensor & part(std::span<const StateTensor, tensors> state,
                                    StatePart which) {
        return state[static_cast<std::size_t>(which)];
    }

    StateTensor k_;
    StateTensor v_;
    StateTensor conv_state_;
    StateTensor conv_ring_;
};

}  // namespace luci::inkling2
