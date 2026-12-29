#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/engine.h>
#include <luci/inkling2/prefill.h>

#include <cstdint>
#include <span>

namespace luci::inkling2 {

// One conversation of a plain sequence, without a drafter. It borrows the
// Engine, which must outlive it, and holds the position.
//
// A token that is refused (see Prefill::run) leaves the conversation as it was.
// After a compute that failed the position is unchanged, but the KV and
// convolution states are partly written: the conversation cannot be continued,
// and a new one must be started.
class LinearDecoder {
public:
    // Starts a new conversation, which ends the one of every earlier decoder of
    // `engine`: their calls are errors. It allocates nothing.
    static LinearDecoder start(Engine & engine);

    // Takes the tokens of a turn and returns the greedy token after the last.
    Result<std::int32_t> prefill(std::span<const std::int32_t> tokens) { return take(tokens); }
    // Takes one token and returns the next greedy one.
    Result<std::int32_t> decode(std::int32_t token) { return take({&token, 1}); }
    // The number of tokens taken.
    std::int64_t position() const { return position_; }

private:
    explicit LinearDecoder(Engine & engine)
        : engine_(engine), prefill_(engine), conversation_(engine.conversation()) {}

    // A decode is a prefill of one token: the same graph and the same readback.
    Result<std::int32_t> take(std::span<const std::int32_t> tokens);

    const Engine & engine_;  // borrowed, see the class
    Prefill prefill_;
    std::uint64_t conversation_;
    std::int64_t position_ = 0;
};

}  // namespace luci::inkling2
