#include <luci/inkling2/linear_decoder.h>

namespace luci::inkling2 {

LinearDecoder LinearDecoder::start(Engine & engine) {
    engine.reset();
    return LinearDecoder(engine);
}

Result<std::int32_t> LinearDecoder::take(std::span<const std::int32_t> tokens) {
    if (engine_.conversation() != conversation_) {
        return Error("another conversation was started on this engine");
    }
    const Result<std::int32_t> next = prefill_.run(tokens, position_);
    if (next) {
        position_ += static_cast<std::int64_t>(tokens.size());
    }
    return next;
}

}  // namespace luci::inkling2
