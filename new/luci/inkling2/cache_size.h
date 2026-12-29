#pragma once

#include <luci/graph/element_type.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/loop_schedule.h>

#include <cstddef>
#include <cstdint>

namespace luci::inkling2 {

// How many tokens the KV storage of a plain sequence holds, on one GPU without
// a drafter (spec section 4).
class CacheSize {
public:
    // The tokens of one verification. The sliding ring leaves room for them, and
    // the convolution keeps a state for each.
    static constexpr std::int64_t verification_tokens = 8;

    // `free_memory` is what the device has free with the weights loaded.
    CacheSize(const Config & config, const LoopSchedule & schedule,
              const CacheSettings & settings, std::size_t free_memory);

    std::int64_t max_ctx() const { return max_ctx_; }
    // The configured most tokens of one chunk of a prefill.
    std::int64_t max_chunk() const { return max_chunk_; }
    // The ring of a sliding window layer.
    std::int64_t sliding() const { return sliding_; }
    ElementType type() const { return type_; }

private:
    static std::int64_t wanted(const Config & config, const CacheSettings & settings);
    // Bytes of K and V of the global states for one token.
    std::size_t global_bytes(const Config & config, const LoopSchedule & schedule) const;
    std::int64_t fitted(std::int64_t want, std::size_t per_token,
                        std::size_t free_memory) const;

    ElementType type_;
    std::int64_t sliding_;
    std::int64_t max_ctx_;
    std::int64_t max_chunk_;
};

}  // namespace luci::inkling2
