#pragma once

#include <cstdint>
#include <optional>

namespace luci::inkling2 {

// Whether max_ctx is cut to what fits in the free memory of the device.
enum class Fit { off, to_memory };

// The element type of the K and V caches.
enum class KvType { q8_0, f16 };

// What the user chose about the KV storage.
class CacheSettings {
public:
    // No configured max_ctx: the model's context length, at most 65536.
    CacheSettings(std::int64_t max_chunk, KvType type, Fit fit)
        : max_chunk_(max_chunk), type_(type), fit_(fit) {}
    CacheSettings(std::int64_t max_chunk, KvType type, Fit fit, std::int64_t max_ctx)
        : max_chunk_(max_chunk), type_(type), fit_(fit), max_ctx_(max_ctx) {}

    // The most tokens of one chunk.
    std::int64_t max_chunk() const { return max_chunk_; }
    KvType type() const { return type_; }
    Fit fit() const { return fit_; }
    const std::optional<std::int64_t> & max_ctx() const { return max_ctx_; }

private:
    std::int64_t max_chunk_;
    KvType type_;
    Fit fit_;
    std::optional<std::int64_t> max_ctx_;
};

}  // namespace luci::inkling2
