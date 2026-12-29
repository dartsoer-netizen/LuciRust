#include <luci/inkling2/cache_size.h>

#include <luci/graph/tensor_spec.h>

#include <algorithm>

namespace luci::inkling2 {

namespace {

constexpr std::int64_t longest_default = 65536;
constexpr std::int64_t without_context_length = 32768;
// Left free for graph memory, the wavefront and the sliding windows.
constexpr std::size_t reserve = std::size_t{9} << 29U;  // 4.5 GiB
constexpr std::int64_t step = 256;
constexpr std::int64_t least_fitted = 4096;
constexpr std::int64_t least = 2048;
// The sliding ring holds a window, a chunk of at least this and the tokens of
// one verification.
constexpr std::int64_t least_chunk = 1536;

}  // namespace

CacheSize::CacheSize(const Config & config, const LoopSchedule & schedule,
                     const CacheSettings & settings, std::size_t free_memory)
    : type_(settings.type() == KvType::f16 ? ElementType::f16 : ElementType::q8_0),
      sliding_(config.size(Size::sliding_window) +
               std::max(settings.max_chunk(), least_chunk) + verification_tokens),
      max_ctx_(wanted(config, settings)),
      max_chunk_(settings.max_chunk()) {
    if (settings.fit() == Fit::to_memory) {
        max_ctx_ = fitted(max_ctx_, global_bytes(config, schedule), free_memory);
    }
    max_ctx_ = std::max(least, max_ctx_);
}

std::int64_t CacheSize::wanted(const Config & config, const CacheSettings & settings) {
    if (settings.max_ctx()) {
        return *settings.max_ctx();
    }
    const std::int64_t length = config.size(Size::context_length);
    return length > 0 ? std::min(length, longest_default) : without_context_length;
}

std::size_t CacheSize::global_bytes(const Config & config, const LoopSchedule & schedule) const {
    const auto states = std::ranges::count_if(schedule.visits(), [&](const Visit & visit) {
        return config.window(visit.layer()) == Window::global;
    });
    const TensorSpec row("row", Shape(config.size(Size::head_width)), type_);
    return static_cast<std::size_t>(states) * 2 *
           static_cast<std::size_t>(config.size(Size::key_value_heads)) * row.bytes();
}

std::int64_t CacheSize::fitted(std::int64_t want, std::size_t per_token,
                               std::size_t free_memory) const {
    const std::size_t usable = free_memory > reserve ? free_memory - reserve : 0;
    std::int64_t fit = want;
    if (per_token > 0) {
        fit = std::min(fit, static_cast<std::int64_t>(usable / per_token));
    }
    return std::max(least_fitted, fit / step * step);
}

}  // namespace luci::inkling2
