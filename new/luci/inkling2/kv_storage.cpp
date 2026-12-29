#include <luci/inkling2/kv_storage.h>

#include <cstdlib>
#include <string>

namespace luci::inkling2 {

Result<KvStorage> KvStorage::allocate(Backend & backend, const Config & config,
                                      const LoopSchedule & schedule,
                                      const CacheSettings & settings, std::size_t free_memory) {
    const CacheSize size(config, schedule, settings, free_memory);
    const std::vector<TensorSpec> wanted = specs(config, schedule, size);
    std::size_t bytes = 0;
    for (const TensorSpec & spec : wanted) {
        bytes += spec.bytes();
    }
    const std::string what = "the KV storage for max_ctx " + std::to_string(size.max_ctx()) +
                             " needs " + std::to_string(bytes) + " bytes";
    if (bytes > free_memory) {
        return Error(what + ", free are " + std::to_string(free_memory));
    }
    Result<StateSet> memory = backend.zeros(wanted);
    if (!memory) {
        return Error(what + ": " + memory.error().message());
    }
    return KvStorage(size, std::move(*memory));
}

std::vector<TensorSpec> KvStorage::specs(const Config & config, const LoopSchedule & schedule,
                                         const CacheSize & size) {
    std::vector<std::size_t> layers(schedule.visits().size());
    for (const Visit & visit : schedule.visits()) {
        layers.at(visit.state()) = visit.layer();
    }
    std::vector<TensorSpec> specs;
    for (std::size_t state = 0; state < layers.size(); ++state) {
        for (std::size_t part = 0; part < LinearState::tensors; ++part) {
            const auto which = static_cast<StatePart>(part);
            specs.push_back(spec(which, config, size, layers.at(state), state));
        }
    }
    return specs;
}

TensorSpec KvStorage::spec(StatePart part, const Config & config, const CacheSize & size,
                           std::size_t layer, std::size_t state) {
    const std::int64_t d = config.size(Size::head_width);
    const std::int64_t heads = config.size(Size::key_value_heads);
    // K, V, the attention post-conv and the FFN post-conv.
    const std::int64_t channels = 2 * heads * d + 2 * config.size(Size::embedding);
    const std::int64_t tokens =
        config.window(layer) == Window::global ? size.max_ctx() : size.sliding();
    // The convolution keeps the inputs of each channel that its next taps read.
    const std::int64_t history = config.size(Size::taps) - 1;
    const std::string index = "." + std::to_string(state);
    switch (part) {
    case StatePart::k:
        return TensorSpec("cache.k" + index, Shape(d, tokens, heads), size.type());
    case StatePart::v:
        return TensorSpec("cache.v" + index, Shape(d, tokens, heads), size.type());
    case StatePart::conv_state:
        return TensorSpec("cache.conv" + index, Shape(history, channels), ElementType::f32);
    case StatePart::conv_ring:
        return TensorSpec("cache.conv_ring" + index,
                          Shape(history, channels, CacheSize::verification_tokens),
                          ElementType::f32);
    case StatePart::count:
        break;
    }
    std::abort();  // not a part of a state
}

void KvStorage::reset() {
    for (std::size_t index = 0; index < states(); ++index) {
        memory_.zero(index * LinearState::tensors +
                     static_cast<std::size_t>(StatePart::conv_state));
    }
}

}  // namespace luci::inkling2
