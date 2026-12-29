#include <luci/inkling2/config.h>

#include <algorithm>
#include <string>
#include <string_view>

namespace luci::inkling2 {
namespace {

constexpr std::uint32_t most_layers = 1024;

// A key of the metadata and what it is if the key is missing.
template <class Value>
class Key {
public:
    constexpr Key(std::string_view name, Value fallback) : name_(name), fallback_(fallback) {}
    std::string_view name() const { return name_; }
    Value fallback() const { return fallback_; }

private:
    std::string_view name_;
    Value fallback_;
};

// The key of every Size, in the order of the enum.
class SizeKeys {
public:
    static constexpr std::array<Key<std::uint32_t>, static_cast<std::size_t>(Size::count)> table{{
        {"block_count", 24},
        {"embedding_length", 2304},
        {"attention.head_count", 24},
        {"attention.head_count_kv", 8},
        {"attention.key_length", 128},
        {"expert_feed_forward_length", 1152},  // feed_forward_length
        {"expert_count", 128},
        {"expert_used_count", 8},
        {"vocab_size", 201024},
        {"vocab_size_unpadded", 0},  // vocab_size
        {"attention.sliding_window", 1024},
        {"attention.relative_length", 16},
        {"attention.relative_extent", 1024},
        {"shortconv.l_cache", 4},
        {"attn_res.block_size", 6},
        {"attention.log_scale_floor", 8192},
        {"context_length", 262144},
        {"tokenizer.ggml.eos_token_id", 200006},
        {"tokenizer.ggml.eot_token_id", 0},  // eos
    }};
};

// The same for every Constant.
class ConstantKeys {
public:
    static constexpr std::array<Key<float>, static_cast<std::size_t>(Constant::count)> table{{
        {"attention.log_scale_alpha", 0.1f},
        {"attention.layer_norm_rms_epsilon", 1e-6f},
        {"attention.qk_clip", 22.62741661f},
        {"attention.relative_clip", 8.0f},
        {"activation.situ_beta", 4.0f},
        {"activation.situ_linear_beta", 25.0f},
        {"expert_weights_scale", 8.0f},
        {"final_logit_softcapping", 30.0f},
    }};
};

// The keys of one architecture.
class Metadata {
public:
    Metadata(const WeightFile & file, std::string architecture)
        : file_(file), architecture_(std::move(architecture)) {}

    // The two tokenizer keys have no prefix.
    std::string key(std::string_view name) const {
        if (name.starts_with("tokenizer.")) {
            return std::string(name);
        }
        return architecture_ + "." + std::string(name);
    }

    // A u32, or an array that repeats one value for every layer.
    Result<std::uint32_t> number(std::string_view name, std::uint32_t fallback) const {
        const std::string full = key(name);
        if (!file_.has(full)) {
            return fallback;
        }
        if (const auto value = file_.u32(full)) {
            return *value;
        }
        const auto values = file_.u32s(full);
        if (values && !values->empty() &&
            std::ranges::count(*values, values->front()) == std::ssize(*values)) {
            return values->front();
        }
        return Error("the key " + full + " is not a u32");
    }

    Result<Config::Sizes> sizes() const;
    Result<Config::Constants> constants() const;
    Result<std::vector<Window>> windows(std::size_t layers) const;
    Result<LoopRange> loop(std::uint32_t embedding) const;

private:
    Result<std::uint32_t> size(Size which, const Config::Sizes & before) const;

    const WeightFile & file_;  // borrowed for the time of reading
    std::string architecture_;
};

Result<std::uint32_t> Metadata::size(Size which, const Config::Sizes & before) const {
    const Key<std::uint32_t> & entry = SizeKeys::table[static_cast<std::size_t>(which)];
    Result<std::uint32_t> fallback = entry.fallback();
    if (which == Size::vocabulary_unpadded) {
        fallback = before[static_cast<std::size_t>(Size::vocabulary)];
    } else if (which == Size::eot_token) {
        fallback = before[static_cast<std::size_t>(Size::eos_token)];
    } else if (which == Size::expert_width) {
        fallback = number("feed_forward_length", entry.fallback());
    }
    if (!fallback) {
        return fallback;
    }
    auto value = number(entry.name(), *fallback);
    if (value && *value == 0 && which < Size::eos_token) {
        return Error("the key " + key(entry.name()) + " is 0");
    }
    return value;
}

Result<Config::Sizes> Metadata::sizes() const {
    Config::Sizes sizes{};
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto value = size(static_cast<Size>(i), sizes);
        if (!value) {
            return value.error();
        }
        sizes[i] = *value;
    }
    return sizes;
}

Result<Config::Constants> Metadata::constants() const {
    Config::Constants constants{};
    for (std::size_t i = 0; i < constants.size(); ++i) {
        const std::string name = key(ConstantKeys::table[i].name());
        if (!file_.has(name)) {
            constants[i] = ConstantKeys::table[i].fallback();
            continue;
        }
        const auto value = file_.f32(name);
        if (!value) {
            return value.error();
        }
        constants[i] = *value;
    }
    return constants;
}

Result<std::vector<Window>> Metadata::windows(std::size_t layers) const {
    const std::string name = key("attention.sliding_window_pattern");
    const auto flags = file_.flags(name);
    if (!flags) {
        return flags.error();
    }
    if (layers > most_layers || flags->size() != layers) {
        return Error("the key " + name + " does not have one flag per layer");
    }
    std::vector<Window> windows;
    for (const bool sliding : *flags) {
        windows.push_back(sliding ? Window::sliding : Window::global);
    }
    return windows;
}

// The controllers are made q8_0, so their rows must be whole blocks of 32.
Result<LoopRange> Metadata::loop(std::uint32_t embedding) const {
    const auto start = number("loop.start", 6);
    const auto end = number("loop.end", 18);
    const auto passes = number("loop.count", 3);
    const auto rank = number("loop.gate_rank", 64);
    for (const auto * value : {&start, &end, &passes, &rank}) {
        if (!*value) {
            return value->error();
        }
    }
    if (*rank == 0 || *rank % 32 != 0 || embedding % 16 != 0) {
        return Error("the loop controllers cannot be q8_0 with rank " + std::to_string(*rank) +
                     " and width " + std::to_string(embedding));
    }
    return LoopRange(*start, *end, *passes, *rank);
}

}  // namespace

Result<Config> Config::read(const WeightFile & file) {
    const auto architecture = file.text("general.architecture");
    if (!architecture) {
        return architecture.error();
    }
    if (*architecture != "inkling2" && *architecture != "inkling2_loop") {
        return Error("not an Inkling2 file: its architecture is '" + *architecture + "'");
    }
    const Metadata metadata(file, *architecture);
    const auto sizes = metadata.sizes();
    if (!sizes) {
        return sizes.error();
    }
    const auto constants = metadata.constants();
    if (!constants) {
        return constants.error();
    }
    auto windows = metadata.windows((*sizes)[static_cast<std::size_t>(Size::layers)]);
    if (!windows) {
        return windows.error();
    }
    if (*architecture == "inkling2") {
        return Config(*sizes, *constants, std::move(*windows));
    }
    const auto loop = metadata.loop((*sizes)[static_cast<std::size_t>(Size::embedding)]);
    if (!loop) {
        return loop.error();
    }
    return Config(*sizes, *constants, std::move(*windows), *loop);
}

}  // namespace luci::inkling2
