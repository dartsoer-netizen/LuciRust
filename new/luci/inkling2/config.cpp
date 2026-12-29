#include <luci/inkling2/config.h>

#include <luci/graph/element_type.h>
#include <luci/inkling2/kernel_limits.h>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

namespace luci::inkling2 {
namespace {

constexpr std::uint32_t most_layers = 1024;

// What `general.architecture` says: a model with a loop or without one.
enum class Architecture { plain, looped };

class ArchitectureNames {
public:
    static std::string_view text(Architecture architecture) {
        return table.at(static_cast<std::size_t>(architecture));
    }
    static std::optional<Architecture> parse(std::string_view text) {
        const auto found = std::ranges::find(table, text);
        if (found == table.end()) {
            return std::nullopt;
        }
        return static_cast<Architecture>(found - table.begin());
    }
    // The key of `name` in a file of `architecture`. The two tokenizer keys have
    // no prefix.
    static std::string key(Architecture architecture, std::string_view name) {
        if (name.starts_with("tokenizer.")) {
            return std::string(name);
        }
        return std::string(text(architecture)) + "." + std::string(name);
    }

private:
    // In the order of the enum.
    static constexpr std::array<std::string_view, 2> table{"inkling2", "inkling2_loop"};
};

// The key of every Size, in the order of the enum.
class SizeKeys {
public:
    static constexpr std::array<std::string_view, static_cast<std::size_t>(Size::count)> table{{
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "expert_feed_forward_length",
        "expert_count",
        "expert_used_count",
        "vocab_size",
        "vocab_size_unpadded",
        "attention.sliding_window",
        "attention.relative_length",
        "attention.relative_extent",
        "shortconv.l_cache",
        "attn_res.block_size",
        "attention.log_scale_floor",
        "context_length",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
    }};
};

// The same for every Constant.
class ConstantKeys {
public:
    static constexpr std::array<std::string_view, static_cast<std::size_t>(Constant::count)> table{{
        "attention.log_scale_alpha",
        "attention.layer_norm_rms_epsilon",
        "attention.qk_clip",
        "attention.relative_clip",
        "activation.situ_beta",
        "activation.situ_linear_beta",
        "expert_weights_scale",
        "final_logit_softcapping",
    }};
};

// The keys of one architecture.
class Metadata {
public:
    Metadata(const WeightFile & file, Architecture architecture)
        : file_(file), architecture_(architecture) {}

    std::string key(std::string_view name) const {
        return ArchitectureNames::key(architecture_, name);
    }

    // A u32, or an array that repeats one value for every layer.
    Result<std::uint32_t> number(std::string_view name) const {
        const std::string full = key(name);
        if (!file_.has(full)) {
            return Error("the key " + full + " is missing");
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
    // The value of `which`, from a neighbouring key if its own is missing.
    Result<std::uint32_t> size(Size which, const Config::Sizes & before) const;

    const WeightFile & file_;  // borrowed for the time of reading
    Architecture architecture_;
};

Result<std::uint32_t> Metadata::size(Size which, const Config::Sizes & before) const {
    const std::string_view name = SizeKeys::table.at(static_cast<std::size_t>(which));
    if (!file_.has(key(name))) {
        if (which == Size::vocabulary_unpadded) {
            return before.at(static_cast<std::size_t>(Size::vocabulary));
        }
        if (which == Size::eot_token) {
            return before.at(static_cast<std::size_t>(Size::eos_token));
        }
        if (which == Size::expert_width && file_.has(key("feed_forward_length"))) {
            return number("feed_forward_length");
        }
    }
    return number(name);
}

Result<Config::Sizes> Metadata::sizes() const {
    Config::Sizes sizes{};
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto which = static_cast<Size>(i);
        const auto value = size(which, sizes);
        if (!value) {
            return value.error();
        }
        if (*value == 0 && which < Size::eos_token) {
            return Error("the key " + key(SizeKeys::table.at(i)) + " is 0");
        }
        sizes.at(i) = *value;
    }
    return sizes;
}

Result<Config::Constants> Metadata::constants() const {
    Config::Constants constants{};
    for (std::size_t i = 0; i < constants.size(); ++i) {
        const std::string name = key(ConstantKeys::table.at(i));
        if (!file_.has(name)) {
            return Error("the key " + name + " is missing");
        }
        const auto value = file_.f32(name);
        if (!value) {
            return value.error();
        }
        constants.at(i) = *value;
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

// The controllers are made q8_0, so the rows of their two matrices, the rank and
// twice the embedding, must be whole blocks.
Result<LoopRange> Metadata::loop(std::uint32_t embedding) const {
    const auto start = number("loop.start");
    const auto end = number("loop.end");
    const auto passes = number("loop.count");
    const auto rank = number("loop.gate_rank");
    for (const auto * value : {&start, &end, &passes, &rank}) {
        if (!*value) {
            return value->error();
        }
    }
    const std::int64_t block = ElementBlock::values(ElementType::q8_0);
    if (*rank == 0 || *rank % block != 0 || (std::int64_t{2} * embedding) % block != 0) {
        return Error("the loop controllers cannot be q8_0 with rank " + std::to_string(*rank) +
                     " and width " + std::to_string(embedding));
    }
    return LoopRange(*start, *end, *passes, *rank);
}

}  // namespace

std::string Config::key(Size size) const {
    return ArchitectureNames::key(loop_ ? Architecture::looped : Architecture::plain,
                                  SizeKeys::table.at(static_cast<std::size_t>(size)));
}

Result<Config> Config::read(const WeightFile & file) {
    const auto text = file.text("general.architecture");
    if (!text) {
        return text.error();
    }
    const auto architecture = ArchitectureNames::parse(*text);
    if (!architecture) {
        return Error("not an Inkling2 file: its architecture is '" + std::string(*text) + "'");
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
    auto windows = metadata.windows(sizes->at(static_cast<std::size_t>(Size::layers)));
    if (!windows) {
        return windows.error();
    }
    std::optional<Config> config;
    if (*architecture == Architecture::plain) {
        config.emplace(*sizes, *constants, std::move(*windows));
    } else {
        const auto loop = metadata.loop(sizes->at(static_cast<std::size_t>(Size::embedding)));
        if (!loop) {
            return loop.error();
        }
        config.emplace(*sizes, *constants, std::move(*windows), *loop);
    }
    if (const auto limits = KernelLimits::check(*config); !limits) {
        return limits.error();
    }
    return std::move(*config);
}

}  // namespace luci::inkling2
