#pragma once

#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace luci::inkling2 {

// The number of tokens of each stream of a step, one to three streams.
class StreamTokens {
public:
    template <std::convertible_to<std::int64_t>... Rest>
        requires(sizeof...(Rest) < 3)
    explicit StreamTokens(std::int64_t first, Rest... rest)
        : tokens_{first, static_cast<std::int64_t>(rest)...}, streams_(1 + sizeof...(Rest)) {}

    std::size_t streams() const { return streams_; }
    std::int64_t tokens(std::size_t stream) const { return tokens_[stream]; }
    auto operator<=>(const StreamTokens &) const = default;

private:
    std::array<std::int64_t, 3> tokens_;  // 0 past the last stream
    std::size_t streams_;
};

// Which tokens of a step get logits.
enum class Outputs { last_token, every_token };

// Whether the graph keeps the hidden states that a drafter reads.
enum class Taps { none, captured };

// Everything that changes the graph of a step of the target model.
class TargetKey {
public:
    TargetKey(const StreamTokens & streams, Outputs outputs, Taps taps)
        : streams_(streams), outputs_(outputs), taps_(taps) {}

    const StreamTokens & streams() const { return streams_; }
    Outputs outputs() const { return outputs_; }
    Taps taps() const { return taps_; }
    auto operator<=>(const TargetKey &) const = default;

private:
    StreamTokens streams_;
    Outputs outputs_;
    Taps taps_;
};

}  // namespace luci::inkling2
