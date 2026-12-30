#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <span>
#include <variant>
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
    std::int64_t tokens(std::size_t stream) const { return tokens_.at(stream); }
    auto operator<=>(const StreamTokens &) const = default;

private:
    std::array<std::int64_t, 3> tokens_;  // 0 past the last stream
    std::size_t streams_;
};

// Which tokens of a step get logits.
enum class Outputs { last_token, every_token };

// The graph keeps no hidden states.
class NoTaps {
public:
    auto operator<=>(const NoTaps &) const = default;
};

// The hidden states that a drafter reads: the inputs of three visits of the
// schedule, ascending, and the output of the last norm.
class TapPoints {
public:
    static constexpr std::size_t count = 3;

    TapPoints(std::size_t first, std::size_t second, std::size_t third)
        : visits_{first, second, third} {}
    std::span<const std::size_t, count> visits() const { return visits_; }
    // Each visit comes after the one before and all are below `end`.
    bool ascend_below(std::size_t end) const {
        // With less_equal as the order, sorted means strictly ascending.
        return std::ranges::is_sorted(visits_, std::less_equal<>()) && visits_.back() < end;
    }
    auto operator<=>(const TapPoints &) const = default;

private:
    std::array<std::size_t, count> visits_;
};

using Taps = std::variant<NoTaps, TapPoints>;

// Everything that changes the graph of a step of the target model.
class TargetKey {
public:
    TargetKey(const StreamTokens & streams, Outputs outputs, const Taps & taps)
        : streams_(streams), outputs_(outputs), taps_(taps) {}

    const StreamTokens & streams() const { return streams_; }
    Outputs outputs() const { return outputs_; }
    const Taps & taps() const { return taps_; }
    auto operator<=>(const TargetKey &) const = default;

private:
    StreamTokens streams_;
    Outputs outputs_;
    Taps taps_;
};

}  // namespace luci::inkling2
