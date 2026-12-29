#include <luci/inkling2/prefill.h>

#include <luci/inkling2/step_values.h>
#include <luci/inkling2/target_graph.h>

#include <algorithm>
#include <limits>
#include <string>
#include <variant>

namespace luci::inkling2 {

Result<std::vector<std::span<const std::int32_t>>> Prefill::chunks(
    std::span<const std::int32_t> tokens, std::int64_t largest) {
    if (largest < 1) {
        return Error("a chunk must take at least 1 token, not " + std::to_string(largest));
    }
    const auto size = static_cast<std::size_t>(largest);
    std::vector<std::span<const std::int32_t>> pieces;
    for (std::size_t start = 0; start < tokens.size(); start += size) {
        pieces.push_back(tokens.subspan(start, std::min(size, tokens.size() - start)));
    }
    return pieces;
}

std::int64_t Prefill::chunk() const {
    const CacheSize & size = engine_.kv().size();
    return std::min(size.max_chunk(),
                    TargetGraph::most_tokens(engine_.model().config(), size));
}

Result<void> Prefill::accepts(std::span<const std::int32_t> tokens,
                              std::int64_t position) const {
    if (tokens.empty()) {
        return Error("there are no tokens");
    }
    // Positions are i32 in the graph.
    const std::int64_t limit =
        std::min<std::int64_t>(engine_.kv().size().max_ctx(),
                               std::numeric_limits<std::int32_t>::max());
    if (position < 0 || position > limit ||
        tokens.size() > static_cast<std::size_t>(limit - position)) {
        return Error(std::to_string(tokens.size()) + " tokens at position " +
                     std::to_string(position) + " do not fit the context of " +
                     std::to_string(limit));
    }
    const std::int64_t vocabulary = engine_.model().config().size(Size::vocabulary_unpadded);
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= vocabulary) {
            return Error("token id " + std::to_string(token) + " is outside the vocabulary of " +
                         std::to_string(vocabulary));
        }
    }
    return {};
}

template <class Use>
std::invoke_result_t<Use, StepGraph &> Prefill::with_graph(std::size_t tokens, Use use) {
    const TargetKey key(StreamTokens(static_cast<std::int64_t>(tokens)), Outputs::last_token,
                        NoTaps());
    if (tokens == 1 || static_cast<std::int64_t>(tokens) == chunk()) {
        const auto kept = engine_.target_graph(key);
        if (!kept) {
            return kept.error();
        }
        return use(kept->get());
    }
    Result<StepGraph> owned = engine_.owned_target_graph(key);
    if (!owned) {
        return owned.error();
    }
    return use(*owned);
}

Result<void> Prefill::fill(std::span<const std::int32_t> chunk, std::int64_t position) {
    const StepValues values(chunk, static_cast<std::int32_t>(position));
    return with_graph(chunk.size(),
                      [&](StepGraph & step) { return step.run(values.feeds(step)); });
}

Result<std::int32_t> Prefill::greedy(std::span<const std::int32_t> chunk, std::int64_t position) {
    const StepValues values(chunk, static_cast<std::int32_t>(position));
    return with_graph(chunk.size(), [&](StepGraph & step) -> Result<std::int32_t> {
        const Result<Values> read = step.compute(values.feeds(step), StepResult::greedy);
        if (!read) {
            return read.error();
        }
        const auto * words = std::get_if<std::vector<std::int32_t>>(&*read);
        if (words == nullptr || words->size() != 1) {
            return Error("the greedy result is not one token");
        }
        return words->front();
    });
}

Result<std::int32_t> Prefill::run(std::span<const std::int32_t> tokens, std::int64_t position) {
    if (const Result<void> accepted = accepts(tokens, position); !accepted) {
        return accepted.error();
    }
    const auto pieces = chunks(tokens, chunk());
    if (!pieces) {
        return pieces.error();
    }
    // Every chunk but the last only fills the cache.
    for (std::size_t index = 0; index + 1 < pieces->size(); ++index) {
        const std::span<const std::int32_t> piece = (*pieces)[index];
        if (const Result<void> filled = fill(piece, position); !filled) {
            return filled.error();
        }
        position += static_cast<std::int64_t>(piece.size());
    }
    return greedy(pieces->back(), position);
}

}  // namespace luci::inkling2
