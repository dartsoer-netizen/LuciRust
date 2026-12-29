#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/engine.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace luci::inkling2 {

// Feeds tokens of one stream through the target model in chunks. It borrows the
// Engine, which must outlive it.
class Prefill {
public:
    explicit Prefill(Engine & engine) : engine_(engine) {}

    // `tokens` cut into pieces of `largest`, the last one of the rest. They
    // borrow `tokens`. An Error if `largest` is below 1.
    static Result<std::vector<std::span<const std::int32_t>>> chunks(
        std::span<const std::int32_t> tokens, std::int64_t largest);

    // The most tokens of one chunk: the configured max_chunk, and no more than
    // a step can take.
    std::int64_t chunk() const;

    // Computes the tokens, which are at `position` and after, and returns the
    // greedy token after the last one. Only that token is read back. An Error
    // for no tokens, an id outside the vocabulary or a position beyond max_ctx,
    // all before anything is computed; and for a graph or a compute that fails,
    // after which the KV and convolution states are partly written.
    Result<std::int32_t> run(std::span<const std::int32_t> tokens, std::int64_t position);

private:
    Result<void> accepts(std::span<const std::int32_t> tokens, std::int64_t position) const;
    // Calls `use` with the graph of a step of `tokens` tokens. The cache keeps
    // the graphs of the sizes that repeat, one token and a full chunk. A
    // partial chunk gets a graph for this call only, so that no length of a
    // prompt keeps device memory.
    template <class Use>
    std::invoke_result_t<Use, StepGraph &> with_graph(std::size_t tokens, Use use);
    // A chunk that only fills the cache.
    Result<void> fill(std::span<const std::int32_t> chunk, std::int64_t position);
    // The last chunk: its greedy token.
    Result<std::int32_t> greedy(std::span<const std::int32_t> chunk, std::int64_t position);

    Engine & engine_;  // borrowed, see the class
};

}  // namespace luci::inkling2
