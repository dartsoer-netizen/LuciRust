#pragma once

#include <luci/graph/compiled_graph.h>
#include <luci/inkling2/step_graph.h>

#include <array>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace luci::inkling2 {

// What a step of one stream feeds its graph: the token ids, their positions and
// the KV meta [position, KV length, 0, KV length].
class StepValues {
public:
    // The tokens `ids` from `position` on, which the KV storage must hold.
    StepValues(std::span<const std::int32_t> ids, std::int32_t position)
        : ids_(ids.begin(), ids.end()), positions_(ids.size()) {
        std::iota(positions_.begin(), positions_.end(), position);
        const std::int32_t length = position + static_cast<std::int32_t>(ids.size());
        meta_ = {position, length, 0, length};
    }

    // The feeds borrow these values and `graph`, and are valid as long as both.
    std::array<Feed, 3> feeds(const StepGraph & graph) const & {
        return {Feed(graph.input(StepInput::ids), ids_),
                Feed(graph.input(StepInput::positions), positions_),
                Feed(graph.input(StepInput::meta), meta_)};
    }
    std::array<Feed, 3> feeds(const StepGraph & graph) const && = delete;

    // For a graph that embeds no token ids, such as the last layers of a
    // wavefront. Valid as `feeds` are.
    std::array<Feed, 2> cache_feeds(const StepGraph & graph) const & {
        return {Feed(graph.input(StepInput::positions), positions_),
                Feed(graph.input(StepInput::meta), meta_)};
    }
    std::array<Feed, 2> cache_feeds(const StepGraph & graph) const && = delete;

private:
    std::vector<std::int32_t> ids_;
    std::vector<std::int32_t> positions_;
    std::vector<std::int32_t> meta_;
};

}  // namespace luci::inkling2
