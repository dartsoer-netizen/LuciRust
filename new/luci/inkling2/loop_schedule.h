#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/config.h>

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// One run of a physical layer.
class Visit {
public:
    Visit(std::size_t layer, std::size_t pass, std::size_t state)
        : layer_(layer), pass_(pass), state_(state) {}

    std::size_t layer() const { return layer_; }
    std::size_t pass() const { return pass_; }
    // Which KV and convolution state the visit uses.
    std::size_t state() const { return state_; }

private:
    std::size_t layer_;
    std::size_t pass_;
    std::size_t state_;
};

// The order of the layer visits of a plain sequence. Each has its own state.
class LoopSchedule {
public:
    // One pass over the layers: a model without a loop.
    static LoopSchedule single(std::size_t layers);
    static Result<LoopSchedule> looped(std::size_t layers, const LoopRange & loop);

    std::span<const Visit> visits() const { return visits_; }

private:
    explicit LoopSchedule(std::vector<Visit> visits) : visits_(std::move(visits)) {}

    std::vector<Visit> visits_;
};

}  // namespace luci::inkling2
