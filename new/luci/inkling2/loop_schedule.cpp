#include <luci/inkling2/loop_schedule.h>

#include <string>

namespace luci::inkling2 {
namespace {

constexpr std::size_t most_passes = 64;

}  // namespace

LoopSchedule LoopSchedule::single(std::size_t layers) {
    std::vector<Visit> visits;
    visits.reserve(layers);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        visits.emplace_back(layer, 0, layer);
    }
    return LoopSchedule(std::move(visits));
}

// States below `layers` belong to the first pass and to the other layers, the
// later passes of the core follow.
Result<LoopSchedule> LoopSchedule::looped(std::size_t layers, const LoopRange & loop) {
    if (loop.start() >= loop.end() || loop.end() > layers || loop.passes() == 0 ||
        loop.passes() > most_passes) {
        return Error("wrong loop: layers " + std::to_string(loop.start()) + " to " +
                     std::to_string(loop.end()) + " of " + std::to_string(layers) + ", " +
                     std::to_string(loop.passes()) + " passes");
    }
    const std::size_t core = loop.end() - loop.start();
    std::vector<Visit> visits;
    visits.reserve(layers + (loop.passes() - 1) * core);
    for (std::size_t layer = 0; layer < loop.start(); ++layer) {
        visits.emplace_back(layer, 0, layer);
    }
    for (std::size_t pass = 0; pass < loop.passes(); ++pass) {
        for (std::size_t layer = loop.start(); layer < loop.end(); ++layer) {
            const std::size_t first = layer - loop.start();
            visits.emplace_back(layer, pass,
                                pass == 0 ? layer : layers + (pass - 1) * core + first);
        }
    }
    for (std::size_t layer = loop.end(); layer < layers; ++layer) {
        visits.emplace_back(layer, 0, layer);
    }
    return LoopSchedule(std::move(visits));
}

}  // namespace luci::inkling2
