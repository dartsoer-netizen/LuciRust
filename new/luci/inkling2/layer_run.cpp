#include <luci/inkling2/layer_run.h>

#include <algorithm>

namespace luci::inkling2 {

std::vector<Tensor> LayerRun::run(TargetStep & step, Stream & stream, const Visits & visits,
                                  std::span<const std::size_t> taps) const {
    const auto & loop = model_.config().loop();
    std::vector<Tensor> captured;
    std::size_t index = visits.first();
    for (const Visit & visit : model_.schedule().visits().subspan(visits.first(), visits.size())) {
        if (loop && visit.layer() == loop->start()) {
            visit.pass() == 0 ? stream.save_prelude() : stream.restart_pass();
        }
        if (std::ranges::find(taps, index) != taps.end()) {
            captured.push_back(stream.hidden());
        }
        const Layer & layer = model_.layer(visit.layer());
        if (visit.pass() == 0) {
            layer.run(step, stream, kv_.state(visit.state()));
        } else {
            layer.run_steered(step, stream, kv_.state(visit.state()));
        }
        ++index;
    }
    return captured;
}

}  // namespace luci::inkling2
