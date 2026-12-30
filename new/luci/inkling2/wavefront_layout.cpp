#include <luci/inkling2/wavefront_layout.h>

namespace luci::inkling2 {

Result<WavefrontLayout> WavefrontLayout::of(const Inkling2Model & model) {
    const auto & loop = model.config().loop();
    if (!loop) {
        return Error("a model without a loop has no wavefront");
    }
    const auto visits = model.schedule().visits();
    const auto layers = static_cast<std::size_t>(model.config().size(Size::layers));
    std::size_t first_blocks = 0;
    std::size_t blocks = 0;
    for (const Visit & visit : visits) {
        const bool first = visit.layer() < loop->start();
        const bool one_pass = visit.layer() < loop->end() && visit.pass() == 0;
        if (model.layer(visit.layer()).role() != BlockRole::starts) {
            continue;
        }
        first_blocks += first ? 1 : 0;
        blocks += first || one_pass ? 1 : 0;
    }
    return WavefrontLayout(Visits(0, loop->start()),
                           Visits(visits.size() - (layers - loop->end()), visits.size()),
                           first_blocks, blocks);
}

}  // namespace luci::inkling2
