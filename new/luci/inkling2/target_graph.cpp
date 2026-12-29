#include <luci/inkling2/target_graph.h>

#include <luci/inkling2/layer_run.h>
#include <luci/inkling2/step_results.h>

#include <algorithm>
#include <span>
#include <string>
#include <variant>

namespace luci::inkling2 {
Result<void> TargetGraph::accepts() const {
    if (key_.streams().streams() != 1) {
        return Error("only the graph of one stream is built");
    }
    const std::int64_t most = most_tokens(model_.config(), kv_.size());
    if (const std::int64_t tokens = key_.streams().tokens(0); tokens < 1 || tokens > most) {
        return Error("a step takes 1 to " + std::to_string(most) + " tokens, not " +
                     std::to_string(tokens));
    }
    if (key_.outputs() != Outputs::last_token) {
        return Error("the graph of a verification is not built");
    }
    if (const auto * taps = std::get_if<TapPoints>(&key_.taps())) {
        if (!taps->ascend_below(model_.schedule().visits().size())) {
            return Error("the tap visits must ascend and be in the schedule");
        }
    }
    return {};
}

// A step writes its K and V before it reads, so a sliding window ring must hold
// the window and the step, and a global cache the step.
std::int64_t TargetGraph::most_tokens(const Config & config, const CacheSize & size) {
    const std::int64_t window = config.size(Size::sliding_window);
    return std::min(size.max_ctx(), size.sliding() - window);
}

Result<StepGraph> TargetGraph::build(Backend & backend) const {
    if (const Result<void> accepted = accepts(); !accepted) {
        return accepted.error();
    }
    const Visits visits(0, model_.schedule().visits().size());
    Graph graph(LayerRun::capacity(visits.size()), KernelsOn::gpu_only);
    TargetStep step(graph, model_.config(), key_.streams().tokens(0));
    const Tensor ids = graph.input(Shape(step.tokens()), ElementType::i32);
    Stream stream(model_.embed(step, ids));
    const auto * points = std::get_if<TapPoints>(&key_.taps());
    const std::span<const std::size_t> tapped =
        points ? std::span<const std::size_t>(points->visits()) : std::span<const std::size_t>();
    std::vector<Tensor> taps = LayerRun(model_, kv_).run(step, stream, visits, tapped);
    const Tensor hidden = model_.head().norm(step, stream);
    StepResultTensors results;
    StepResults added(graph, results);
    if (points) {
        added.add_taps(std::move(taps), hidden, step.tokens());
    }
    added.add_logits(model_.head(), step, hidden);
    StepInputTensors inputs{{StepInput::ids, ids},
                            {StepInput::positions, step.positions()},
                            {StepInput::meta, step.meta()}};
    return StepGraph::compile(backend, std::move(graph), std::move(inputs), std::move(results));
}

}  // namespace luci::inkling2
