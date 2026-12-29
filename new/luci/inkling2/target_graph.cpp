#include <luci/inkling2/target_graph.h>

#include <algorithm>
#include <string>
#include <variant>

namespace luci::inkling2 {
namespace {
// Room for the tensors and nodes of a step.
constexpr std::size_t capacity = 16384;
}  // namespace

Result<void> TargetGraph::accepts() const {
    if (key_.streams().streams() != 1 || key_.streams().tokens(0) != 1) {
        return Error("only the graph of one token of one stream is built");
    }
    if (key_.outputs() != Outputs::last_token) {
        return Error("the graph of a verification is not built");
    }
    if (const auto * taps = std::get_if<TapPoints>(&key_.taps())) {
        const auto visits = taps->visits();
        if (!std::ranges::is_sorted(visits, std::less_equal<>()) ||
            visits.back() >= model_.schedule().visits().size()) {
            return Error("the tap visits must ascend and be in the schedule");
        }
    }
    for (std::size_t layer = 0; layer < model_.layers().size(); ++layer) {
        if (!model_.layers()[layer].decodes()) {
            return Error("no graph is built yet for the weight types of layer " +
                         std::to_string(layer));
        }
    }
    return {};
}

std::vector<Tensor> TargetGraph::run_layers(TargetStep & step, Stream & stream) const {
    const auto & loop = model_.config().loop();
    const auto * taps = std::get_if<TapPoints>(&key_.taps());
    std::vector<Tensor> captured;
    const auto visits = model_.schedule().visits();
    for (std::size_t index = 0; index < visits.size(); ++index) {
        const Visit & visit = visits[index];
        if (loop && visit.layer() == loop->start()) {
            visit.pass() == 0 ? stream.save_prelude() : stream.restart_pass();
        }
        if (taps && std::ranges::find(taps->visits(), index) != taps->visits().end()) {
            captured.push_back(stream.hidden());
        }
        const Layer & layer = model_.layers()[visit.layer()];
        if (visit.pass() == 0) {
            layer.run(step, stream, kv_.state(visit.state()));
        } else {
            layer.run_steered(step, stream, kv_.state(visit.state()));
        }
    }
    return captured;
}

Tensor TargetGraph::packed(const std::vector<Tensor> & taps, std::int64_t tokens) {
    std::vector<Tensor> columns;
    for (const Tensor & tap : taps) {
        columns.push_back(tap.reshape(Shape(tap.shape().sizes()[0], 1, tokens)));
    }
    return columns[0].concat(columns[1], Axis::y)
        .concat(columns[2].concat(columns[3], Axis::y), Axis::y);
}

Result<StepGraph> TargetGraph::build(Backend & backend) const {
    if (const Result<void> accepted = accepts(); !accepted) {
        return accepted.error();
    }
    Graph graph(capacity);
    TargetStep step(graph, model_.config(), key_.streams().tokens(0));
    Stream stream(model_.embed(step));
    std::vector<Tensor> taps = run_layers(step, stream);
    const Tensor hidden = model_.head().norm(step, stream);
    std::vector<Tensor> results;
    // The order of expansion is the order of the nodes: the taps come first.
    if (std::holds_alternative<TapPoints>(key_.taps())) {
        taps.push_back(hidden);
        results.push_back(packed(taps, step.tokens()));
        graph.result(results.back());
    }
    const Tensor logits = model_.head().logits(step, hidden);
    const Tensor greedy = logits.argmax();
    graph.result(logits);
    graph.result(greedy);
    results.insert(results.begin(), {logits, greedy});
    Result<CompiledGraph> compiled = backend.compile(std::move(graph));
    if (!compiled) {
        return compiled.error();
    }
    return StepGraph(std::move(*compiled), {step.ids(), step.positions(), step.meta()},
                     std::move(results));
}

}  // namespace luci::inkling2
