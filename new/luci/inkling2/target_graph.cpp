#include <luci/inkling2/target_graph.h>

#include <algorithm>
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
        const auto visits = taps->visits();
        if (!std::ranges::is_sorted(visits, std::less_equal<>()) ||
            visits.back() >= model_.schedule().visits().size()) {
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
    columns.reserve(taps.size());
    for (const Tensor & tap : taps) {
        columns.push_back(tap.reshape(Shape(tap.shape().size(Axis::x), 1, tokens)));
    }
    // The three taps and the last hidden state, joined in pairs and then as one.
    std::vector<Tensor> pairs;
    pairs.reserve(columns.size() / 2);
    for (std::size_t left = 0; left + 1 < columns.size(); left += 2) {
        pairs.push_back(columns[left].concat(columns[left + 1], Axis::y));
    }
    return pairs.front().concat(pairs.back(), Axis::y);
}

// Only the last token of a step has logits.
Tensor TargetGraph::last_row(const Tensor & rows, std::int64_t tokens) {
    if (tokens == 1) {
        return rows;
    }
    const std::size_t row = rows.stride(Axis::y);
    return rows.view(Shape(rows.shape().size(Axis::x), 1), row,
                     static_cast<std::size_t>(tokens - 1) * row);
}

Result<StepGraph> TargetGraph::build(Backend & backend) const {
    if (const Result<void> accepted = accepts(); !accepted) {
        return accepted.error();
    }
    Graph graph(capacity(model_.schedule().visits().size()));
    TargetStep step(graph, model_.config(), key_.streams().tokens(0));
    Stream stream(model_.embed(step));
    std::vector<Tensor> taps = run_layers(step, stream);
    const Tensor hidden = model_.head().norm(step, stream);
    StepResultTensors results;
    // The order of expansion is the order of the nodes: the taps come first.
    if (std::holds_alternative<TapPoints>(key_.taps())) {
        taps.push_back(hidden);
        const Tensor joined = packed(taps, step.tokens());
        results.emplace(StepResult::taps, joined);
        graph.result(joined);
    }
    const Tensor logits = model_.head().logits(step, last_row(hidden, step.tokens()));
    const Tensor greedy = logits.argmax();
    graph.result(logits);
    graph.result(greedy);
    results.emplace(StepResult::logits, logits);
    results.emplace(StepResult::greedy, greedy);
    Result<CompiledGraph> compiled = backend.compile(std::move(graph));
    if (!compiled) {
        return compiled.error();
    }
    StepInputTensors inputs{{StepInput::ids, step.ids()},
                            {StepInput::positions, step.positions()},
                            {StepInput::meta, step.meta()}};
    return StepGraph(std::move(*compiled), std::move(inputs), std::move(results));
}

}  // namespace luci::inkling2
