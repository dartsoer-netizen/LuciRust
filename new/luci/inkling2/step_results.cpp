#include <luci/inkling2/step_results.h>

#include <cstddef>

namespace luci::inkling2 {

void StepResults::add_taps(std::vector<Tensor> taps, const Tensor & hidden, std::int64_t tokens) {
    taps.push_back(hidden);
    const Tensor joined = packed(taps, tokens);
    results_.emplace(StepResult::taps, joined);
    graph_.result(joined);
}

void StepResults::add_logits(const Head & head, TargetStep & step, const Tensor & hidden) {
    const Tensor logits = head.logits(step, last_row(hidden, step.tokens()));
    const Tensor greedy = logits.argmax();
    graph_.result(logits);
    graph_.result(greedy);
    results_.emplace(StepResult::logits, logits);
    results_.emplace(StepResult::greedy, greedy);
}

Tensor StepResults::packed(const std::vector<Tensor> & taps, std::int64_t tokens) {
    std::vector<Tensor> columns;
    columns.reserve(taps.size());
    for (const Tensor & tap : taps) {
        columns.push_back(tap.reshape(Shape(tap.shape().size(Axis::x), 1, tokens)));
    }
    // The three taps and the last hidden state, joined in pairs and then as one.
    std::vector<Tensor> pairs;
    pairs.reserve(columns.size() / 2);
    for (std::size_t left = 0; left + 1 < columns.size(); left += 2) {
        pairs.push_back(columns.at(left).concat(columns.at(left + 1), Axis::y));
    }
    return pairs.front().concat(pairs.back(), Axis::y);
}

// Only the last token of a step has logits.
Tensor StepResults::last_row(const Tensor & rows, std::int64_t tokens) {
    if (tokens == 1) {
        return rows;
    }
    const std::size_t row = rows.stride(Axis::y);
    return rows.view(Shape(rows.shape().size(Axis::x), 1), row,
                     static_cast<std::size_t>(tokens - 1) * row);
}

}  // namespace luci::inkling2
