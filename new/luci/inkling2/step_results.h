#pragma once

#include <luci/graph/graph.h>
#include <luci/inkling2/head.h>
#include <luci/inkling2/step_graph.h>
#include <luci/inkling2/target_step.h>

#include <cstdint>
#include <vector>

namespace luci::inkling2 {

// The results at the end of a graph that runs the last layers. The taps are
// added before the logits: the order of expansion is the order of the nodes. It
// borrows the graph and the map it fills, for the time of building.
class StepResults {
public:
    StepResults(Graph & graph, StepResultTensors & results) : graph_(graph), results_(results) {}

    // `taps` and the hidden state [H, T] after them as [H, 4, T].
    void add_taps(std::vector<Tensor> taps, const Tensor & hidden, std::int64_t tokens);
    // The logits of the last token of `hidden` [H, T] and its greedy token.
    void add_logits(const Head & head, TargetStep & step, const Tensor & hidden);

private:
    static Tensor packed(const std::vector<Tensor> & taps, std::int64_t tokens);
    static Tensor last_row(const Tensor & rows, std::int64_t tokens);

    Graph & graph_;                // of the builder that made this
    StepResultTensors & results_;  // of the builder that made this
};

}  // namespace luci::inkling2
