#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/step_graph.h>

namespace luci::inkling2 {

// Builds the second graph of a step that samples: one node that takes the
// candidates of each row of logits (spec section 3.12). It reads the logits of
// a step graph, which owns them.
class TopCandidatesGraph {
public:
    TopCandidatesGraph(const StepGraph & step, float temperature)
        : logits_(step.result(StepResult::logits)), temperature_(temperature) {}

    // The graph has no inputs; its result is i32 [516, rows]. It reads the
    // logits where the step left them, so the step graph must outlive it and
    // must be computed first. An Error unless the temperature is above 0.
    Result<StepGraph> build(Backend & backend) const;

private:
    Tensor logits_;  // of the step graph
    float temperature_;
};

}  // namespace luci::inkling2
