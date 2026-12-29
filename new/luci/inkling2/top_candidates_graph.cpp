#include <luci/inkling2/top_candidates_graph.h>

#include <luci/inkling2/ops/candidates.h>

#include <cmath>
#include <utility>

namespace luci::inkling2 {
namespace {
// Room for the leaf and the node.
constexpr std::size_t capacity = 8;
}  // namespace

Result<StepGraph> TopCandidatesGraph::build(Backend & backend) const {
    if (!std::isfinite(temperature_) || temperature_ <= 0.0f) {
        return Error("the temperature of the candidates must be above 0");
    }
    Graph graph(capacity, KernelsOn::gpu_only);
    const Result<Tensor> logits = graph.borrow(logits_);
    if (!logits) {
        return logits.error();
    }
    const Tensor candidates = ops::TopCandidates(temperature_).over(*logits);
    graph.result(candidates);
    Result<CompiledGraph> compiled = backend.compile(std::move(graph));
    if (!compiled) {
        return compiled.error();
    }
    return StepGraph(std::move(*compiled), {}, {{StepResult::candidates, candidates}});
}

}  // namespace luci::inkling2
