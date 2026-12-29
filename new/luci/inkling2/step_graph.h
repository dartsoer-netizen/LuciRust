#pragma once

#include <luci/graph/compiled_graph.h>
#include <luci/graph/result.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// The compiled graph of one kind of step with the tensors a caller needs.
class StepGraph {
public:
    StepGraph(CompiledGraph graph, std::vector<Tensor> inputs, std::vector<Tensor> results)
        : graph_(std::move(graph)), inputs_(std::move(inputs)), results_(std::move(results)) {}

    // An input to make a Feed for. It is valid as long as this graph.
    Tensor input(std::size_t index) const { return inputs_[index]; }
    // The first result of the graph of a step of the target: its logits.
    Tensor logits() const { return results_.front(); }
    // Takes the feeds and records the graph without computing it.
    Result<Recording> record(std::span<const Feed> feeds, Recorder & recorder) {
        return graph_.record(feeds, recorder);
    }
    // The same as compute() below, and records.
    Result<RecordedRun> compute(std::span<const Feed> feeds, Recorder & recorder) {
        return graph_.compute(feeds, results_, recorder);
    }
    // Returns the values of the results, in their order.
    Result<std::vector<Values>> compute(std::span<const Feed> feeds) {
        return graph_.compute(feeds, results_);
    }

private:
    CompiledGraph graph_;
    std::vector<Tensor> inputs_;
    std::vector<Tensor> results_;
};

}  // namespace luci::inkling2
