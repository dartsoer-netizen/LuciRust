#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/compiled_graph.h>
#include <luci/graph/graph.h>
#include <luci/graph/result.h>
#include <luci/graph/tensor.h>

#include <map>
#include <span>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// The inputs of a step graph of the target, see TargetStep.
enum class StepInput { ids, positions, meta };

// The results of step graphs. A step of the target has its logits, the greedy
// token and, with tap points, the taps; TopCandidatesGraph has the candidates.
// Values are returned in the order written here.
enum class StepResult { logits, greedy, taps, candidates };

using StepInputTensors = std::map<StepInput, Tensor>;
using StepResultTensors = std::map<StepResult, Tensor>;

// The compiled graph of one kind of step with the tensors a caller needs.
class StepGraph {
public:
    StepGraph(CompiledGraph graph, StepInputTensors inputs, StepResultTensors results)
        : graph_(std::move(graph)), inputs_(std::move(inputs)), results_(std::move(results)) {}

    // Allocates `graph` on `backend`, with the inputs and results it has.
    static Result<StepGraph> compile(Backend & backend, Graph graph, StepInputTensors inputs,
                                     StepResultTensors results) {
        Result<CompiledGraph> compiled = backend.compile(std::move(graph));
        if (!compiled) {
            return compiled.error();
        }
        return StepGraph(std::move(*compiled), std::move(inputs), std::move(results));
    }

    // An input to make a Feed for. It is valid as long as this graph, which
    // must have it.
    Tensor input(StepInput name) const { return inputs_.at(name); }
    // A result, which this graph must have. It is valid as long as this graph.
    Tensor result(StepResult name) const { return results_.at(name); }
    // Takes the feeds and records the graph without computing it.
    Result<Recording> record(std::span<const Feed> feeds, Recorder & recorder) {
        return graph_.record(feeds, recorder);
    }
    // The same as compute() below, and records.
    Result<RecordedRun> compute(std::span<const Feed> feeds, Recorder & recorder) {
        return graph_.compute(feeds, results(), recorder);
    }
    // Returns the values of all results, in the order of StepResult.
    Result<std::vector<Values>> compute(std::span<const Feed> feeds) {
        return graph_.compute(feeds, results());
    }
    // Computes the graph and reads back only one result.
    Result<Values> compute(std::span<const Feed> feeds, StepResult name) {
        const Tensor wanted = results_.at(name);
        Result<std::vector<Values>> values = graph_.compute(feeds, std::span(&wanted, 1));
        if (!values) {
            return values.error();
        }
        return std::move(values->front());
    }
    // Computes the graph and reads nothing back: the results stay on the device.
    Result<void> run(std::span<const Feed> feeds) {
        const Result<std::vector<Values>> values = graph_.compute(feeds, {});
        if (!values) {
            return values.error();
        }
        return {};
    }

private:
    std::vector<Tensor> results() const {
        std::vector<Tensor> all;
        all.reserve(results_.size());
        for (const auto & [name, tensor] : results_) {
            all.push_back(tensor);
        }
        return all;
    }

    CompiledGraph graph_;
    StepInputTensors inputs_;
    StepResultTensors results_;
};

}  // namespace luci::inkling2
