#pragma once

#include <luci/graph/graph.h>
#include <luci/graph/state_tensor.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor.h>
#include <luci/graph/writable_tensor.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/step_kernels.h>

#include <cstdint>

namespace luci::inkling2 {

// What the parts of the model share while they build the graph of one step: the
// graph, the constants and the inputs. It borrows the graph and the config.
class TargetStep {
public:
    TargetStep(Graph & graph, const Config & config, std::int64_t tokens)
        : graph_(graph),
          config_(config),
          tokens_(tokens),
          kernels_(tokens, config.size(Size::experts_used)),
          positions_(graph.input(Shape(tokens), ElementType::i32)),
          meta_(graph.input(Shape(4), ElementType::i32)) {}

    const Config & config() const { return config_; }
    std::int64_t tokens() const { return tokens_; }
    const StepKernels & kernels() const { return kernels_; }
    // The inputs that every graph of a step has: a position per token, and the
    // KV meta [position, KV length, 0, KV length]. Token ids are an input only
    // of a graph that embeds them.
    Tensor positions() const { return positions_; }
    Tensor meta() const { return meta_; }
    Tensor use(const StoredTensor & stored) { return graph_.use(stored); }
    WritableTensor use(const StateTensor & state) { return graph_.use(state); }
    // The rows [H, T] divided by their root mean square, times `weight`.
    Tensor rms_norm(const Tensor & rows, const StoredTensor & weight);

private:
    Graph & graph_;          // borrowed for the time of building
    const Config & config_;  // borrowed for the time of building
    std::int64_t tokens_;
    StepKernels kernels_;
    Tensor positions_;
    Tensor meta_;
};

}  // namespace luci::inkling2
