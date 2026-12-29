#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/kv_storage.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/step_graph.h>
#include <luci/inkling2/target_key.h>

#include <vector>

namespace luci::inkling2 {

// Builds the graph of a step of the target model over the layer visits. It
// borrows the model, the KV storage and the key.
class TargetGraph {
public:
    TargetGraph(const Inkling2Model & model, const KvStorage & kv, const TargetKey & key)
        : model_(model), kv_(kv), key_(key) {}

    // The inputs of the graph are the token ids, the positions and the KV meta,
    // see TargetStep. Its results are the logits, the greedy token and, with tap
    // points, the taps [H, 4, T]. So far only one token of one stream with the
    // logits of the last token.
    Result<StepGraph> build(Backend & backend) const;

private:
    Result<void> accepts() const;
    // Runs every visit. Returns the inputs of the tap visits.
    std::vector<Tensor> run_layers(TargetStep & step, Stream & stream) const;
    static Tensor packed(const std::vector<Tensor> & taps, std::int64_t tokens);

    const Inkling2Model & model_;
    const KvStorage & kv_;
    const TargetKey & key_;
};

}  // namespace luci::inkling2
