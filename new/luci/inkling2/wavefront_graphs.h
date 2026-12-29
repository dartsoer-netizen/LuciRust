#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/chunk_buffers.h>
#include <luci/inkling2/kv_storage.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/step_graph.h>
#include <luci/inkling2/target_key.h>
#include <luci/inkling2/wavefront_layout.h>

namespace luci::inkling2 {

// What the graphs of one chunk of a wavefront are built from. It borrows the
// model, the KV storage, the tap points and the buffers of the chunk.
class WavefrontChunk {
public:
    WavefrontChunk(const Inkling2Model & model, const KvStorage & kv, const TapPoints & taps,
                   const ChunkBuffers & buffers)
        : model_(model), kv_(kv), taps_(taps), buffers_(buffers) {}

    const Inkling2Model & model() const { return model_; }
    const KvStorage & kv() const { return kv_; }
    const TapPoints & taps() const { return taps_; }
    const ChunkBuffers & buffers() const { return buffers_; }
    // The layout, or an Error if the chunk does not fit the KV storage, the tap
    // visits do not ascend before the last layers or the buffers are not those
    // of this model.
    Result<WavefrontLayout> layout() const;

private:
    const Inkling2Model & model_;  // of the caller, for the time of building
    const KvStorage & kv_;         // of the caller, outlives the built graphs
    const TapPoints & taps_;       // of the caller, for the time of building
    const ChunkBuffers & buffers_;  // of the caller, outlives the built graphs
};

// The graph of the layers before the loop. Its inputs are the token ids, the
// positions and the KV meta. It has no results: it leaves the hidden state, the
// blocks and the taps among its visits in the buffers.
class FirstLayersGraph {
public:
    explicit FirstLayersGraph(const WavefrontChunk & chunk) : chunk_(chunk) {}

    Result<StepGraph> build(Backend & backend) const;

private:
    const WavefrontChunk & chunk_;  // of the caller, for the time of building
};

// Whether a chunk is the last of its prompt: only that one has logits.
enum class ChunkPlace { earlier, last };

// The graph of the layers after the loop, on what the graphs before left in the
// buffers. Its inputs are the positions and the KV meta. Its results are the taps
// [H, 4, T] and, for the last chunk, the logits and the greedy token.
class LastLayersGraph {
public:
    LastLayersGraph(const WavefrontChunk & chunk, ChunkPlace place)
        : chunk_(chunk), place_(place) {}

    Result<StepGraph> build(Backend & backend) const;

private:
    const WavefrontChunk & chunk_;  // of the caller, for the time of building
    ChunkPlace place_;
};

}  // namespace luci::inkling2
