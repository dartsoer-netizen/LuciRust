#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/persistent_tensor.h>
#include <luci/graph/result.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/wavefront_layout.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// What one chunk of a wavefront leaves on the device for the graph that goes on
// with it, each tensor [H, T]. A graph that writes or reads them borrows their
// memory: they must outlive it.
class ChunkBuffers {
public:
    // An Error for no tokens, a model without a loop or no memory.
    static Result<ChunkBuffers> create(Backend & backend, const Inkling2Model & model,
                                       std::int64_t tokens);

    std::int64_t tokens() const { return first_hidden_.shape().size(Axis::y); }
    // The hidden state after the first layers, which every pass starts from.
    const PersistentTensor & first_hidden() const { return first_hidden_; }
    // The hidden state where the chunk is now.
    const PersistentTensor & hidden() const { return hidden_; }
    // The blocks in their order: those of the first layers, then those of a pass.
    const std::vector<PersistentTensor> & blocks() const { return blocks_; }
    // The hidden states at the tap visits, in their order.
    const std::vector<PersistentTensor> & taps() const { return taps_; }

private:
    ChunkBuffers(PersistentTensor first_hidden, PersistentTensor hidden,
                 std::vector<PersistentTensor> blocks, std::vector<PersistentTensor> taps)
        : first_hidden_(std::move(first_hidden)),
          hidden_(std::move(hidden)),
          blocks_(std::move(blocks)),
          taps_(std::move(taps)) {}

    static Result<std::vector<PersistentTensor>> several(Backend & backend, const Shape & shape,
                                                         std::size_t count);

    PersistentTensor first_hidden_;
    PersistentTensor hidden_;
    std::vector<PersistentTensor> blocks_;
    std::vector<PersistentTensor> taps_;
};

}  // namespace luci::inkling2
