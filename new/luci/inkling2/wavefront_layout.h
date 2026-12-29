#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/layer_run.h>
#include <luci/inkling2/model.h>

#include <cstddef>

namespace luci::inkling2 {

// How the wavefront cuts the schedule of a looped model: the first layers, the
// passes of the loop and the last layers. It holds only numbers.
class WavefrontLayout {
public:
    // An Error for a model without a loop.
    static Result<WavefrontLayout> of(const Inkling2Model & model);

    // The visits before the loop.
    Visits first_layers() const { return first_layers_; }
    // The visits after the last pass.
    Visits last_layers() const { return last_layers_; }
    // The blocks that the first layers push.
    std::size_t first_blocks() const { return first_blocks_; }
    // The blocks of a stream that reaches the last layers: those of the first
    // layers and of one pass. Each pass replaces those of the pass before.
    std::size_t blocks() const { return blocks_; }

private:
    WavefrontLayout(const Visits & first_layers, const Visits & last_layers,
                    std::size_t first_blocks, std::size_t blocks)
        : first_layers_(first_layers),
          last_layers_(last_layers),
          first_blocks_(first_blocks),
          blocks_(blocks) {}

    Visits first_layers_;
    Visits last_layers_;
    std::size_t first_blocks_;
    std::size_t blocks_;
};

}  // namespace luci::inkling2
