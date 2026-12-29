#pragma once

#include <luci/graph/stored_tensor.h>
#include <luci/inkling2/linear_state.h>
#include <luci/inkling2/stream.h>
#include <luci/inkling2/target_step.h>
#include <luci/inkling2/attention.h>
#include <luci/inkling2/experts.h>
#include <luci/inkling2/input_mix.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// Whether a layer starts a block: the stream restarts from its attention and
// its input is stored.
enum class BlockRole { starts, continues };

// One physical layer: its weights and the step it computes.
class Layer {
public:
    Layer(BlockRole role, InputMix input_mix, Attention attention, Experts experts)
        : role_(role),
          input_mix_(std::move(input_mix)),
          attention_(std::move(attention)),
          experts_(std::move(experts)) {}

    // Whether the kernels built so far take its weights.
    bool decodes() const { return attention_.decodes() && experts_.decodes(); }
    // A visit of the first pass.
    void run(TargetStep & step, Stream & stream, const LinearState & state) const;
    // A core visit of a later pass, with the messages of the pass before.
    void run_steered(TargetStep & step, Stream & stream, const LinearState & state) const;
    const Attention & attention() const { return attention_; }
    std::vector<StoredTensor> tensors() const {
        std::vector<StoredTensor> all = experts_.tensors();
        all.insert(all.end(), input_mix_.tensors().begin(), input_mix_.tensors().end());
        all.insert(all.end(), attention_.tensors().begin(), attention_.tensors().end());
        return all;
    }
    std::size_t memory() const {
        return input_mix_.memory() + attention_.memory() + experts_.memory();
    }

private:
    // From the attention input to the FFN, which it returns: the stream [H, T].
    Tensor attend(TargetStep & step, Stream & stream, const AttentionInput & input,
                  const LinearState & state) const;
    // The experts of the FFN input `y` and the residual `x`.
    void feed_forward(TargetStep & step, Stream & stream, const Tensor & y, const Tensor & x,
                      const LinearState & state) const;

    BlockRole role_;
    InputMix input_mix_;
    Attention attention_;
    Experts experts_;
};

}  // namespace luci::inkling2
