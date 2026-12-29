#pragma once

#include <luci/inkling2/attention_input.h>
#include <luci/inkling2/messages.h>
#include <luci/inkling2/stream.h>
#include <luci/inkling2/target_step.h>
#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/layer_place.h>

#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace luci::inkling2 {

// The weights of the block AttnRes mixes of a layer: the queries and norms of
// the attention input, the FFN input and the loop messages.
class InputMix {
public:
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const LayerPlace & place);
    InputMix(const LayerPlace & place, TensorSet weights);

    // The norm of the attention input: [H], or [H, 3] in a global layer.
    const StoredTensor & attention_norm() const { return attention_norm_; }
    const StoredTensor & ffn_norm() const { return ffn_norm_; }
    // The attention input of a pass without loop messages.
    AttentionInput attention(TargetStep & step, const Stream & stream) const;
    // The same before the controllers of a pass with messages: [H, T], or
    // [H, T, 3] in a global layer.
    Tensor attention_unnormed(TargetStep & step, const Stream & stream) const;
    // The FFN input of `x`, the stream after the attention.
    Tensor ffn(TargetStep & step, const Stream & stream, const Tensor & x) const;
    Tensor ffn_unnormed(TargetStep & step, const Stream & stream, const Tensor & x) const;
    // The loop messages from the pass before, of a core layer.
    Messages messages(TargetStep & step, const Stream & stream) const;

    std::span<const StoredTensor> tensors() const { return weights_.tensors(); }
    std::size_t memory() const { return weights_.memory(); }

private:
    // The AttnRes mix of `blocks` and `current` with `query`, without a norm.
    static Tensor mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                      std::span<const Tensor> blocks);
    // The same, ending with `norm`.
    static Tensor mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                      std::span<const Tensor> blocks, const StoredTensor & norm);

    // Only a core layer has one; messages() is called for no other.
    using MessageQuery = std::variant<std::monostate, StoredTensor>;
    static MessageQuery chosen_message_query(const LayerPlace & place, const TensorSet & weights);

    TensorSet weights_;
    Window window_;
    std::optional<StoredTensor> attention_query_;  // none in layer 0
    StoredTensor attention_norm_;                  // 3 columns in a global layer
    StoredTensor ffn_query_;
    StoredTensor ffn_norm_;
    MessageQuery message_query_;
};

}  // namespace luci::inkling2
