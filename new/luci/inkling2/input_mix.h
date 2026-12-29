#pragma once

#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/layer_place.h>

#include <optional>
#include <span>
#include <vector>

namespace luci::inkling2 {

// The weights of the block AttnRes mixes of a layer: the queries and norms of
// the attention input, the FFN input and the loop messages.
class InputMix {
public:
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const LayerPlace & place);
    InputMix(const LayerPlace & place, TensorSet weights);

    std::span<const StoredTensor> tensors() const { return weights_.tensors(); }
    std::size_t memory() const { return weights_.memory(); }

private:
    TensorSet weights_;
    std::optional<StoredTensor> attention_query_;  // none in layer 0
    StoredTensor attention_norm_;                  // 3 columns in a global layer
    StoredTensor ffn_query_;
    StoredTensor ffn_norm_;
    std::optional<StoredTensor> message_query_;  // core layers
};

}  // namespace luci::inkling2
