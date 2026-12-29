#pragma once

#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/expert_bank.h>
#include <luci/inkling2/layer_place.h>
#include <luci/inkling2/loop_controllers.h>

#include <optional>
#include <vector>

namespace luci::inkling2 {

// The weights of the mixture of experts of a layer: the router, the FFN
// controller of the loop and the experts.
class Experts {
public:
    // Without the bank, see ExpertBank::recipes.
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const LayerPlace & place);
    Experts(const LayerPlace & place, TensorSet weights, ExpertBank bank);

    std::vector<StoredTensor> tensors() const;
    std::size_t memory() const { return weights_.memory() + bank_.memory(); }

private:
    static Result<std::vector<TensorRecipe>> router(const WeightFile & file,
                                                    const LayerPlace & place);
    static Result<std::vector<TensorRecipe>> controller(const WeightFile & file,
                                                        const LayerPlace & place);
    static CoreControllers chosen_controllers(const LayerPlace & place,
                                              const TensorSet & weights);

    TensorSet weights_;
    StoredTensor router_;  // ffn_gate_inp_q8, or the matrix it cannot replace
    std::optional<StoredTensor> router_bias_;
    StoredTensor post_convolution_;
    CoreControllers controllers_;
    ExpertBank bank_;
};

}  // namespace luci::inkling2
