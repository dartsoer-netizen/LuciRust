#pragma once

#include <luci/inkling2/target_step.h>
#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/layer_place.h>

#include <span>
#include <vector>

namespace luci::inkling2 {

// The expert weights of a layer on one GPU.
class ExpertBank {
public:
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const LayerPlace & place);
    ExpertBank(const LayerPlace & place, TensorSet weights);

    // The outputs [H, used, T] of the experts that `ids` names, for `x` [H, 1, T].
    Tensor run(TargetStep & step, const Tensor & x, const Tensor & ids) const;
    std::span<const StoredTensor> tensors() const { return weights_.tensors(); }
    std::size_t memory() const { return weights_.memory(); }

private:
    TensorSet weights_;
    StoredTensor gate_up_;  // the first rows of each expert are the gate
    StoredTensor down_;
};

}  // namespace luci::inkling2
