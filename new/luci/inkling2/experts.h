#pragma once

#include <luci/inkling2/target_step.h>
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
    // What the chosen experts gave, before the sum. Layer completes it: the sum,
    // the convolution and the residual are one kernel.
    class Unsummed {
    public:
        Unsummed(const Tensor & outputs, const Tensor & weights, const Tensor & ids,
                 const Tensor & convolution)
            : outputs_(outputs), weights_(weights), ids_(ids), convolution_(convolution) {}
        Tensor outputs() const { return outputs_; }
        Tensor weights() const { return weights_; }
        Tensor ids() const { return ids_; }
        Tensor convolution() const { return convolution_; }  // the static taps

    private:
        Tensor outputs_;
        Tensor weights_;
        Tensor ids_;
        Tensor convolution_;
    };

    // Whether the kernels built so far take these weights: a q8_0 router.
    bool decodes() const;
    // The FFN input of a pass with loop messages, [H, T].
    Tensor steer(TargetStep & step, const Tensor & x, const Tensor & message,
                 const StoredTensor & norm) const;
    Unsummed run(TargetStep & step, const Tensor & x) const;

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
