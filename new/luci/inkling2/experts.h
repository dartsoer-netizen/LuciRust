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
#include <luci/inkling2/ops/experts.h>

#include <optional>
#include <vector>

namespace luci::inkling2 {

// The weights of the mixture of experts of a layer: the router, the FFN
// controller of the loop and the experts.
class Experts {
public:
    // The ids and weights [used, T] of the chosen experts of each token.
    class Routing {
    public:
        Routing(const Tensor & ids, const Tensor & weights) : ids_(ids), weights_(weights) {}
        Tensor ids() const { return ids_; }
        Tensor weights() const { return weights_; }

    private:
        Tensor ids_;
        Tensor weights_;
    };

    // How the outputs of the experts are summed.
    enum class SumKernel {
        // One kernel with the FFN convolution and the residual.
        with_convolution,
        // The kernel of this model that reads which experts were chosen.
        masked,
        // The plain weighted sum, after the separate router.
        plain,
    };

    // What the chosen experts gave, before the sum. Layer completes it: the sum,
    // the convolution and the residual can be one kernel.
    class Unsummed {
    public:
        Unsummed(const Tensor & outputs, const Routing & routing, const Tensor & convolution,
                 SumKernel sum)
            : outputs_(outputs), routing_(routing), convolution_(convolution), sum_(sum) {}
        Tensor outputs() const { return outputs_; }
        Tensor weights() const { return routing_.weights(); }
        Tensor ids() const { return routing_.ids(); }
        Tensor convolution() const { return convolution_; }  // the static taps
        SumKernel sum() const { return sum_; }

    private:
        Tensor outputs_;
        Routing routing_;
        Tensor convolution_;
        SumKernel sum_;
    };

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
                                                        const LayerPlace & place,
                                                        std::size_t gate_rank);
    static StoredTensor chosen_router(const LayerPlace & place, const TensorSet & weights);
    static CoreControllers chosen_controllers(const LayerPlace & place,
                                              const TensorSet & weights);

    // Whether the fused router takes the router matrix.
    enum class RouterMatrix { fusable, separate_only };

    Routing route_fused(TargetStep & step, const Tensor & x) const;
    Routing route_separately(TargetStep & step, const Tensor & x) const;
    // The bias of the router, or NoSource.
    NodeSource bias_source(TargetStep & step) const;

    TensorSet weights_;
    StoredTensor router_;  // ffn_gate_inp_q8, or the matrix it cannot replace
    RouterMatrix router_matrix_;
    std::optional<StoredTensor> router_bias_;
    StoredTensor post_convolution_;
    CoreControllers controllers_;
    ExpertBank bank_;
};

}  // namespace luci::inkling2
