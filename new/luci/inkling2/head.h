#pragma once

#include <luci/inkling2/stream.h>
#include <luci/inkling2/target_step.h>
#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/config.h>

#include <span>
#include <vector>

namespace luci::inkling2 {

// The weights of the output: the last AttnRes mix and the logits.
class Head {
public:
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const Config & config);
    explicit Head(TensorSet weights);

    // The last AttnRes mix with its norm, [H, T].
    Tensor norm(TargetStep & step, const Stream & stream) const;
    // The soft capped logits of `hidden` [H, T].
    Tensor logits(TargetStep & step, const Tensor & hidden) const;
    std::span<const StoredTensor> tensors() const { return weights_.tensors(); }
    std::size_t memory() const { return weights_.memory(); }

private:
    TensorSet weights_;
    StoredTensor query_;
    StoredTensor norm_;
    StoredTensor output_;
};

}  // namespace luci::inkling2
