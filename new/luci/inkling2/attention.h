#pragma once

#include <luci/graph/file_tensor.h>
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

// Which products give Q, gate, relative features, sink, K and V.
enum class QueryWeights {
    // wqkvgrs: one product gives all of them. A core layer also has wqgrs, k
    // and v, for the passes with a loop message.
    all_joined,
    // wqgrs: one product gives all but K and V.
    queries_joined,
    // The types differ: one product each.
    separate,
};

// How K and V of a global layer get their dynamic convolution taps.
enum class TapWeights {
    none,      // a sliding window layer
    joined,    // wk_dyn and wv_dyn
    separate,  // in a second product, at least for one of K and V
};

// The weights of the attention of a layer.
class Attention {
public:
    static Result<std::vector<TensorRecipe>> recipes(const WeightFile & file,
                                                     const LayerPlace & place);
    Attention(const LayerPlace & place, TensorSet weights);

    QueryWeights query_weights() const;
    TapWeights tap_weights() const;
    std::span<const StoredTensor> tensors() const { return weights_.tensors(); }
    std::size_t memory() const { return weights_.memory(); }

private:
    static Result<std::vector<FileTensor>> matrices(const WeightFile & file,
                                                    const LayerPlace & place);
    static Result<std::vector<TensorRecipe>> queries(const WeightFile & file,
                                                     const LayerPlace & place);
    static Result<std::vector<TensorRecipe>> taps(const WeightFile & file,
                                                  const LayerPlace & place,
                                                  const FileTensor & k, const FileTensor & v);
    static Result<std::vector<TensorRecipe>> controllers(const WeightFile & file,
                                                         const LayerPlace & place);

    TensorSet weights_;
    Window window_;
    // Joined, or one by one.
    std::optional<StoredTensor> wqkvgrs_;
    std::optional<StoredTensor> wqgrs_;
    std::optional<StoredTensor> q_;
    std::optional<StoredTensor> gate_;
    std::optional<StoredTensor> relative_;
    std::optional<StoredTensor> sink_;
    std::optional<StoredTensor> k_;
    std::optional<StoredTensor> v_;
    std::optional<StoredTensor> wk_dyn_;
    std::optional<StoredTensor> wv_dyn_;
    std::optional<StoredTensor> k_taps_;
    std::optional<StoredTensor> v_taps_;
    StoredTensor output_;
    StoredTensor q_clip_;
    StoredTensor relative_bias_;
    StoredTensor relative_clip_;
    StoredTensor k_convolution_;
    StoredTensor v_convolution_;
    StoredTensor post_convolution_;
    // The loop controllers of Q, K and V, core layers.
    std::optional<StoredTensor> controller_down_;
    std::optional<StoredTensor> controller_gate_forget_;
};

}  // namespace luci::inkling2
