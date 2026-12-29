#pragma once

#include <luci/graph/file_tensor.h>
#include <luci/graph/result.h>
#include <luci/graph/tensor.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/weight_file.h>

#include <cstddef>

namespace luci {

// Writes the values of recipes into tensors that have memory. It holds at most
// one chunk of the file in host memory.
class TensorFiller {
public:
    explicit TensorFiller(WeightFile & file) : file_(file) {}

    Result<void> fill(const Tensor & target, const TensorRecipe & recipe);

private:
    Result<void> copy(const Tensor & target, const FileTensor & source, std::size_t at);
    Result<void> quantize(const Tensor & target, const FileTensor & source, std::size_t at);
    std::size_t encoded(const Tensor & target, const TensorRecipe & recipe,
                        const FileTensor & source) const;

    WeightFile & file_;  // borrowed from the caller
};

}  // namespace luci
