#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/weight_file.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/model.h>

#include <vector>

namespace luci::inkling2 {

// The steps of Inkling2Model::load after the metadata, part by part. It borrows
// all three arguments.
class Loader {
public:
    Loader(Backend & backend, WeightFile & file, const Config & config)
        : backend_(backend), file_(file), config_(config) {}

    Result<Inkling2Model> model();

private:
    Result<LoopSchedule> schedule() const;
    Result<std::vector<Layer>> layers();
    Result<Layer> layer(const LayerPlace & place);
    Result<std::vector<TensorRecipe>> embedding() const;
    Result<TensorSet> upload(Result<std::vector<TensorRecipe>> recipes);

    Backend & backend_;
    WeightFile & file_;
    const Config & config_;
};

}  // namespace luci::inkling2
