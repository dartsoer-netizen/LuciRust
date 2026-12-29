#include <luci/inkling2/head.h>

#include <luci/inkling2/recipes.h>

#include <utility>

namespace luci::inkling2 {

Result<std::vector<TensorRecipe>> Head::recipes(const WeightFile & file, const Config & config) {
    Recipes recipes(file);
    const std::int64_t width = config.size(Size::embedding);
    const auto kept = recipes.keep({
        {"output_res_query.weight", Shape(width), Holds::f32},
        {"output_norm.weight", Shape(width), Holds::f32},
        {"output.weight", Shape(width, config.size(Size::vocabulary)), Holds::matrix},
    });
    if (!kept) {
        return kept.error();
    }
    return recipes.take();
}

Head::Head(TensorSet weights)
    : weights_(std::move(weights)),
      query_(*weights_.find("output_res_query.weight")),
      norm_(*weights_.find("output_norm.weight")),
      output_(*weights_.find("output.weight")) {}

}  // namespace luci::inkling2
