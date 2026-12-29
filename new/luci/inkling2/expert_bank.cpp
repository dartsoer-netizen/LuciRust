#include <luci/inkling2/expert_bank.h>

#include <luci/inkling2/recipes.h>

#include <utility>

namespace luci::inkling2 {

Result<std::vector<TensorRecipe>> ExpertBank::recipes(const WeightFile & file,
                                                      const LayerPlace & place) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const std::int64_t hidden = place.config().size(Size::expert_width);
    const std::int64_t experts = place.config().size(Size::experts);
    const auto kept = recipes.keep({
        {place.name("ffn_gate_up_exps.weight"), Shape(width, 2 * hidden, experts),
         Holds::matrix},
        {place.name("ffn_down_exps.weight"), Shape(hidden, width, experts), Holds::matrix},
    });
    if (!kept) {
        return kept.error();
    }
    return recipes.take();
}

ExpertBank::ExpertBank(const LayerPlace & place, TensorSet weights)
    : weights_(std::move(weights)),
      gate_up_(*weights_.find(place.name("ffn_gate_up_exps.weight"))),
      down_(*weights_.find(place.name("ffn_down_exps.weight"))) {}

}  // namespace luci::inkling2
