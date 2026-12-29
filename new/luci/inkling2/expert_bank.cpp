#include <luci/inkling2/expert_bank.h>

#include <luci/inkling2/ops/experts.h>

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

Tensor ExpertBank::run(TargetStep & step, const Tensor & x, const Tensor & ids) const {
    const Config & config = step.config();
    const Tensor gated = step.use(gate_up_).mul_mat_id(x, ids);
    const ops::Situ situ(config.constant(Constant::situ_beta),
                         config.constant(Constant::situ_linear_beta));
    return step.use(down_).mul_mat_id(situ.over(gated, {}), ids);
}

}  // namespace luci::inkling2
