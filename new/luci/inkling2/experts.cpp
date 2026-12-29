#include <luci/inkling2/experts.h>

#include <luci/inkling2/recipes.h>

#include <utility>

namespace luci::inkling2 {

Result<std::vector<TensorRecipe>> Experts::recipes(const WeightFile & file,
                                                   const LayerPlace & place) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const std::int64_t experts = place.config().size(Size::experts);
    std::vector<Wanted> wanted{{place.name("ffn_post_conv.weight"),
                                Shape(place.config().size(Size::taps), width), Holds::f32}};
    if (file.holds(place.name("exp_probs_b.bias"))) {
        wanted.emplace_back(place.name("exp_probs_b.bias"), Shape(experts), Holds::f32);
    }
    if (const auto kept = recipes.keep(wanted); !kept) {
        return kept.error();
    }
    auto routing = router(file, place);
    if (!routing) {
        return routing;
    }
    recipes.append(std::move(*routing));
    if (const std::optional<std::size_t> rank = place.core_gate_rank()) {
        auto loop = controller(file, place, *rank);
        if (!loop) {
            return loop;
        }
        recipes.append(std::move(*loop));
    }
    return recipes.take();
}

// A q8_0 copy of an f32 router replaces it.
Result<std::vector<TensorRecipe>> Experts::router(const WeightFile & file,
                                                  const LayerPlace & place) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    auto found = recipes.find({{place.name("ffn_gate_inp.weight"),
                                Shape(width, place.config().size(Size::experts)),
                                Holds::matrix}});
    if (!found) {
        return found.error();
    }
    const FileTensor & matrix = found->front();
    const std::int64_t block = ElementBlock::values(ElementType::q8_0);
    if (matrix.type() == ElementType::f32 && width % block == 0) {
        recipes.quantize(place.name("ffn_gate_inp_q8"), matrix.shape(), *found);
    } else {
        recipes.keep(matrix);
    }
    return recipes.take();
}

Result<std::vector<TensorRecipe>> Experts::controller(const WeightFile & file,
                                                      const LayerPlace & place,
                                                      std::size_t gate_rank) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const auto rank = static_cast<std::int64_t>(gate_rank);
    const std::string prefix = place.name("loop_ffn_ctrl_");
    auto down = recipes.find({{prefix + "down.weight", Shape(2 * width, rank), Holds::f32}});
    if (!down) {
        return down.error();
    }
    auto gate_forget = recipes.find({{prefix + "gain.weight", Shape(rank, width), Holds::f32},
                                     {prefix + "forget.weight", Shape(rank, width), Holds::f32}});
    if (!gate_forget) {
        return gate_forget.error();
    }
    recipes.quantize(place.loop_name("ctrl_down_f16.ffn"), Shape(2 * width, rank),
                     std::move(*down));
    recipes.quantize(place.loop_name("ctrl_gf.ffn"), Shape(rank, 2 * width),
                     std::move(*gate_forget));
    return recipes.take();
}

Experts::Experts(const LayerPlace & place, TensorSet weights, ExpertBank bank)
    : weights_(std::move(weights)),
      router_(chosen_router(place, weights_)),
      router_matrix_(router_.holds(ElementType::q8_0) ? RouterMatrix::fusable
                                                     : RouterMatrix::separate_only),
      router_bias_(weights_.find(place.name("exp_probs_b.bias"))),
      post_convolution_(weights_.at(place.name("ffn_post_conv.weight"))),
      controllers_(chosen_controllers(place, weights_)),
      bank_(std::move(bank)) {}

StoredTensor Experts::chosen_router(const LayerPlace & place, const TensorSet & weights) {
    if (const auto q8 = weights.find(place.name("ffn_gate_inp_q8"))) {
        return *q8;
    }
    return weights.at(place.name("ffn_gate_inp.weight"));
}

CoreControllers Experts::chosen_controllers(const LayerPlace & place,
                                            const TensorSet & weights) {
    if (!place.core()) {
        return std::monostate();
    }
    return LoopControllers(weights.at(place.loop_name("ctrl_down_f16.ffn")),
                           weights.at(place.loop_name("ctrl_gf.ffn")));
}

std::vector<StoredTensor> Experts::tensors() const {
    std::vector<StoredTensor> all(weights_.tensors().begin(), weights_.tensors().end());
    all.insert(all.end(), bank_.tensors().begin(), bank_.tensors().end());
    return all;
}

}  // namespace luci::inkling2
