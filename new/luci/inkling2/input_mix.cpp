#include <luci/inkling2/input_mix.h>

#include <luci/inkling2/recipes.h>

#include <string>
#include <utility>

namespace luci::inkling2 {

Result<std::vector<TensorRecipe>> InputMix::recipes(const WeightFile & file,
                                                    const LayerPlace & place) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const bool global = place.window() == Window::global;
    std::vector<Wanted> wanted{{place.name("ffn_res_query.weight"), Shape(width), Holds::f32},
                               {place.name("ffn_norm.weight"), Shape(width), Holds::f32}};
    if (place.layer() > 0) {
        wanted.emplace_back(place.name("attn_res_query.weight"), Shape(width, global ? 3 : 1),
                            Holds::f32);
    }
    if (place.core()) {
        wanted.emplace_back(place.name("loop_msg_query.weight"), Shape(width, 4), Holds::f32);
    }
    if (!global) {
        wanted.emplace_back(place.name("attn_norm.weight"), Shape(width), Holds::f32);
    }
    if (const auto kept = recipes.keep(wanted); !kept) {
        return kept.error();
    }
    if (global) {
        std::vector<Wanted> norms;
        for (const char * input : {"q", "k", "v"}) {
            norms.emplace_back(place.name(std::string("attn_") + input + "_inp_norm.weight"),
                               Shape(width), Holds::f32);
        }
        auto found = recipes.find(norms);
        if (!found) {
            return found.error();
        }
        recipes.stack(place.name("attn_qkv_norm"), Shape(width, 3), std::move(*found));
    }
    return recipes.take();
}

InputMix::InputMix(const LayerPlace & place, TensorSet weights)
    : weights_(std::move(weights)),
      window_(place.window()),
      attention_query_(weights_.find(place.name("attn_res_query.weight"))),
      attention_norm_(weights_.at(place.name(
          place.window() == Window::global ? "attn_qkv_norm" : "attn_norm.weight"))),
      ffn_query_(weights_.at(place.name("ffn_res_query.weight"))),
      ffn_norm_(weights_.at(place.name("ffn_norm.weight"))),
      message_query_(chosen_message_query(place, weights_)) {}

InputMix::MessageQuery InputMix::chosen_message_query(const LayerPlace & place,
                                                      const TensorSet & weights) {
    if (!place.core()) {
        return std::monostate();
    }
    return weights.at(place.name("loop_msg_query.weight"));
}

}  // namespace luci::inkling2
