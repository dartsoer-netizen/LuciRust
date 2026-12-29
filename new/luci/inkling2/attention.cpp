#include <luci/inkling2/attention.h>

#include <luci/inkling2/recipes.h>

#include <string>
#include <utility>

namespace luci::inkling2 {

Result<std::vector<TensorRecipe>> Attention::recipes(const WeightFile & file,
                                                     const LayerPlace & place) {
    Recipes recipes(file);
    const Config & config = place.config();
    const std::int64_t width = config.size(Size::embedding);
    const std::int64_t d = config.size(Size::head_width);
    const std::int64_t heads = config.size(Size::heads);
    const std::int64_t kv = config.size(Size::key_value_heads) * d;
    const std::int64_t taps = config.size(Size::taps);
    const std::int64_t relative = config.size(Size::relative_width);
    const std::int64_t extent = config.size(Size::relative_extent);
    const auto kept = recipes.keep({
        {place.name("attn_output.weight"), Shape(heads * d, width), Holds::matrix},
        {place.name("attn_q_clip.weight"), Shape(d, heads), Holds::f32},
        {place.name("attn_rel_bias.weight"), Shape(relative, extent), Holds::f32},
        {place.name("attn_rel_clip.weight"), Shape(relative, heads), Holds::f32},
        {place.name("attn_k_conv.weight"), Shape(taps, kv), Holds::f32},
        {place.name("attn_v_conv.weight"), Shape(taps, kv), Holds::f32},
        {place.name("attn_post_conv.weight"), Shape(taps, width), Holds::f32},
    });
    if (!kept) {
        return kept.error();
    }
    auto matrices = queries(file, place);
    if (!matrices) {
        return matrices;
    }
    recipes.append(std::move(*matrices));
    if (place.core()) {
        auto loop = controllers(file, place);
        if (!loop) {
            return loop;
        }
        recipes.append(std::move(*loop));
    }
    return recipes.take();
}

// Q, gate, relative features, sink, K and V as the file has them.
Result<std::vector<FileTensor>> Attention::matrices(const WeightFile & file,
                                                    const LayerPlace & place) {
    const Config & config = place.config();
    const std::int64_t width = config.size(Size::embedding);
    const std::int64_t heads = config.size(Size::heads);
    const std::int64_t d = config.size(Size::head_width);
    const std::int64_t kv = config.size(Size::key_value_heads) * d;
    const std::int64_t relative = config.size(Size::relative_width) * heads;
    return Recipes(file).find({
        {place.name("attn_q.weight"), Shape(width, heads * d), Holds::matrix},
        {place.name("attn_gate.weight"), Shape(width, heads * d), Holds::matrix},
        {place.name("attn_rel.weight"), Shape(width, relative), Holds::matrix},
        {place.name("attn_sink_proj.weight"), Shape(width, heads), Holds::matrix},
        {place.name("attn_k.weight"), Shape(width, kv), Holds::matrix},
        {place.name("attn_v.weight"), Shape(width, kv), Holds::matrix},
    });
}

// Only the matrices that some path multiplies are loaded, joined where the
// types allow it (spec section 2).
Result<std::vector<TensorRecipe>> Attention::queries(const WeightFile & file,
                                                     const LayerPlace & place) {
    Recipes recipes(file);
    const auto found = matrices(file, place);
    if (!found) {
        return found.error();
    }
    const std::vector<FileTensor> qgrs(found->begin(), found->begin() + 4);
    const FileTensor & k = (*found)[4];
    const FileTensor & v = (*found)[5];
    const ElementType type = qgrs.front().type();
    const bool global = place.window() == Window::global;
    const bool joinable =
        qgrs[1].type() == type && qgrs[2].type() == type && qgrs[3].type() == type;
    const bool all = joinable && !global && k.type() == type && v.type() == type;
    // A core layer also needs the paths of a pass with a loop message.
    const bool partly = !all || place.core();
    if (all) {
        recipes.join(place.name("wqkvgrs"), *found);
    }
    if (!joinable) {
        for (const FileTensor & one : qgrs) {
            recipes.keep(one);
        }
    } else if (partly) {
        recipes.join(place.name("wqgrs"), qgrs);
    }
    if (global) {
        auto dynamic = taps(file, place, k, v);
        if (!dynamic) {
            return dynamic;
        }
        recipes.append(std::move(*dynamic));
    } else if (partly) {
        recipes.keep(k);
        recipes.keep(v);
    }
    return recipes.take();
}

// K and V of a global layer with their taps. The joined products are used only
// if both exist.
Result<std::vector<TensorRecipe>> Attention::taps(const WeightFile & file,
                                                  const LayerPlace & place, const FileTensor & k,
                                                  const FileTensor & v) {
    Recipes recipes(file);
    const Config & config = place.config();
    const Shape shape(config.size(Size::embedding),
                      config.size(Size::taps) * config.size(Size::key_value_heads));
    const auto found = recipes.find(
        {{place.name("attn_k_conv_proj.weight"), shape, Holds::matrix},
         {place.name("attn_v_conv_proj.weight"), shape, Holds::matrix}});
    if (!found) {
        return found.error();
    }
    const FileTensor & k_taps = (*found)[0];
    const FileTensor & v_taps = (*found)[1];
    const bool k_joined = k.type() == k_taps.type();
    const bool v_joined = v.type() == v_taps.type();
    if (k_joined) {
        recipes.join(place.name("wk_dyn"), {k, k_taps});
    }
    if (v_joined) {
        recipes.join(place.name("wv_dyn"), {v, v_taps});
    }
    if (!k_joined || !v_joined) {
        for (const FileTensor * one : {&k, &v, &k_taps, &v_taps}) {
            recipes.keep(*one);
        }
    }
    return recipes.take();
}

// q8_0 copies, stacked over Q, K and V.
Result<std::vector<TensorRecipe>> Attention::controllers(const WeightFile & file,
                                                         const LayerPlace & place) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const auto rank = static_cast<std::int64_t>(place.config().loop()->gate_rank());
    std::vector<Wanted> down;
    std::vector<Wanted> gate_forget;
    for (const char * input : {"q", "k", "v"}) {
        const std::string prefix = place.name(std::string("loop_") + input + "_ctrl_");
        down.emplace_back(prefix + "down.weight", Shape(2 * width, rank), Holds::f32);
        for (const char * gate : {"gain.weight", "forget.weight"}) {
            gate_forget.emplace_back(prefix + gate, Shape(rank, width), Holds::f32);
        }
    }
    auto downs = recipes.find(down);
    if (!downs) {
        return downs.error();
    }
    auto gates = recipes.find(gate_forget);
    if (!gates) {
        return gates.error();
    }
    recipes.quantize(place.loop_name("ctrl_down_qkv"), Shape(2 * width, rank, 3),
                     std::move(*downs));
    recipes.quantize(place.loop_name("ctrl_gf_qkv"), Shape(rank, 2 * width, 3),
                     std::move(*gates));
    return recipes.take();
}

Attention::Attention(const LayerPlace & place, TensorSet weights)
    : weights_(std::move(weights)),
      window_(place.window()),
      queries_(chosen_queries(place, weights_)),
      keys_(chosen_keys(place, weights_)),
      output_(loaded(place, weights_, "attn_output.weight")),
      q_clip_(loaded(place, weights_, "attn_q_clip.weight")),
      relative_bias_(loaded(place, weights_, "attn_rel_bias.weight")),
      relative_clip_(loaded(place, weights_, "attn_rel_clip.weight")),
      k_convolution_(loaded(place, weights_, "attn_k_conv.weight")),
      v_convolution_(loaded(place, weights_, "attn_v_conv.weight")),
      post_convolution_(loaded(place, weights_, "attn_post_conv.weight")),
      controllers_(chosen_controllers(place, weights_)) {}

StoredTensor Attention::loaded(const LayerPlace & place, const TensorSet & weights,
                               const std::string & suffix) {
    return *weights.find(place.name(suffix));
}

QueryMatrices Attention::chosen_queries(const LayerPlace & place, const TensorSet & weights) {
    const auto queries = weights.find(place.name("wqgrs"));
    if (const auto all = weights.find(place.name("wqkvgrs"))) {
        if (queries) {
            return AllJoinedInCore(*all, *queries);
        }
        return AllJoined(*all);
    }
    if (queries) {
        return QueriesJoined(*queries);
    }
    return SeparateQueries(loaded(place, weights, "attn_q.weight"),
                           loaded(place, weights, "attn_gate.weight"),
                           loaded(place, weights, "attn_rel.weight"),
                           loaded(place, weights, "attn_sink_proj.weight"));
}

KeyMatrices Attention::chosen_keys(const LayerPlace & place, const TensorSet & weights) {
    if (place.window() == Window::sliding) {
        if (!weights.find(place.name("attn_k.weight"))) {
            return KeysInQueries();
        }
        return SlidingKeys(loaded(place, weights, "attn_k.weight"),
                           loaded(place, weights, "attn_v.weight"));
    }
    const auto k = weights.find(place.name("wk_dyn"));
    const auto v = weights.find(place.name("wv_dyn"));
    if (k && v) {
        return JoinedTaps(*k, *v);
    }
    return SeparateTaps(loaded(place, weights, "attn_k.weight"),
                        loaded(place, weights, "attn_v.weight"),
                        loaded(place, weights, "attn_k_conv_proj.weight"),
                        loaded(place, weights, "attn_v_conv_proj.weight"));
}

CoreControllers Attention::chosen_controllers(const LayerPlace & place,
                                              const TensorSet & weights) {
    if (!place.core()) {
        return std::monostate();
    }
    return LoopControllers(*weights.find(place.loop_name("ctrl_down_qkv")),
                           *weights.find(place.loop_name("ctrl_gf_qkv")));
}

QueryWeights Attention::query_weights() const {
    if (std::holds_alternative<SeparateQueries>(queries_)) {
        return QueryWeights::separate;
    }
    return std::holds_alternative<QueriesJoined>(queries_) ? QueryWeights::queries_joined
                                                           : QueryWeights::all_joined;
}

TapWeights Attention::tap_weights() const {
    if (std::holds_alternative<JoinedTaps>(keys_)) {
        return TapWeights::joined;
    }
    return std::holds_alternative<SeparateTaps>(keys_) ? TapWeights::separate
                                                       : TapWeights::none;
}

}  // namespace luci::inkling2
