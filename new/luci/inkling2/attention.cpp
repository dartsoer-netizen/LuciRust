#include <luci/inkling2/attention.h>

#include <luci/inkling2/recipes.h>

#include <algorithm>
#include <string>
#include <utility>

namespace luci::inkling2 {
namespace {

// The matrices of Q, the gate, the relative features, the sink, K and V as the
// file has them.
class AttentionMatrices {
public:
    static Result<AttentionMatrices> find(const WeightFile & file, const LayerPlace & place) {
        const Config & config = place.config();
        const std::int64_t width = config.size(Size::embedding);
        const std::int64_t heads = config.size(Size::heads);
        const std::int64_t d = config.size(Size::head_width);
        const std::int64_t kv = config.size(Size::key_value_heads) * d;
        const std::int64_t relative = config.size(Size::relative_width) * heads;
        const Recipes recipes(file);
        const auto one = [&](const char * suffix, std::int64_t rows) {
            return recipes.find_one(
                {place.name(suffix), Shape(width, rows), Holds::matrix});
        };
        const auto q = one("attn_q.weight", heads * d);
        const auto gate = one("attn_gate.weight", heads * d);
        const auto rel = one("attn_rel.weight", relative);
        const auto sink = one("attn_sink_proj.weight", heads);
        const auto k = one("attn_k.weight", kv);
        const auto v = one("attn_v.weight", kv);
        // The first one that is missing or wrong gives the Error.
        for (const Result<FileTensor> * found : {&q, &gate, &rel, &sink, &k, &v}) {
            if (!*found) {
                return found->error();
            }
        }
        return AttentionMatrices(*q, *gate, *rel, *sink, *k, *v);
    }

    const FileTensor & k() const { return k_; }
    const FileTensor & v() const { return v_; }
    // The rows of a joined product are in this order, which Rows reads back: the
    // ones of Q, then with them K and V.
    std::vector<FileTensor> queries() const { return {q_, gate_, relative_, sink_}; }
    std::vector<FileTensor> all() const { return {q_, gate_, relative_, sink_, k_, v_}; }

private:
    AttentionMatrices(FileTensor q, FileTensor gate, FileTensor relative, FileTensor sink,
                      FileTensor k, FileTensor v)
        : q_(std::move(q)), gate_(std::move(gate)), relative_(std::move(relative)),
          sink_(std::move(sink)), k_(std::move(k)), v_(std::move(v)) {}

    FileTensor q_;
    FileTensor gate_;
    FileTensor relative_;
    FileTensor sink_;
    FileTensor k_;
    FileTensor v_;
};

}  // namespace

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
    if (const std::optional<std::size_t> rank = place.core_gate_rank()) {
        auto loop = controllers(file, place, *rank);
        if (!loop) {
            return loop;
        }
        recipes.append(std::move(*loop));
    }
    return recipes.take();
}

// Only the matrices that some path multiplies are loaded, joined where the
// types allow it (spec section 2).
Result<std::vector<TensorRecipe>> Attention::queries(const WeightFile & file,
                                                     const LayerPlace & place) {
    Recipes recipes(file);
    const auto found = AttentionMatrices::find(file, place);
    if (!found) {
        return found.error();
    }
    const std::vector<FileTensor> qgrs = found->queries();
    const FileTensor & k = found->k();
    const FileTensor & v = found->v();
    const ElementType type = qgrs.front().type();
    const bool global = place.window() == Window::global;
    const bool joinable = std::ranges::all_of(
        qgrs, [type](const FileTensor & one) { return one.type() == type; });
    const bool all = joinable && !global && k.type() == type && v.type() == type;
    // A core layer also needs the paths of a pass with a loop message.
    const bool partly = !all || place.core();
    if (all) {
        recipes.join(place.name("wqkvgrs"), found->all());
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
    const auto k_taps =
        recipes.find_one({place.name("attn_k_conv_proj.weight"), shape, Holds::matrix});
    if (!k_taps) {
        return k_taps.error();
    }
    const auto v_taps =
        recipes.find_one({place.name("attn_v_conv_proj.weight"), shape, Holds::matrix});
    if (!v_taps) {
        return v_taps.error();
    }
    const bool k_joined = k.type() == k_taps->type();
    const bool v_joined = v.type() == v_taps->type();
    if (k_joined) {
        recipes.join(place.name("wk_dyn"), {k, *k_taps});
    }
    if (v_joined) {
        recipes.join(place.name("wv_dyn"), {v, *v_taps});
    }
    if (!k_joined || !v_joined) {
        for (const FileTensor * one : {&k, &v, &*k_taps, &*v_taps}) {
            recipes.keep(*one);
        }
    }
    return recipes.take();
}

// q8_0 copies, stacked over Q, K and V.
Result<std::vector<TensorRecipe>> Attention::controllers(const WeightFile & file,
                                                         const LayerPlace & place,
                                                         std::size_t gate_rank) {
    Recipes recipes(file);
    const std::int64_t width = place.config().size(Size::embedding);
    const auto rank = static_cast<std::int64_t>(gate_rank);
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
    return weights.at(place.name(suffix));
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
    return LoopControllers(weights.at(place.loop_name("ctrl_down_qkv")),
                           weights.at(place.loop_name("ctrl_gf_qkv")));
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
