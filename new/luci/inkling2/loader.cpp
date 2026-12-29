#include <luci/inkling2/loader.h>

#include <luci/inkling2/recipes.h>

#include <utility>

namespace luci::inkling2 {

Result<LoopSchedule> Loader::schedule() const {
    const auto layers = static_cast<std::size_t>(config_.size(Size::layers));
    if (!config_.loop()) {
        return LoopSchedule::single(layers);
    }
    return LoopSchedule::looped(layers, *config_.loop());
}

Result<Inkling2Model> Loader::model() {
    auto visits = schedule();
    if (!visits) {
        return visits.error();
    }
    auto embedding_set = upload(embedding());
    if (!embedding_set) {
        return embedding_set.error();
    }
    auto all = layers();
    if (!all) {
        return all.error();
    }
    auto head = upload(Head::recipes(file_, config_));
    if (!head) {
        return head.error();
    }
    return Inkling2Model(config_, std::move(*visits), std::move(*embedding_set), std::move(*all),
                         Head(std::move(*head)));
}

Result<std::vector<Layer>> Loader::layers() {
    std::vector<Layer> all;
    for (std::int64_t i = 0; i < config_.size(Size::layers); ++i) {
        auto next = layer(LayerPlace(config_, static_cast<std::size_t>(i)));
        if (!next) {
            return next.error();
        }
        all.push_back(std::move(*next));
    }
    return all;
}

Result<Layer> Loader::layer(const LayerPlace & place) {
    auto mix = upload(InputMix::recipes(file_, place));
    if (!mix) {
        return mix.error();
    }
    auto attention = upload(Attention::recipes(file_, place));
    if (!attention) {
        return attention.error();
    }
    auto experts = upload(Experts::recipes(file_, place));
    if (!experts) {
        return experts.error();
    }
    auto bank = upload(ExpertBank::recipes(file_, place));
    if (!bank) {
        return bank.error();
    }
    const bool starts =
        place.layer() % static_cast<std::size_t>(config_.size(Size::block_size)) == 0;
    return Layer(starts ? BlockRole::starts : BlockRole::continues, InputMix(place, std::move(*mix)), Attention(place, std::move(*attention)),
                 Experts(place, std::move(*experts), ExpertBank(place, std::move(*bank))));
}

Result<std::vector<TensorRecipe>> Loader::embedding() const {
    Recipes recipes(file_);
    const std::int64_t width = config_.size(Size::embedding);
    const auto kept = recipes.keep({
        {"token_embd.weight", Shape(width, config_.size(Size::vocabulary)), Holds::matrix},
        {"token_embd_norm.weight", Shape(width), Holds::f32},
    });
    if (!kept) {
        return kept.error();
    }
    return recipes.take();
}

Result<TensorSet> Loader::upload(Result<std::vector<TensorRecipe>> recipes) {
    if (!recipes) {
        return recipes.error();
    }
    return backend_.load(file_, *recipes);
}

}  // namespace luci::inkling2
