#include <luci/inkling2/attention.h>

#include <luci/inkling2/ops/attention.h>


namespace luci::inkling2 {
namespace {

// The conv state holds K, V, the attention post-conv and the FFN post-conv.
class ConvChannels {
public:
    explicit ConvChannels(const Config & config)
        : keys_(static_cast<int>(config.size(Size::key_value_heads) *
                                 config.size(Size::head_width))) {}
    ops::Channels k() const { return channels(0); }
    ops::Channels v() const { return channels(keys_); }
    ops::Channels post() const { return channels(2 * keys_); }

private:
    static ops::Channels channels(int offset) {
        return ops::Channels(offset, ops::StateWrite::in_place);
    }
    int keys_;
};

}  // namespace

AttentionInput Attention::steer(TargetStep & step, const Tensor & x, const Tensor & messages,
                                const StoredTensor & norm) const {
    const Tensor steered =
        std::get<LoopControllers>(controllers_).steer(step, x, messages, norm);
    return AttentionInput::columns(steered, step.tokens(), steered.stride(Axis::y),
                                   steered.stride(Axis::z));
}

AttentionProjection Attention::project(TargetStep & step, const AttentionInput & input) const {
    if (const auto * all = std::get_if<AllJoined>(&queries_)) {
        return all->project(step, input.q());
    }
    if (const auto * core = std::get_if<AllJoinedInCore>(&queries_)) {
        if (input.source() == InputSource::shared) {
            return core->project(step, input.q());
        }
        const QueryProjection queries =
            QueriesJoined(core->queries()).project(step, input.q());
        return AttentionProjection(queries, keys(step, input));
    }
    const auto * joined = std::get_if<QueriesJoined>(&queries_);
    const QueryProjection queries =
        joined ? joined->project(step, input.q())
               : std::get<SeparateQueries>(queries_).project(step, input.q());
    return AttentionProjection(queries, keys(step, input));
}

ProjectedKeys Attention::keys(TargetStep & step, const AttentionInput & input) const {
    if (const auto * sliding = std::get_if<SlidingKeys>(&keys_)) {
        return sliding->project(step, input);
    }
    if (const auto * joined = std::get_if<JoinedTaps>(&keys_)) {
        return joined->project(step, input);
    }
    return std::get<SeparateTaps>(keys_).project(step, input);
}

Tensor Attention::run(TargetStep & step, const AttentionInput & input,
                      const LinearState & state) const {
    const AttentionProjection projection = project(step, input);
    const Tensor attended = std::visit(
        [&](const auto & keys) { return attend(step, projection.queries(), keys, state); },
        projection.keys());
    return step.use(output_).mul_mat(attended);
}

int Attention::window_size(const Config & config) const {
    return window_ == Window::sliding ? static_cast<int>(config.size(Size::sliding_window)) : 0;
}

ops::KvWrite Attention::kv_write(const Config & config) const {
    return ops::KvWrite(static_cast<int>(config.size(Size::head_width)),
                        static_cast<int>(config.size(Size::key_value_heads)),
                        window_size(config), config.constant(Constant::qk_clip),
                        config.constant(Constant::rms_epsilon));
}

Tensor Attention::clipped(TargetStep & step, const QueryProjection & queries) const {
    const Config & config = step.config();
    const ops::ClipAndRelativeTable::Sizes sizes(config.size(Size::head_width),
                                                 config.size(Size::relative_width),
                                                 config.size(Size::heads));
    const ops::ClipAndRelativeTable::Clips clips(config.constant(Constant::qk_clip),
                                                 config.constant(Constant::relative_clip),
                                                 config.constant(Constant::rms_epsilon));
    // Only global layers scale the clip norms with the position.
    const auto scaling =
        window_ == Window::global
            ? ops::ClipAndRelativeTable::Scaling::logarithmic(
                  config.size(Size::log_scale_floor), config.constant(Constant::log_scale_alpha))
            : ops::ClipAndRelativeTable::Scaling::none();
    const Tensor q_clip = step.use(q_clip_);
    const Tensor relative_clip = step.use(relative_clip_);
    const Tensor relative_bias = step.use(relative_bias_);
    const ops::ClipAndRelativeTable::Inputs inputs(queries.q(), q_clip, queries.relative(),
                                                   relative_clip, step.positions(),
                                                   relative_bias, queries.sink());
    return ops::ClipAndRelativeTable(sizes, clips, scaling).over(inputs);
}

Tensor Attention::read(TargetStep & step, const QueryProjection & queries,
                       const LinearState & state, const Tensor & k_write,
                       const Tensor & v_write) const {
    const Config & config = step.config();
    const std::int64_t width = config.size(Size::head_width);
    const std::int64_t heads = config.size(Size::heads);
    // The relative distances and one entry for the keys beyond them.
    const std::int64_t distances = relative_bias_.shape().size(Axis::y) + 1;
    const Tensor both = clipped(step, queries);
    const std::size_t element = both.stride(Axis::x);
    const auto bytes = [element](std::int64_t count) {
        return static_cast<std::size_t>(count) * element;
    };
    const Tensor q = both.view(Shape(width, heads, step.tokens()), bytes(width),
                               bytes(width * heads), 0);
    const Tensor table =
        both.view(Shape(distances, heads, step.tokens()), bytes(distances),
                  bytes(distances * heads), bytes(width * heads * step.tokens()));
    const Tensor k_cache = step.use(state.k()).tensor();
    const Tensor v_cache = step.use(state.v()).tensor();
    const ops::KvPair cache(k_cache, v_cache);
    const ops::KvPair writes(k_write, v_write);
    const ops::Attend::Inputs inputs(q, cache, table, step.meta(), writes, queries.gate());
    const ops::Attend operation(window_size(config),
                                static_cast<int>(config.size(Size::relative_extent)));
    return operation.over(inputs);
}

Tensor Attention::write(TargetStep & step, const Tensor & raw, ops::CacheSide side,
                        const NodeSource & taps, const LinearState & state) const {
    const ConvChannels channels(step.config());
    const bool k = side == ops::CacheSide::k;
    const Tensor static_taps = step.use(k ? k_convolution_ : v_convolution_);
    const ops::ConvolutionKvWrite::Inputs inputs(raw, static_taps, step.positions(), taps);
    const ops::CacheTarget target(step.use(state.conv_state()),
                                  step.use(k ? state.k() : state.v()));
    return ops::ConvolutionKvWrite(k ? channels.k() : channels.v(), kv_write(step.config()),
                                   side)
        .over(inputs, target);
}

Tensor Attention::attend(TargetStep & step, const QueryProjection & queries,
                         const PlainKeys & keys, const LinearState & state) const {
    if (step.kernels().kv_write() == KvWriteKernel::each) {
        const Tensor k_write = write(step, keys.k(), ops::CacheSide::k, NoSource(), state);
        const Tensor v_write = write(step, keys.v(), ops::CacheSide::v, NoSource(), state);
        return read(step, queries, state, k_write, v_write);
    }
    const Tensor k_static_taps = step.use(k_convolution_);
    const Tensor v_static_taps = step.use(v_convolution_);
    const ops::KvPair inputs(keys.k(), keys.v());
    const ops::KvPair static_taps(k_static_taps, v_static_taps);
    const ops::CacheTargets targets(step.use(state.conv_state()), step.use(state.k()),
                                    step.use(state.v()));
    const ops::ConvolutionKvWriteBoth operation(kv_write(step.config()),
                                                ops::StateWrite::in_place);
    const Tensor written = operation.over(inputs, static_taps, step.positions(), targets);
    return read(step, queries, state, written, written);
}

Tensor Attention::attend(TargetStep & step, const QueryProjection & queries,
                         const TappedKeys & keys, const LinearState & state) const {
    const Tensor k_write = write(step, keys.k(), ops::CacheSide::k, keys.k_taps(), state);
    const Tensor v_write = write(step, keys.v(), ops::CacheSide::v, keys.v_taps(), state);
    return read(step, queries, state, k_write, v_write);
}

Tensor Attention::restart(TargetStep & step, const Tensor & out,
                          const LinearState & state) const {
    return ops::Convolution(ConvChannels(step.config()).post())
        .over(out, step.use(post_convolution_), step.use(state.conv_state()));
}

Tensor Attention::add(TargetStep & step, const Tensor & out, const Tensor & residual,
                      const LinearState & state) const {
    return ops::ConvolutionAdd(ConvChannels(step.config()).post())
        .over(out, step.use(post_convolution_), step.use(state.conv_state()), residual);
}

}  // namespace luci::inkling2
