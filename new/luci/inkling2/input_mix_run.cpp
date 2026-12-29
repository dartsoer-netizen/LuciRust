#include <luci/inkling2/input_mix.h>

#include <luci/inkling2/ops/block_mix.h>

namespace luci::inkling2 {

Tensor InputMix::mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                     std::span<const Tensor> blocks) {
    const Tensor weights = step.use(query);
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(epsilon).over(current, weights, NoSource(), blocks);
}

Tensor InputMix::mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                     std::span<const Tensor> blocks, const StoredTensor & norm) {
    const Tensor weights = step.use(query);
    const Tensor norm_weight = step.use(norm);
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(epsilon).over(current, weights, norm_weight, blocks);
}

AttentionInput InputMix::attention(TargetStep & step, const Stream & stream) const {
    // Layer 0 has no earlier block to mix in.
    if (!attention_query_) {
        return AttentionInput(step.rms_norm(stream.hidden(), attention_norm_));
    }
    const Tensor mixed =
        mix(step, stream.hidden(), *attention_query_, stream.blocks(), attention_norm_);
    if (window_ == Window::sliding) {
        return AttentionInput(mixed);
    }
    // [H, 3, T]: a row of a column is a plane here, the columns are a row apart.
    return AttentionInput::columns(mixed, step.tokens(), mixed.stride(Axis::z),
                                   mixed.stride(Axis::y));
}

Tensor InputMix::attention_unnormed(TargetStep & step, const Stream & stream) const {
    if (!attention_query_) {
        return stream.hidden();
    }
    const Tensor mixed = mix(step, stream.hidden(), *attention_query_, stream.blocks());
    return window_ == Window::sliding ? mixed
                                      : mixed.permute(Axis::x, Axis::z, Axis::y, Axis::w);
}

Tensor InputMix::ffn(TargetStep & step, const Stream & stream, const Tensor & x) const {
    return mix(step, x, ffn_query_, stream.blocks(), ffn_norm_);
}

Tensor InputMix::ffn_unnormed(TargetStep & step, const Stream & stream, const Tensor & x) const {
    return mix(step, x, ffn_query_, stream.blocks());
}

Messages InputMix::messages(TargetStep & step, const Stream & stream) const {
    return Messages(mix(step, stream.bank_output(), std::get<StoredTensor>(message_query_), stream.bank()));
}

}  // namespace luci::inkling2
