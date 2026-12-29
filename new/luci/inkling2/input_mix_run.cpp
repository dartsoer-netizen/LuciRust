#include <luci/inkling2/input_mix.h>

#include <luci/inkling2/ops/block_mix.h>

#include <vector>

namespace luci::inkling2 {

Tensor InputMix::mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                     std::span<const Tensor> blocks) {
    std::vector<Tensor> others{step.use(query)};
    others.insert(others.end(), blocks.begin(), blocks.end());
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(ops::MixNorm::none, epsilon).over(current, others);
}

Tensor InputMix::mix(TargetStep & step, const Tensor & current, const StoredTensor & query,
                     std::span<const Tensor> blocks, const StoredTensor & norm) {
    std::vector<Tensor> others{step.use(query), step.use(norm)};
    others.insert(others.end(), blocks.begin(), blocks.end());
    const float epsilon = step.config().constant(Constant::rms_epsilon);
    return ops::BlockMix(ops::MixNorm::given, epsilon).over(current, others);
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
    const auto strides = mixed.strides();
    return AttentionInput::columns(mixed, step.tokens(), strides[2], strides[1]);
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
    return Messages(mix(step, stream.bank_output(), *message_query_, stream.bank()));
}

}  // namespace luci::inkling2
