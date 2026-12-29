#include <luci/inkling2/layer.h>

#include <luci/inkling2/ops/experts.h>

#include <array>

namespace luci::inkling2 {

void Layer::run(TargetStep & step, Stream & stream, const LinearState & state) const {
    const AttentionInput input = input_mix_.attention(step, stream);
    const Tensor x = attend(step, stream, input, state);
    feed_forward(step, stream, input_mix_.ffn(step, stream, x), x, state);
}

void Layer::run_steered(TargetStep & step, Stream & stream, const LinearState & state) const {
    const Messages messages = input_mix_.messages(step, stream);
    const Tensor unnormed = input_mix_.attention_unnormed(step, stream);
    const AttentionInput input =
        attention_.steer(step, unnormed, messages.qkv(), input_mix_.attention_norm());
    const Tensor x = attend(step, stream, input, state);
    const Tensor y = experts_.steer(step, input_mix_.ffn_unnormed(step, stream, x),
                                    messages.ffn(), input_mix_.ffn_norm());
    feed_forward(step, stream, y, x, state);
}

Tensor Layer::attend(TargetStep & step, Stream & stream, const AttentionInput & input,
                     const LinearState & state) const {
    const Tensor out = attention_.run(step, input, state);
    if (role_ == BlockRole::continues) {
        return attention_.add(step, out, stream.hidden(), state);
    }
    const Tensor restarted = attention_.restart(step, out, state);
    stream.push_block(stream.hidden());
    return restarted;
}

void Layer::feed_forward(TargetStep & step, Stream & stream, const Tensor & y, const Tensor & x,
                         const LinearState & state) const {
    const Experts::Unsummed experts = experts_.run(step, y);
    const int offset = static_cast<int>(
        2 * step.config().size(Size::key_value_heads) * step.config().size(Size::head_width) +
        step.config().size(Size::embedding));
    const ops::Channels channels(offset, ops::StateWrite::in_place);
    if (experts.sum() == Experts::SumKernel::with_convolution) {
        const std::array others{experts.weights(), experts.ids(), experts.convolution(), x};
        stream.advance(ops::ExpertSum(channels).over(experts.outputs(), others,
                                                     step.use(state.conv_state())));
        return;
    }
    const std::array chosen{experts.weights(), experts.ids()};
    const Tensor sum = experts.sum() == Experts::SumKernel::masked
                           ? ops::MaskedSum().over(experts.outputs(), chosen)
                           : experts.outputs().weighted_sum(experts.weights());
    stream.advance(ops::ConvolutionAdd(channels).over(sum, experts.convolution(),
                                                      step.use(state.conv_state()), x));
}

}  // namespace luci::inkling2
