#include <luci/inkling2/ops/attention.h>

#include <luci/inkling2/ops/hand_made_node.h>

#include <array>

namespace luci::inkling2::ops {

ggml_tensor * ClipAndRelativeTable::node(ggml_context * context,
                                         std::span<ggml_tensor * const> sources) const {
    const bool positions = scaling_.reads_positions();
    const std::array<ggml_tensor *, 7> placed{
        sources[0], sources[1], sources[2], sources[3], positions ? sources[4] : nullptr,
        sources[positions ? 5 : 4], sources[positions ? 6 : 5]};
    const std::int64_t tokens = sources[0]->ne[1];
    const std::int64_t extent = placed[5]->ne[1];
    const std::int64_t elements =
        (sizes_.head_width() + extent + 1) * sizes_.heads() * tokens;
    return HandMadeNode::make(context, GGML_INKLING2_FUSED_CLIP_QR_REL_TABLE, GGML_TYPE_F32,
                              Shape(elements), placed)
        .integer(1, static_cast<int>(sizes_.head_width()))
        .integer(2, static_cast<int>(sizes_.relative_width()))
        .integer(3, static_cast<int>(sizes_.heads()))
        .real(4, clips_.q())
        .real(5, clips_.relative())
        .real(6, clips_.epsilon())
        .integer(7, static_cast<int>(scaling_.floor()))
        .real(8, scaling_.alpha())
        .tensor();
}

ggml_tensor * Attend::node(ggml_context * context,
                           std::span<ggml_tensor * const> sources) const {
    // The whole cache of one device, with the sink entry.
    return ggml_inkling2_attn_rel(context, sources[0], sources[1], sources[2], sources[3],
                                  sources[4], sources[5], sources[6], sources[7], window_,
                                  relative_extent_, /*partial=*/0, /*include_sink=*/1);
}

}  // namespace luci::inkling2::ops
