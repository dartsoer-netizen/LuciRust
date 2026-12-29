#include <luci/inkling2/chunk_buffers.h>

#include <luci/inkling2/target_key.h>

#include <string>

namespace luci::inkling2 {

Result<std::vector<PersistentTensor>> ChunkBuffers::several(Backend & backend, const Shape & shape,
                                                            std::size_t count) {
    std::vector<PersistentTensor> tensors;
    tensors.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        Result<PersistentTensor> tensor = backend.persistent(shape);
        if (!tensor) {
            return tensor.error();
        }
        tensors.push_back(std::move(*tensor));
    }
    return tensors;
}

Result<ChunkBuffers> ChunkBuffers::create(Backend & backend, const Inkling2Model & model,
                                          std::int64_t tokens) {
    if (tokens < 1) {
        return Error("a chunk has at least 1 token, not " + std::to_string(tokens));
    }
    const Result<WavefrontLayout> layout = WavefrontLayout::of(model);
    if (!layout) {
        return layout.error();
    }
    const Shape shape(model.config().size(Size::embedding), tokens);
    Result<std::vector<PersistentTensor>> states = several(backend, shape, 2);
    Result<std::vector<PersistentTensor>> blocks = several(backend, shape, layout->blocks());
    Result<std::vector<PersistentTensor>> taps = several(backend, shape, TapPoints::count);
    if (!states || !blocks || !taps) {
        return !states ? states.error() : !blocks ? blocks.error() : taps.error();
    }
    return ChunkBuffers(std::move(states->front()), std::move(states->back()), std::move(*blocks),
                        std::move(*taps));
}

}  // namespace luci::inkling2
