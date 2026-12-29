#include <luci/graph/tensor_filler.h>

#include <luci/graph/ggml/quantizer.h>

#include <algorithm>
#include <cstring>
#include <span>

namespace luci {
namespace {

constexpr std::size_t chunk = std::size_t{32} * 1024 * 1024;

}  // namespace

// Bytes that `source` takes in the target.
Result<std::size_t> TensorFiller::encoded(const Tensor & target, const TensorRecipe & recipe,
                                          const FileTensor & source) const {
    if (recipe.encoding() == Encoding::copy) {
        return source.bytes();
    }
    // Else the target may hold no whole row of the source.
    if (target.shape().size(Axis::x) != source.shape().size(Axis::x)) {
        return Error("the rows of " + source.name() + " are not as long as those of " +
                     recipe.name());
    }
    const auto row = static_cast<std::size_t>(source.shape().size(Axis::x));
    const auto rows = static_cast<std::size_t>(target.shape().elements()) / row;
    return static_cast<std::size_t>(source.shape().elements()) / row * (target.bytes() / rows);
}

Result<void> TensorFiller::fill(Tensor target, const TensorRecipe & recipe) {
    std::size_t at = 0;
    for (const FileTensor & source : recipe.sources()) {
        const Result<std::size_t> size = encoded(target, recipe, source);
        if (!size) {
            return size.error();
        }
        if (at + *size > target.bytes()) {
            return Error("the sources of " + recipe.name() + " are more than it holds");
        }
        const Result<void> written = recipe.encoding() == Encoding::copy
                                         ? copy(target, source, at)
                                         : quantize(target, source, at);
        if (!written) {
            return written.error();
        }
        at += *size;
    }
    if (at != target.bytes()) {
        return Error("the sources of " + recipe.name() + " do not fill it");
    }
    return {};
}

Result<void> TensorFiller::copy(Tensor target, const FileTensor & source, std::size_t at) {
    for (std::size_t done = 0; done < source.bytes(); done += chunk) {
        const auto chars = file_.read(source, done, std::min(chunk, source.bytes() - done));
        if (!chars) {
            return chars.error();
        }
        target.write(memory_, std::as_bytes(std::span(*chars)), at + done);
    }
    return {};
}

Result<void> TensorFiller::quantize(Tensor target, const FileTensor & source,
                                    std::size_t at) {
    if (source.type() != ElementType::f32) {
        return Error("the source " + source.name() + " of q8_0 is not f32");
    }
    const std::int64_t row = source.shape().size(Axis::x);
    const std::size_t row_bytes = static_cast<std::size_t>(row) * sizeof(float);
    const std::size_t step = std::max(chunk / row_bytes, std::size_t{1}) * row_bytes;
    for (std::size_t done = 0; done < source.bytes(); done += step) {
        const auto chars = file_.read(source, done, std::min(step, source.bytes() - done));
        if (!chars) {
            return chars.error();
        }
        std::vector<float> values(chars->size() / sizeof(float));
        std::memcpy(values.data(), chars->data(), chars->size());
        const Result<std::vector<std::byte>> blocks = ggml::Quantizer::q8_0(values, row);
        if (!blocks) {
            return blocks.error();
        }
        target.write(memory_, *blocks, at);
        at += blocks->size();
    }
    return {};
}

}  // namespace luci
