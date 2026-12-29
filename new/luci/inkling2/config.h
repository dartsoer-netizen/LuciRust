#pragma once

#include <luci/graph/result.h>
#include <luci/graph/weight_file.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// A whole number of the metadata, spec section 1.
enum class Size {
    layers,
    embedding,
    heads,
    key_value_heads,
    head_width,
    expert_width,
    experts,
    experts_used,
    vocabulary,
    vocabulary_unpadded,
    sliding_window,
    relative_width,
    relative_extent,
    taps,
    block_size,
    log_scale_floor,
    context_length,
    // The token ids may be 0, all numbers before them may not.
    eos_token,
    eot_token,
    count,
};

// A real number of the metadata.
enum class Constant {
    log_scale_alpha,
    rms_epsilon,
    qk_clip,
    relative_clip,
    situ_beta,
    situ_linear_beta,
    router_scale,
    logit_softcap,
    count,
};

// Which tokens the attention of a layer sees.
enum class Window { sliding, global };

// The layers [start, end) that run `passes` times.
class LoopRange {
public:
    LoopRange(std::size_t start, std::size_t end, std::size_t passes, std::size_t gate_rank)
        : start_(start), end_(end), passes_(passes), gate_rank_(gate_rank) {}

    std::size_t start() const { return start_; }
    std::size_t end() const { return end_; }
    std::size_t passes() const { return passes_; }
    // Width of the low-rank loop controllers.
    std::size_t gate_rank() const { return gate_rank_; }

private:
    std::size_t start_;
    std::size_t end_;
    std::size_t passes_;
    std::size_t gate_rank_;
};

// What the metadata of a model says.
class Config {
public:
    using Sizes = std::array<std::uint32_t, static_cast<std::size_t>(Size::count)>;
    using Constants = std::array<float, static_cast<std::size_t>(Constant::count)>;

    // The metadata of an Inkling2 file. Every key is required, except the three
    // that a neighbouring key stands in for (spec section 1). Refuses the sizes
    // that the kernels cannot run, see KernelLimits.
    static Result<Config> read(const WeightFile & file);
    // The full key of a size in the file that the model is from.
    std::string key(Size size) const;

    Config(const Sizes & sizes, const Constants & constants, std::vector<Window> windows)
        : sizes_(sizes), constants_(constants), windows_(std::move(windows)) {}
    Config(const Sizes & sizes, const Constants & constants, std::vector<Window> windows,
           const LoopRange & loop)
        : sizes_(sizes), constants_(constants), windows_(std::move(windows)), loop_(loop) {}

    std::int64_t size(Size size) const { return sizes_.at(static_cast<std::size_t>(size)); }
    float constant(Constant constant) const {
        return constants_.at(static_cast<std::size_t>(constant));
    }
    Window window(std::size_t layer) const { return windows_.at(layer); }
    // None for a model without a loop.
    const std::optional<LoopRange> & loop() const { return loop_; }

private:
    Sizes sizes_;
    Constants constants_;
    std::vector<Window> windows_;
    std::optional<LoopRange> loop_;
};

}  // namespace luci::inkling2
