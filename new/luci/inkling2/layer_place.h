#pragma once

#include <luci/inkling2/config.h>

#include <cstddef>
#include <optional>
#include <string>

namespace luci::inkling2 {

// Where a physical layer stands in the model.
class LayerPlace {
public:
    LayerPlace(const Config & config, std::size_t layer) : config_(config), layer_(layer) {}

    const Config & config() const { return config_; }
    std::size_t layer() const { return layer_; }
    Window window() const { return config_.window(layer_); }
    // The index of a core layer of the loop.
    std::optional<std::size_t> core() const {
        const auto & loop = config_.loop();
        if (!loop || layer_ < loop->start() || layer_ >= loop->end()) {
            return std::nullopt;
        }
        return layer_ - loop->start();
    }
    // The width of the loop controllers of a core layer, none for another.
    std::optional<std::size_t> core_gate_rank() const {
        const std::optional<LoopRange> & loop = config_.loop();
        if (!loop || !core()) {
            return std::nullopt;
        }
        return loop->gate_rank();
    }
    // "blk.N." and `suffix`.
    std::string name(const std::string & suffix) const {
        return "blk." + std::to_string(layer_) + "." + suffix;
    }
    // "loop.N." and `suffix`, for a core layer.
    std::string loop_name(const std::string & suffix) const {
        return "loop." + std::to_string(core().value_or(0)) + "." + suffix;
    }

private:
    const Config & config_;  // borrowed for the time of loading
    std::size_t layer_;
};

}  // namespace luci::inkling2
