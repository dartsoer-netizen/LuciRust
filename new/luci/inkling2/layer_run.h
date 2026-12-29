#pragma once

#include <luci/inkling2/kv_storage.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/stream.h>
#include <luci/inkling2/target_step.h>

#include <cstddef>
#include <span>
#include <vector>

namespace luci::inkling2 {

// The visits [first, end) of the schedule.
class Visits {
public:
    Visits(std::size_t first, std::size_t end) : first_(first), end_(end) {}

    std::size_t first() const { return first_; }
    std::size_t end() const { return end_; }
    std::size_t size() const { return end_ - first_; }

private:
    std::size_t first_;
    std::size_t end_;
};

// Runs layer visits on a stream, each on its KV state. It borrows the model and
// the KV storage.
class LayerRun {
public:
    LayerRun(const Inkling2Model & model, const KvStorage & kv) : model_(model), kv_(kv) {}

    // Bounds the tensors and nodes of a graph that runs `visits` visits.
    static std::size_t capacity(std::size_t visits) {
        return tensors_besides + visits * tensors_per_visit;
    }

    // Returns the inputs of those of `taps`, ascending visits, that are among
    // `visits`.
    std::vector<Tensor> run(TargetStep & step, Stream & stream, const Visits & visits,
                            std::span<const std::size_t> taps) const;

private:
    // For one visit, of which the recorded steps take about 40, and for what is
    // outside the visits.
    static constexpr std::size_t tensors_per_visit = 96;
    static constexpr std::size_t tensors_besides = 1024;

    const Inkling2Model & model_;  // of the builder that made this
    const KvStorage & kv_;         // of the builder that made this
};

}  // namespace luci::inkling2
