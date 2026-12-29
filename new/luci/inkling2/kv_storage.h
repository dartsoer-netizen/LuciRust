#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_set.h>
#include <luci/graph/tensor_spec.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/cache_size.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/linear_state.h>
#include <luci/inkling2/loop_schedule.h>

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// The KV and convolution states of a plain sequence, one per visit of the
// schedule, all in one buffer that is allocated once.
class KvStorage {
public:
    // Its graphs must be computed by `backend`, which must outlive it.
    static Result<KvStorage> allocate(Backend & backend, const Config & config,
                                      const LoopSchedule & schedule,
                                      const CacheSettings & settings, std::size_t free_memory);

    KvStorage(const CacheSize & size, TensorSet memory)
        : size_(size), memory_(std::move(memory)) {}

    const CacheSize & size() const { return size_; }
    std::size_t states() const { return memory_.tensors().size() / LinearState::tensors; }
    // The view of state `index`, see Visit::state.
    LinearState state(std::size_t index) const {
        return LinearState(memory_.tensors()
                               .subspan(index * LinearState::tensors)
                               .first<LinearState::tensors>());
    }
    std::span<const StoredTensor> tensors() const { return memory_.tensors(); }
    std::size_t memory() const { return memory_.memory(); }
    // Makes it ready for a new conversation: zeroes the conv states. K, V and
    // the rings are only read behind the position, so they stay.
    void reset();

private:
    static std::vector<TensorSpec> specs(const Config & config, const LoopSchedule & schedule,
                                         const CacheSize & size);
    static void add_state(std::vector<TensorSpec> & specs, const Config & config,
                          const CacheSize & size, std::size_t layer, std::size_t state);

    CacheSize size_;
    TensorSet memory_;
};

}  // namespace luci::inkling2
