#pragma once

#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/context.h>
#include <luci/graph/state_tensor.h>
#include <luci/graph/writable_tensor.h>

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace luci {

// The writable counterpart of TensorSet: states in one buffer on a device. It
// owns the memory, so it must outlive every Graph and CompiledGraph that uses
// one of them, and those must be computed by the Backend that made it.
class StateSet {
public:
    // `tensors` are tensors of `context` with their memory in `memory`.
    StateSet(ggml::Context context, ggml::Buffer memory, std::vector<StateTensor> tensors)
        : context_(std::move(context)), memory_(std::move(memory)), tensors_(std::move(tensors)) {}

    std::span<const StateTensor> tensors() const { return tensors_; }
    // Sets the values of tensors()[index] to zero.
    void zero(std::size_t index) { tensors_.at(index).in(context_).zero(memory_); }
    // Bytes of device memory.
    std::size_t memory() const { return memory_.size(); }

private:
    ggml::Context context_;
    ggml::Buffer memory_;
    std::vector<StateTensor> tensors_;  // borrow context_
};

}  // namespace luci
