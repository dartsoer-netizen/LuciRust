#pragma once

#include <luci/graph/ggml/buffer.h>
#include <luci/graph/ggml/context.h>
#include <luci/graph/stored_tensor.h>

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace luci {

// Tensors in one buffer on a device. It owns the memory, so it must outlive
// every Graph and CompiledGraph that uses one of them, and those must be
// computed by the Backend that made it.
class TensorSet {
public:
    // `tensors` are tensors of `context` with their memory in `memory`.
    TensorSet(ggml::Context context, ggml::Buffer memory, std::vector<StoredTensor> tensors)
        : context_(std::move(context)), memory_(std::move(memory)), tensors_(std::move(tensors)) {}

    std::span<const StoredTensor> tensors() const { return tensors_; }
    std::optional<StoredTensor> find(std::string_view name) const;
    // Bytes of device memory.
    // Sets the values of tensors()[index] to zero.
    void zero(std::size_t index) { tensors_.at(index).in(context_).zero(memory_); }
    std::size_t memory() const { return memory_.size(); }

private:
    ggml::Context context_;
    ggml::Buffer memory_;
    std::vector<StoredTensor> tensors_;  // borrow context_
};

}  // namespace luci
