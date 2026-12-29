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

// Weights in one buffer on a device: graphs only read them. It owns the memory, so it must outlive
// every Graph and CompiledGraph that uses one of them, and those must be
// computed by the Backend that made it.
class TensorSet {
public:
    // `tensors` are tensors of `context` with their memory in `memory`.
    TensorSet(ggml::Context context, ggml::Buffer memory, std::vector<StoredTensor> tensors)
        : context_(std::move(context)), memory_(std::move(memory)), tensors_(std::move(tensors)) {}

    std::span<const StoredTensor> tensors() const { return tensors_; }
    std::optional<StoredTensor> find(std::string_view name) const;
    // The tensor that the set was loaded with. Like at() of a container, a name
    // that it does not have is an error in our code: std::out_of_range.
    StoredTensor at(std::string_view name) const;
    // Bytes of device memory.
    std::size_t memory() const { return memory_.size(); }

private:
    ggml::Context context_;
    ggml::Buffer memory_;
    std::vector<StoredTensor> tensors_;  // borrow context_
};

}  // namespace luci
