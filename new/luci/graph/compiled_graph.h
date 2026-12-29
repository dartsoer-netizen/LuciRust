#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/error.h>
#include <luci/graph/ggml/allocator.h>
#include <luci/graph/ggml/device.h>
#include <luci/graph/graph.h>
#include <luci/graph/recorder.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace luci {

// The values of one input for one run. The caller owns them and keeps them
// until that run has returned.
class Feed {
public:
    Feed(const Tensor & input, std::span<const float> values)
        : input_(input), bytes_(std::as_bytes(values)), type_(ElementType::f32) {}
    Feed(const Tensor & input, std::span<const std::int32_t> values)
        : input_(input), bytes_(std::as_bytes(values)), type_(ElementType::i32) {}

    const Tensor & input() const { return input_; }
    std::span<const std::byte> bytes() const { return bytes_; }
    ElementType type() const { return type_; }

private:
    Tensor input_;
    std::span<const std::byte> bytes_;  // borrowed from the caller
    ElementType type_;
};

// The values of one result, f32 or i32 as the tensor is.
using Values = std::variant<std::vector<float>, std::vector<std::int32_t>>;

// A graph with its memory on one device, ready to be computed any number of
// times: the addresses stay and a run allocates no device memory. Made by
// Backend::compile. It borrows that Backend, which must outlive it, and the
// PersistentTensors the graph uses.
class CompiledGraph {
public:
    CompiledGraph(Graph graph, ggml::Allocator memory, const ggml::Device & device)
        : graph_(std::move(graph)), memory_(std::move(memory)), device_(device) {}

    // Computes the graph and returns the values of `results`, in their order.
    // Each must be declared by Graph::result, hold f32 or i32 and be contiguous.
    // Every input needs exactly one feed, each time.
    std::optional<std::vector<Values>> compute(std::span<const Feed> feeds,
                                               std::span<const Tensor> results);
    // The same, and writes to `recorder` the uploads as they are made and the
    // graph that runs.
    std::optional<std::vector<Values>> compute(std::span<const Feed> feeds,
                                               std::span<const Tensor> results,
                                               Recorder & recorder);
    // Bytes of the memory of the graph, without the persistent tensors.
    std::size_t memory() const { return memory_.size(); }
    const Error & error() const { return error_; }

private:
    bool accepts(std::span<const Feed> feeds, std::span<const Tensor> results);
    bool accepts_feeds(std::span<const Feed> feeds);
    std::optional<std::vector<Values>> run(std::span<const Tensor> results);

    Graph graph_;
    ggml::Allocator memory_;
    const ggml::Device & device_;  // borrowed from the Backend
    Error error_;
};

}  // namespace luci
