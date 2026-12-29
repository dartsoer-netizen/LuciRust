#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/error.h>
#include <luci/graph/graph.h>
#include <luci/graph/handles.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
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

private:
    bool is_for(const Tensor & input) const { return input_.same(input); }
    bool fits(const Graph & graph) const;
    void upload() const { input_.upload(bytes_); }

    Tensor input_;
    std::span<const std::byte> bytes_;  // borrowed from the caller
    ElementType type_;

    friend class CompiledGraph;
    friend class Graph;
};

// A graph with its memory on one device, ready to be computed any number of
// times. Made by Backend::compile. It borrows that Backend, which must outlive
// it, and the PersistentTensors the graph uses.
class CompiledGraph {
public:
    // Computes the graph and returns the values of `result`, which must be one
    // of its nodes and hold f32. Every input needs exactly one feed, each time.
    std::optional<std::vector<float>> compute(std::span<const Feed> feeds, const Tensor & result);
    const Error & error() const { return error_; }

private:
    CompiledGraph(Graph graph, BufferHandle memory, ggml_backend * backend)
        : graph_(std::move(graph)), memory_(std::move(memory)), backend_(backend) {}

    bool accepts(std::span<const Feed> feeds, const Tensor & result);

    Graph graph_;
    BufferHandle memory_;
    ggml_backend * backend_;  // borrowed from the Backend
    Error error_;

    friend class Backend;
};

}  // namespace luci
