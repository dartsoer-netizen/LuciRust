#pragma once

#include <luci/graph/error.h>
#include <luci/graph/graph.h>
#include <luci/graph/handles.h>
#include <luci/graph/tensor.h>

#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace luci {

// The values of one input. The caller owns them and keeps them until the graph
// has been computed.
class Feed {
public:
    Feed(const Tensor & input, std::span<const float> values) : input_(input), values_(values) {}

private:
    bool fits(const Graph & graph) const;
    void upload() const { input_.upload(values_); }

    Tensor input_;
    std::span<const float> values_;  // borrowed from the caller

    friend class Backend;
};

// A device that computes graphs. Made by Devices.
class Backend {
public:
    // Computes `graph` once and returns the values of `result`, which must be
    // one of its nodes. Every input needs a feed. The graph is used up, and its
    // tensors must not be used afterwards.
    std::optional<std::vector<float>> compute(Graph graph, std::span<const Feed> feeds,
                                              const Tensor & result);
    const Error & error() const { return error_; }

private:
    explicit Backend(BackendHandle handle) : handle_(std::move(handle)) {}

    bool accepts(const Graph & graph, std::span<const Feed> feeds, const Tensor & result);

    BackendHandle handle_;
    Error error_;

    friend class Devices;
};

// Opens backends.
class Devices {
public:
    std::optional<Backend> cpu();
    const Error & error() const { return error_; }

private:
    Error error_;
};

}  // namespace luci
