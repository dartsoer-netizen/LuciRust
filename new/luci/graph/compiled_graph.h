#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/ggml/allocator.h>
#include <luci/graph/ggml/device.h>
#include <luci/graph/graph.h>
#include <luci/graph/recorder.h>
#include <luci/graph/result.h>
#include <luci/graph/tensor.h>

#include <cstddef>
#include <cstdint>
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

// A run that was recorded.
class RecordedRun {
public:
    RecordedRun(std::vector<Values> values, Recording recording)
        : values_(std::move(values)), recording_(std::move(recording)) {}

    const std::vector<Values> & values() const { return values_; }
    const Recording & recording() const { return recording_; }

private:
    std::vector<Values> values_;
    Recording recording_;
};

// Whether the device of a CompiledGraph has a kernel for each of its nodes.
enum class Computing { possible, refused };

// A graph with its memory on one device, ready to be computed any number of
// times: the addresses stay and a run allocates no device memory. Made by
// Backend::compile. It borrows that Backend, which must outlive it, and the
// PersistentTensors the graph uses.
class CompiledGraph {
public:
    CompiledGraph(Graph graph, ggml::Allocator memory, const ggml::Device & device)
        : graph_(std::move(graph)), memory_(std::move(memory)), device_(device),
          computing_(computing(graph_, device_)) {}

    // Computes the graph and returns the values of `results`, in their order.
    // An Error on the CPU for a graph made with KernelsOn::gpu_only.
    // Each must be declared by Graph::result, hold f32 or i32 and be contiguous.
    // Every input needs exactly one feed, each time.
    Result<std::vector<Values>> compute(std::span<const Feed> feeds,
                                        std::span<const Tensor> results);
    // The same, and writes to `recorder` the uploads as they are made and the
    // graph that runs.
    Result<RecordedRun> compute(std::span<const Feed> feeds, std::span<const Tensor> results,
                                Recorder & recorder);
    // Takes the feeds and writes to `recorder` what a run would, but computes
    // nothing: for graphs that the device of the Backend cannot compute.
    Result<Recording> record(std::span<const Feed> feeds, Recorder & recorder);
    // Bytes of the memory of the graph, without the persistent tensors.
    std::size_t memory() const { return memory_.size(); }

private:
    static Computing computing(const Graph & graph, const ggml::Device & device);
    Result<void> accepts(std::span<const Feed> feeds, std::span<const Tensor> results) const;
    Result<void> accepts_feeds(std::span<const Feed> feeds) const;
    Result<std::vector<Values>> run(std::span<const Tensor> results);
    static Result<Values> read_back(const Tensor & result);

    Graph graph_;
    ggml::Allocator memory_;
    const ggml::Device & device_;  // borrowed from the Backend
    const Computing computing_;
};

}  // namespace luci
