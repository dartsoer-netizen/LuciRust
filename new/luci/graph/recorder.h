#pragma once

#include <luci/graph/tensor.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace luci {

class Graph;

// What a Recorder wrote for one graph.
class Recording {
public:
    Recording(std::string graph, std::string uploads)
        : graph_(std::move(graph)), uploads_(std::move(uploads)) {}

    // The "graph <i> ..." line and one line for each leaf and node.
    const std::string & graph() const { return graph_; }
    // The "uploads <n> graph <i>" block of the writes noted before the graph.
    // Empty without writes.
    const std::string & uploads() const { return uploads_; }

private:
    std::string graph_;
    std::string uploads_;
};

// Writes graphs as text, in the format of the fixtures in new/tests/. It
// computes nothing and reads no element data.
// Graphs and uploads are numbered
// in call order.
class Recorder {
public:
    Recorder() = default;
    // Continues a scenario after `graphs` graphs and `uploads` uploads.
    Recorder(int graphs, int uploads) : graphs_(graphs), uploads_(uploads) {}

    // Notes that `bytes` are written into `tensor` at `offset` bytes. They are
    // hashed now. Call it for every write, in the order of the writes. The
    // tensor's name is the one it has now.
    void upload(const Tensor & tensor, std::size_t offset, std::span<const std::byte> bytes);
    // `graph` as the next graph, with the uploads noted since the last one.
    Recording record(const Graph & graph);
    // What the latest record() returned. None before the first one.
    std::optional<Recording> last() const { return last_; }

private:
    // One noted write.
    class Write {
    public:
        Write(const Tensor & tensor, std::size_t offset, std::span<const std::byte> bytes);
        std::uintptr_t tensor() const { return tensor_; }
        const std::string & name() const { return name_; }
        // `reference` is the tensor's place in the graph, or "-".
        std::string line(int number, const std::string & reference) const;

    private:
        static std::uint64_t hash(std::span<const std::byte> bytes);

        std::uintptr_t tensor_;  // Tensor::identity, only compared
        std::string name_;
        std::size_t offset_;
        std::size_t size_;
        std::uint64_t hash_;
    };

    std::vector<Write> pending_;
    std::optional<Recording> last_;
    int graphs_ = 0;
    int uploads_ = 0;
};

}  // namespace luci
