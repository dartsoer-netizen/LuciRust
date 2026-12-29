#pragma once

#include <luci/graph/error.h>

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace luci::fixtures {

// One recorded scenario: its graphs and its uploads, compared graph by graph.
// A comparison takes what a Recorder wrote for that graph and is exact.
class Scenario {
public:
    // `name` is for messages. `graphs` and `uploads` are the texts of the two
    // fixture files.
    Scenario(std::string name, std::string graphs, std::string uploads)
        : name_(std::move(name)), graphs_(std::move(graphs)), uploads_(std::move(uploads)) {}

    // The recorded text of graph `index`; empty if there is none.
    std::string graph(int index) const;
    // The recorded uploads block before graph `index`; empty if there is none.
    std::string uploads(int index) const;

    bool matches_graph(int index, std::string_view actual);
    bool matches_uploads(int index, std::string_view actual);
    // The scenario, the graph, the first differing line and both versions.
    const Error & error() const { return error_; }

private:
    bool matches(const std::string & what, std::string_view expected, std::string_view actual);

    std::string name_;
    std::string graphs_;
    std::string uploads_;
    Error error_;
};

// Reads scenarios from a directory of fixtures.
class Fixtures {
public:
    explicit Fixtures(std::filesystem::path directory) : directory_(std::move(directory)) {}

    // `name` is a path without extension, such as "fused/decode_t1".
    std::optional<Scenario> scenario(const std::string & name);
    const Error & error() const { return error_; }

private:
    std::optional<std::string> read(const std::string & file);

    std::filesystem::path directory_;
    Error error_;
};

}  // namespace luci::fixtures
