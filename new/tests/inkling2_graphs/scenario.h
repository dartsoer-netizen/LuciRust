#pragma once

#include <luci/graph/result.h>

#include <filesystem>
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

    // Reads the two files of `directory`. `name` is a path without extension,
    // such as "fused/decode_t1".
    static Result<Scenario> read(const std::filesystem::path & directory,
                                 const std::string & name);

    // The recorded text of graph `index`; empty if there is none.
    std::string graph(int index) const;
    // The recorded uploads block before graph `index`; empty if there is none.
    std::string uploads(int index) const;

    // A failure names the scenario, the graph, the first differing line and
    // both versions.
    Result<void> matches_graph(int index, std::string_view actual) const;
    Result<void> matches_uploads(int index, std::string_view actual) const;

private:
    static Result<std::string> contents(const std::filesystem::path & file);
    Result<void> matches(const std::string & what, std::string_view expected,
                         std::string_view actual) const;

    std::string name_;
    std::string graphs_;
    std::string uploads_;
};

}  // namespace luci::fixtures
