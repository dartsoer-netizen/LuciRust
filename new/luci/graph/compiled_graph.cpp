#include <luci/graph/compiled_graph.h>

#include <algorithm>
#include <string>

namespace luci {

Result<void> CompiledGraph::accepts(std::span<const Feed> feeds,
                                    std::span<const Tensor> results) const {
    for (const Tensor & result : results) {
        if (!graph_.declares(result) || !result.contiguous() ||
            !(result.holds(ElementType::f32) || result.holds(ElementType::i32))) {
            return Error("a result is not declared, not contiguous, or neither f32 nor i32");
        }
    }
    return accepts_feeds(feeds);
}

Result<void> CompiledGraph::accepts_feeds(std::span<const Feed> feeds) const {
    for (const Feed & feed : feeds) {
        const Tensor & input = feed.input();
        if (!graph_.takes(input) || !input.holds(feed.type()) ||
            input.bytes() != feed.bytes().size()) {
            return Error("a feed is not for an input of this graph, or has the wrong type "
                         "or number of values");
        }
    }
    const bool distinct = std::ranges::all_of(feeds, [&](const Feed & feed) {
        return std::ranges::count_if(feeds, [&](const Feed & other) {
                   return other.input().same(feed.input());
               }) == 1;
    });
    if (feeds.size() != graph_.inputs() || !distinct) {
        return Error("every input needs exactly one feed");
    }
    return {};
}

Result<std::vector<Values>> CompiledGraph::compute(std::span<const Feed> feeds,
                                                   std::span<const Tensor> results) {
    if (const Result<void> accepted = accepts(feeds, results); !accepted) {
        return accepted.error();
    }
    for (const Feed & feed : feeds) {
        feed.input().write(memory_, feed.bytes());
    }
    return run(results);
}

Result<RecordedRun> CompiledGraph::compute(std::span<const Feed> feeds,
                                           std::span<const Tensor> results,
                                           Recorder & recorder) {
    if (const Result<void> accepted = accepts(feeds, results); !accepted) {
        return accepted.error();
    }
    Result<Recording> recording = record(feeds, recorder);
    if (!recording) {
        return recording.error();
    }
    Result<std::vector<Values>> values = run(results);
    if (!values) {
        return values.error();
    }
    return RecordedRun(std::move(*values), std::move(*recording));
}

Result<Recording> CompiledGraph::record(std::span<const Feed> feeds, Recorder & recorder) {
    if (const Result<void> accepted = accepts_feeds(feeds); !accepted) {
        return accepted.error();
    }
    for (const Feed & feed : feeds) {
        feed.input().write(memory_, feed.bytes());
        recorder.upload(feed.input(), 0, feed.bytes());
    }
    return recorder.record(graph_);
}

Result<std::vector<Values>> CompiledGraph::run(std::span<const Tensor> results) const {
    if (const Result<void> computed = graph_.run(device_); !computed) {
        return Error("compute failed: " + computed.error().message());
    }
    std::vector<Values> values;
    for (const Tensor & result : results) {
        if (result.holds(ElementType::i32)) {
            values.emplace_back(result.integers());
        } else {
            values.emplace_back(result.floats());
        }
    }
    return values;
}

}  // namespace luci
