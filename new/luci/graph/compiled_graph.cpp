#include <luci/graph/compiled_graph.h>

#include <ggml.h>

#include <string>

namespace luci {

bool Feed::fits(const Graph & graph) const {
    // Every element type has four bytes.
    return graph.takes(input_) && input_.holds(type_) &&
           static_cast<std::size_t>(input_.shape().elements()) * 4 == bytes_.size();
}

bool CompiledGraph::accepts(std::span<const Feed> feeds, const Tensor & result) {
    if (!graph_.computes(result) || !result.holds(ElementType::f32)) {
        error_ = Error("the result is not an f32 node of the graph");
        return false;
    }
    for (const Feed & feed : feeds) {
        if (!feed.fits(graph_)) {
            error_ = Error("a feed is not for an input of this graph, or has the wrong type "
                           "or number of values");
            return false;
        }
    }
    if (feeds.size() != graph_.inputs() || !graph_.fed_by(feeds)) {
        error_ = Error("every input needs exactly one feed");
        return false;
    }
    return true;
}

std::optional<std::vector<float>> CompiledGraph::compute(std::span<const Feed> feeds,
                                                         const Tensor & result) {
    if (!accepts(feeds, result)) {
        return std::nullopt;
    }
    for (const Feed & feed : feeds) {
        feed.upload();
    }
    const auto status = static_cast<ggml_status>(graph_.run(backend_));
    if (status != GGML_STATUS_SUCCESS) {
        error_ = Error(std::string("compute failed: ") + ggml_status_to_string(status));
        return std::nullopt;
    }
    return result.download();
}

}  // namespace luci
