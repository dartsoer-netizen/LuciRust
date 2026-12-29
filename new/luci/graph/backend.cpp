#include <luci/graph/backend.h>

#include <ggml-cpp.h>
#include <ggml-cpu.h>

#include <string>

namespace luci {

bool Feed::fits(const Graph & graph) const {
    return graph.made(input_) &&
           static_cast<std::size_t>(input_.shape().elements()) == values_.size();
}

bool Backend::accepts(const Graph & graph, std::span<const Feed> feeds, const Tensor & result) {
    if (!graph.computes(result)) {
        error_ = Error("the result is not a node of the graph");
        return false;
    }
    for (const Feed & feed : feeds) {
        if (!feed.fits(graph)) {
            error_ = Error("a feed is for another graph or has the wrong number of values");
            return false;
        }
    }
    return true;
}

std::optional<std::vector<float>> Backend::compute(Graph graph, std::span<const Feed> feeds,
                                                   const Tensor & result) {
    if (!accepts(graph, feeds, result)) {
        return std::nullopt;
    }
    const ggml_backend_buffer_ptr memory(graph.allocate(handle_.get()));
    if (!memory) {
        error_ = Error("cannot allocate the memory of the graph");
        return std::nullopt;
    }
    for (const Feed & feed : feeds) {
        feed.upload();
    }
    const auto status = static_cast<ggml_status>(graph.run(handle_.get()));
    if (status != GGML_STATUS_SUCCESS) {
        error_ = Error(std::string("compute failed: ") + ggml_status_to_string(status));
        return std::nullopt;
    }
    return result.download();
}

std::optional<Backend> Devices::cpu() {
    BackendHandle handle(ggml_backend_cpu_init());
    if (!handle) {
        error_ = Error("cannot open the CPU backend");
        return std::nullopt;
    }
    return Backend(std::move(handle));
}

}  // namespace luci
