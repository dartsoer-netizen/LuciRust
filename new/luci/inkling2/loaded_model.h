#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/capture_pause.h>
#include <luci/graph/result.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/target_graph.h>
#include <luci/inkling2/workspace.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <type_traits>
#include <utility>

namespace luci::inkling2 {

// The model with its Workspace, always complete. The Backend that loaded it
// computes its graphs and must outlive it.
class LoadedModel {
public:
    // Loads the file onto the device of `backend`, then sizes the KV storage by
    // the memory that is left.
    static Result<LoadedModel> load(Backend & backend, const std::filesystem::path & path,
                                    const CacheSettings & settings);

    LoadedModel(const LoadedModel &) = delete;
    LoadedModel & operator=(const LoadedModel &) = delete;
    LoadedModel(LoadedModel &&) = default;
    ~LoadedModel() = default;
    // Assigning would destroy the weights before the graphs that use them.
    LoadedModel & operator=(LoadedModel &&) = delete;

    const Inkling2Model & model() const { return model_; }
    const KvStorage & kv() const { return workspace_.kv(); }
    // The most tokens of one chunk: the configured max_chunk, and no more than
    // a step can take.
    std::int64_t chunk() const {
        const CacheSize & size = kv().size();
        return std::min(size.max_chunk(), TargetGraph::most_tokens(model_.config(), size));
    }
    // See GraphCache::with_graph. `build` compiles the graph on `backend` over
    // the KV storage.
    template <std::invocable<Backend &, const KvStorage &> Build,
              std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_graph(Backend & backend, const TargetKey & key,
                                                       Build build, Work work) {
        return workspace_.with_graph(
            key, [&](const KvStorage & kv) { return build(backend, kv); }, std::move(work));
    }
    // The same with the graph of a step of the target model, see TargetGraph.
    // The cache keeps the graphs of the sizes that repeat, one token and a full
    // chunk. Any other gets a graph for this call only, so that no length of a
    // prompt keeps device memory.
    template <std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_target_graph(Backend & backend,
                                                              const TargetKey & key, Work work) {
        const auto build = [&](Backend & on, const KvStorage & kv) {
            return TargetGraph(model_, kv, key).build(on);
        };
        const std::int64_t tokens = key.streams().tokens(0);
        if (tokens == 1 || tokens == chunk()) {
            return with_graph(backend, key, build, std::move(work));
        }
        Result<StepGraph> built = build(backend, workspace_.kv());
        if (!built) {
            return built.error();
        }
        const CapturePause pause;  // computed once, see CapturePause
        return work(*built);
    }
    std::size_t graph_builds() const { return workspace_.graph_builds(); }
    // For a new conversation. It allocates nothing.
    void reset() { workspace_.reset(); }
    // See Workspace::conversation.
    std::uint64_t conversation() const { return workspace_.conversation(); }

private:
    LoadedModel(Inkling2Model model, Workspace workspace)
        : model_(std::move(model)), workspace_(std::move(workspace)) {}

    Inkling2Model model_;
    Workspace workspace_;  // destroyed before model_, whose weights its graphs use
};

}  // namespace luci::inkling2
