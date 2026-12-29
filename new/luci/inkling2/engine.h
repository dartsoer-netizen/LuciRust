#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/loaded_model.h>
#include <luci/inkling2/top_candidates_graph.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <type_traits>
#include <utility>

namespace luci::inkling2 {

// The top object of a loaded model. It owns the device and the LoadedModel and
// destroys them in the opposite order.
class Engine {
public:
    // Loads the LoadedModel onto the device of `backend`,
    // see LoadedModel::load.
    static Result<Engine> load(Backend backend, const std::filesystem::path & path,
                               const CacheSettings & settings);

    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;
    Engine(Engine &&) = default;
    ~Engine() = default;
    // Assigning would destroy the device first.
    Engine & operator=(Engine &&) = delete;

    const Inkling2Model & model() const { return loaded_.model(); }
    const KvStorage & kv() const { return loaded_.kv(); }
    // See LoadedModel::chunk.
    std::int64_t chunk() const { return loaded_.chunk(); }
    // See LoadedModel::with_graph.
    template <std::invocable<Backend &, const KvStorage &> Build,
              std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_graph(const TargetKey & key, Build build,
                                                       Work work) {
        return loaded_.with_graph(backend_, key, std::move(build), std::move(work));
    }
    // See LoadedModel::with_target_graph.
    template <std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_target_graph(const TargetKey & key, Work work) {
        return loaded_.with_target_graph(backend_, key, std::move(work));
    }
    // Calls `work` with the candidates graph of `step`, see TopCandidatesGraph,
    // and returns what `work` returns, or why the graph was not built. The graph
    // is not kept: it is freed when `work` returns.
    template <std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_top_candidates_graph(const StepGraph & step,
                                                                     float temperature,
                                                                     Work work) {
        Result<StepGraph> built = TopCandidatesGraph(step, temperature).build(backend_);
        if (!built) {
            return built.error();
        }
        return work(*built);
    }
    std::size_t graph_builds() const { return loaded_.graph_builds(); }
    // See LoadedModel::reset.
    void reset() { loaded_.reset(); }
    // See Workspace::conversation.
    std::uint64_t conversation() const { return loaded_.conversation(); }

private:
    Engine(Backend backend, LoadedModel loaded)
        : backend_(std::move(backend)), loaded_(std::move(loaded)) {}

    Backend backend_;
    LoadedModel loaded_;  // destroyed before backend_, on whose device it is
};

}  // namespace luci::inkling2
