#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/target_graph.h>
#include <luci/inkling2/top_candidates_graph.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/workspace.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <utility>

namespace luci::inkling2 {

// The top object of a loaded model. It owns the device, the model and the
// workspace and destroys them in the opposite order.
class Engine {
public:
    // Loads the file onto the device of `backend`, then sizes the KV storage by
    // the memory that is left.
    static Result<Engine> load(Backend backend, const std::filesystem::path & path,
                               const CacheSettings & settings);

    Engine(Backend backend, Inkling2Model model, Workspace workspace)
        : backend_(std::move(backend)),
          model_(std::move(model)),
          workspace_(std::move(workspace)) {}
    Engine(Engine &&) = default;
    // Assigning would destroy the device first.
    Engine & operator=(Engine &&) = delete;

    const Inkling2Model & model() const { return model_; }
    const KvStorage & kv() const { return workspace_.kv(); }
    // The graph of `key`, see GraphCache. `build` compiles it on the Backend
    // over the KV storage.
    template <std::invocable<Backend &, const KvStorage &> Build>
    Result<std::reference_wrapper<StepGraph>> graph(const TargetKey & key, Build build) {
        return workspace_.graph(key, [&](const KvStorage & kv) { return build(backend_, kv); });
    }
    // The graph of a step of the target model, see TargetGraph.
    Result<std::reference_wrapper<StepGraph>> target_graph(const TargetKey & key) {
        return graph(key, [&](Backend & backend, const KvStorage & kv) {
            return TargetGraph(model_, kv, key).build(backend);
        });
    }
    // The candidates graph of `step`, see TopCandidatesGraph. It is not kept:
    // the caller owns it, and `step` and this Engine must outlive it.
    Result<StepGraph> top_candidates_graph(const StepGraph & step, float temperature) {
        return TopCandidatesGraph(step, temperature).build(backend_);
    }
    std::size_t graph_builds() const { return workspace_.graph_builds(); }
    // For a new conversation. It allocates nothing.
    void reset() { workspace_.reset(); }

private:
    Backend backend_;
    Inkling2Model model_;
    Workspace workspace_;
};

}  // namespace luci::inkling2
