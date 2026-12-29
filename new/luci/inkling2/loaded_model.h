#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/model.h>
#include <luci/inkling2/target_graph.h>
#include <luci/inkling2/workspace.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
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
    // The graph of `key`, see GraphCache. `build` compiles it on `backend` over
    // the KV storage.
    template <std::invocable<Backend &, const KvStorage &> Build>
    Result<StepGraph &> graph(Backend & backend, const TargetKey & key,
                                                    Build build) {
        return workspace_.graph(key, [&](const KvStorage & kv) { return build(backend, kv); });
    }
    // The graph of a step of the target model, see TargetGraph.
    Result<StepGraph &> target_graph(Backend & backend,
                                                           const TargetKey & key) {
        return graph(backend, key, [&](Backend & on, const KvStorage & kv) {
            return TargetGraph(model_, kv, key).build(on);
        });
    }
    // The same graph, built anew and not kept: the caller owns it, and this
    // and `backend` must outlive it.
    Result<StepGraph> owned_target_graph(Backend & backend, const TargetKey & key) const {
        return TargetGraph(model_, workspace_.kv(), key).build(backend);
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
