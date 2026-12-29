#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/graph_cache.h>
#include <luci/inkling2/kv_storage.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace luci::inkling2 {

// All device memory that changes and the compiled graphs. It lives as long as
// the loaded model.
class Workspace {
public:
    explicit Workspace(KvStorage kv) : kv_(std::move(kv)) {}
    Workspace(const Workspace &) = delete;
    Workspace & operator=(const Workspace &) = delete;
    Workspace(Workspace &&) = default;
    ~Workspace() = default;
    // Assigning would destroy the KV storage before the graphs that use it.
    Workspace & operator=(Workspace &&) = delete;

    const KvStorage & kv() const { return kv_; }
    // The graph of `key`, see GraphCache. `build` gets the KV storage.
    template <std::invocable<const KvStorage &> Build>
    Result<StepGraph &> graph(const TargetKey & key, Build build) {
        return graphs_.find_or_build(key, [&] { return build(std::as_const(kv_)); });
    }
    std::size_t graph_builds() const { return graphs_.builds(); }
    // For a new conversation. It allocates nothing and keeps the graphs.
    void reset() {
        kv_.reset();
        ++conversation_;
    }
    // The number of the current conversation: it changes with every reset().
    std::uint64_t conversation() const { return conversation_; }

private:
    KvStorage kv_;
    GraphCache graphs_;  // destroyed before kv_, whose tensors its graphs use
    std::uint64_t conversation_ = 0;
};

}  // namespace luci::inkling2
