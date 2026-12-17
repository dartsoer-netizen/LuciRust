// SPDX-License-Identifier: Apache-2.0
//
// GraphDraft and GraphSession: the life of a one-shot ggml graph. A draft owns
// the metadata context and the graph being built in it; allocating the draft
// on a backend turns it into a session that can compute the graph. Both release
// everything in their destructors, through GraphArena.

#pragma once

#include "common/graph/graph_arena.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <memory>

namespace luce::common {

// Size of a draft's context: room for max_nodes tensors, a graph of max_nodes
// nodes without gradients, and extra_bytes more.
struct GraphBudget {
    size_t max_nodes;
    size_t extra_bytes;
};

// A graph being built: the context and the graph, before allocation.
//
// Lifetime rule: destroy it before its retire backend.
class GraphDraft {
    // Passkey: only create() reaches the public constructor.
    struct Key {
        explicit Key() = default;
    };

public:
    // Creates a context of the budget's size and a graph of max_nodes nodes in
    // it. Returns nullptr if retire_backend is null (captures keyed by the
    // context could then never be retired) or the context cannot be created.
    // retire_backend is borrowed: captures are retired on it when the draft,
    // or the session made from it, is destroyed.
    static std::unique_ptr<GraphDraft> create(ggml_backend_t retire_backend, const GraphBudget & budget);

    GraphDraft(Key, std::unique_ptr<GraphArena> arena, ggml_cgraph * gf);

    // Borrowed ggml handles: they live until the draft, or the session made
    // from it, is destroyed.
    ggml_context * ctx() const { return arena_->ctx(); }
    ggml_cgraph *  gf() const { return gf_; }

private:
    friend class GraphSession;

    std::unique_ptr<GraphArena> arena_;
    ggml_cgraph *               gf_; // borrowed: lives in arena_'s context
};

// A built graph allocated on a backend, ready to compute. It owns the draft and
// the allocator; destruction releases, in this order, the allocator, the
// captures keyed in the context, then the context (GraphArena's order).
//
// Lifetime rule: the backend is borrowed and must outlive the session.
class GraphSession {
    struct Key {
        explicit Key() = default;
    };

public:
    // Allocates the draft's graph with a new allocator on backend's default
    // buffer type. Returns nullptr if the allocator cannot be created or the
    // allocation fails; the draft is then destroyed.
    static std::unique_ptr<GraphSession> allocate(std::unique_ptr<GraphDraft> draft, ggml_backend_t backend);

    GraphSession(Key, std::unique_ptr<GraphDraft> draft, ggml_backend_t backend);

    // Runs the graph on the backend.
    ggml_status compute() const;

    // Borrowed ggml handles: they live until the session is destroyed.
    ggml_context * ctx() const { return draft_->ctx(); }
    ggml_cgraph *  gf() const { return draft_->gf(); }

private:
    std::unique_ptr<GraphDraft> draft_;
    ggml_backend_t              backend_; // borrowed: the caller keeps it alive
};

} // namespace luce::common
