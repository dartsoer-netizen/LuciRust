// SPDX-License-Identifier: Apache-2.0
//
// GraphArena: owns the metadata context, allocator and optional scheduler of
// one cached ggml graph, and retires the CUDA/HIP graph captures keyed in the
// context when it is destroyed.

#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <functional>

namespace luce::common {

// The release steps of ~GraphArena, in the order they run.
enum class GraphArenaRelease { scheduler, allocator, captures, context };

// Test hook: when set, ~GraphArena calls it before each release step. An empty
// function removes it. Process-wide and unsynchronised: for tests only.
void set_graph_arena_release_hook(std::function<void(GraphArenaRelease)> hook);

// The constructor creates the context; the destructor releases, in this order:
// the scheduler, the allocator, the CUDA/HIP graph captures keyed in the
// context (on the retire backend, and on the scheduler's second backend when it
// differs), then the context. A holder rebuilds with
// std::optional<GraphArena>::emplace and frees with reset().
//
// Lifetime rule: the arena keeps raw backend handles, and its scheduler may use
// more backends. Destroy every arena before the backends it was given or its
// scheduler uses.
class GraphArena {
public:
    // Creates the context. retire_backend is where captures are retired;
    // nullptr retires none. ggml_init aborts rather than fail, so ctx() is
    // never null.
    GraphArena(ggml_backend_t retire_backend, const ggml_init_params & params);
    ~GraphArena();

    GraphArena(const GraphArena &) = delete;
    GraphArena & operator=(const GraphArena &) = delete;
    GraphArena(GraphArena &&) = delete;
    GraphArena & operator=(GraphArena &&) = delete;

    // Takes ownership of an allocator created for this context; returns the argument.
    ggml_gallocr_t adopt_alloc(ggml_gallocr_t alloc);
    // Takes ownership of a scheduler created for this context. Captures are
    // also retired on second_backend when it is set and differs from the
    // retire backend. Returns the argument.
    ggml_backend_sched_t adopt_sched(ggml_backend_sched_t sched, ggml_backend_t second_backend);

    ggml_context *       ctx()   const { return ctx_.get(); }
    ggml_gallocr_t       alloc() const { return alloc_.get(); }
    ggml_backend_sched_t sched() const { return sched_.get(); }

private:
    ggml_backend_t         retire_backend_;
    ggml_backend_t         second_backend_ = nullptr;
    ggml_context_ptr       ctx_;
    ggml_gallocr_ptr       alloc_;
    ggml_backend_sched_ptr sched_;
};

} // namespace luce::common
