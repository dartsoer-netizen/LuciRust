// SPDX-License-Identifier: Apache-2.0
//
// Inkling2GraphArena: owns the metadata context, allocator and optional
// scheduler of one cached Inkling2 graph.

#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

namespace luce::common {

// reset() and the destructor release, in this order: the scheduler, the
// allocator, the CUDA/HIP graph captures keyed in the context (on the backend
// given to init(), and on the scheduler's second GPU), then the context.
// The cache resets every arena before its backends are freed; the destructor
// only covers arenas that are already empty or never had a context.
class Inkling2GraphArena {
public:
    Inkling2GraphArena() = default;
    ~Inkling2GraphArena() { reset(); }

    Inkling2GraphArena(const Inkling2GraphArena &) = delete;
    Inkling2GraphArena & operator=(const Inkling2GraphArena &) = delete;
    Inkling2GraphArena(Inkling2GraphArena &&) = delete;
    Inkling2GraphArena & operator=(Inkling2GraphArena &&) = delete;

    // Releases what the arena holds, then creates the context. retire_backend
    // is where captures are retired on reset; nullptr retires none.
    ggml_context * init(ggml_backend_t retire_backend, const ggml_init_params & params);

    // Takes ownership; returns the argument.
    ggml_gallocr_t adopt_alloc(ggml_gallocr_t alloc);
    // Takes ownership; captures are also retired on second_backend when it is
    // set and differs from the init() backend. Returns the argument.
    ggml_backend_sched_t adopt_sched(ggml_backend_sched_t sched, ggml_backend_t second_backend);

    void reset();

    ggml_context *       ctx()   const { return ctx_.get(); }
    ggml_gallocr_t       alloc() const { return alloc_.get(); }
    ggml_backend_sched_t sched() const { return sched_.get(); }

private:
    ggml_backend_t         retire_backend_ = nullptr;
    ggml_backend_t         second_backend_ = nullptr;
    ggml_context_ptr       ctx_;
    ggml_gallocr_ptr       alloc_;
    ggml_backend_sched_ptr sched_;
};

} // namespace luce::common
