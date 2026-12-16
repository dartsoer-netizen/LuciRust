// SPDX-License-Identifier: Apache-2.0
//
// Inkling2GraphArena on the CPU backend: what it owns after each call, and
// that reset() and re-init release it. Run under AddressSanitizer to also
// check that nothing leaks or is freed twice.

#include "inkling2/inkling2_graph_arena.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>

using luce::common::Inkling2GraphArena;

namespace {

int g_failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

ggml_init_params graph_params() {
    return { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
}

// Builds a = b + c in the arena's context; returns the graph.
ggml_cgraph * build_add(ggml_context * c) {
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 64);
    ggml_tensor * b = ggml_new_tensor_1d(c, GGML_TYPE_F32, 64);
    ggml_build_forward_expand(gf, ggml_add(c, a, b));
    return gf;
}

void empty_arena(ggml_backend_t) {
    Inkling2GraphArena arena;
    check(!arena.ctx() && !arena.alloc() && !arena.sched(), "a new arena holds nothing");
    arena.reset();
    check(!arena.ctx(), "reset on an empty arena keeps it empty");
}

void alloc_then_reset(ggml_backend_t be) {
    Inkling2GraphArena arena;
    ggml_context * c = arena.init(be, graph_params());
    check(c && arena.ctx() == c, "init returns and keeps the context");
    ggml_cgraph * gf = build_add(c);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(arena.adopt_alloc(ga) == ga && arena.alloc() == ga, "adopt_alloc keeps the allocator");
    check(ggml_gallocr_alloc_graph(ga, gf), "the adopted allocator allocates the graph");
    arena.reset();
    check(!arena.ctx() && !arena.alloc() && !arena.sched(), "reset releases everything");
    arena.reset();
    check(!arena.ctx(), "a second reset is a no-op");
}

void reinit_releases_previous(ggml_backend_t be) {
    Inkling2GraphArena arena;
    ggml_context * first = arena.init(be, graph_params());
    arena.adopt_alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)));
    ggml_context * second = arena.init(be, graph_params());
    check(first && second && arena.ctx() == second, "init replaces the context");
    check(!arena.alloc(), "init releases the previous allocator");
}

void sched_then_reset(ggml_backend_t be) {
    Inkling2GraphArena arena;
    ggml_context * c = arena.init(be, graph_params());
    ggml_cgraph * gf = build_add(c);
    ggml_backend_t backends[1] = { be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);
    check(arena.adopt_sched(sched, /*second_backend=*/nullptr) == sched && arena.sched() == sched,
          "adopt_sched keeps the scheduler");
    check(ggml_backend_sched_alloc_graph(sched, gf), "the adopted scheduler allocates the graph");
    arena.reset();
    check(!arena.sched() && !arena.ctx(), "reset releases the scheduler and the context");
}

void destructor_releases(ggml_backend_t be) {
    Inkling2GraphArena arena;
    arena.init(be, graph_params());
    arena.adopt_alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)));
    // Left filled: the destructor releases it (AddressSanitizer reports a leak otherwise).
}

} // namespace

int main() {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    if (!backend) {
        std::fprintf(stderr, "FAIL: no CPU backend\n");
        return 1;
    }
    empty_arena(backend.get());
    alloc_then_reset(backend.get());
    reinit_releases_previous(backend.get());
    sched_then_reset(backend.get());
    destructor_releases(backend.get());
    if (g_failures) return 1;
    std::printf("inkling2 graph arena: all checks passed\n");
    return 0;
}
