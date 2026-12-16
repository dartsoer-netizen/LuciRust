// SPDX-License-Identifier: Apache-2.0
//
// GraphArena on the CPU backend: what it owns after each call, and that
// std::optional<GraphArena> rebuilds and frees it. Run under AddressSanitizer
// to also check that nothing leaks or is freed twice.

#include "common/graph/graph_arena.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <optional>
#include <type_traits>

using luce::common::GraphArena;

static_assert(!std::is_default_constructible_v<GraphArena>, "an arena always has a context");
static_assert(!std::is_copy_constructible_v<GraphArena> && !std::is_copy_assignable_v<GraphArena>,
              "an arena is not copyable");
static_assert(!std::is_move_constructible_v<GraphArena> && !std::is_move_assignable_v<GraphArena>,
              "an arena is not movable");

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

// Builds a + b in the context; returns the graph.
ggml_cgraph * build_add(ggml_context * c) {
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 64);
    ggml_tensor * b = ggml_new_tensor_1d(c, GGML_TYPE_F32, 64);
    ggml_build_forward_expand(gf, ggml_add(c, a, b));
    return gf;
}

ggml_gallocr_t new_alloc(ggml_backend_t be) {
    return ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
}

void constructed_arena(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    check(arena.ctx() != nullptr, "the constructor creates the context");
    check(!arena.alloc() && !arena.sched(), "a new arena has no allocator or scheduler");
}

void no_retire_backend(ggml_backend_t) {
    GraphArena arena(nullptr, graph_params());
    check(arena.ctx() != nullptr, "an arena without a retire backend still has a context");
}

void adopt_alloc(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    ggml_cgraph * gf = build_add(arena.ctx());
    ggml_gallocr_t ga = new_alloc(be);
    check(arena.adopt_alloc(ga) == ga && arena.alloc() == ga, "adopt_alloc keeps the allocator");
    check(ggml_gallocr_alloc_graph(ga, gf), "the adopted allocator allocates the graph");
}

void adopt_alloc_replaces(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    arena.adopt_alloc(new_alloc(be));
    ggml_gallocr_t second = new_alloc(be);
    check(arena.adopt_alloc(second) == second && arena.alloc() == second,
          "a second adopt_alloc releases the first allocator and keeps the new one");
}

void adopt_sched(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    ggml_cgraph * gf = build_add(arena.ctx());
    ggml_backend_t backends[1] = { be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);
    check(arena.adopt_sched(sched, /*second_backend=*/be) == sched && arena.sched() == sched,
          "adopt_sched keeps the scheduler");
    check(ggml_backend_sched_alloc_graph(sched, gf), "the adopted scheduler allocates the graph");
}

void adopt_null(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    check(arena.adopt_alloc(nullptr) == nullptr && !arena.alloc(), "adopting a null allocator holds none");
    check(arena.adopt_sched(nullptr, be) == nullptr && !arena.sched(), "adopting a null scheduler holds none");
}

void optional_holder(ggml_backend_t be) {
    std::optional<GraphArena> slot;
    check(!slot, "an empty slot holds no arena");
    ggml_context * first = slot.emplace(be, graph_params()).ctx();
    slot->adopt_alloc(new_alloc(be));
    check(slot && first, "emplace builds an arena");
    ggml_context * second = slot.emplace(be, graph_params()).ctx();
    check(second && slot->ctx() == second, "a second emplace replaces the arena");
    check(!slot->alloc(), "the replaced arena's allocator is gone");
    slot.reset();
    check(!slot, "reset frees the arena");
    slot.reset();
    check(!slot, "a second reset is a no-op");
}

void destructor_releases(ggml_backend_t be) {
    GraphArena arena(be, graph_params());
    ggml_cgraph * gf = build_add(arena.ctx());
    ggml_gallocr_t ga = arena.adopt_alloc(new_alloc(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "the graph is allocated before the arena goes");
    // Left filled: the destructor releases it (AddressSanitizer reports a leak otherwise).
}

} // namespace

int main() {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    if (!backend) {
        std::fprintf(stderr, "FAIL: no CPU backend\n");
        return 1;
    }
    constructed_arena(backend.get());
    no_retire_backend(backend.get());
    adopt_alloc(backend.get());
    adopt_alloc_replaces(backend.get());
    adopt_sched(backend.get());
    adopt_null(backend.get());
    optional_holder(backend.get());
    destructor_releases(backend.get());
    if (g_failures) return 1;
    std::printf("graph arena: all checks passed\n");
    return 0;
}
