// SPDX-License-Identifier: Apache-2.0

#include "graph_arena.h"

#include "common/step_graph.h"

#include <utility>

namespace luce::common {

namespace {

std::function<void(GraphArenaRelease)> & release_hook() {
    static std::function<void(GraphArenaRelease)> hook;
    return hook;
}

void report_release(GraphArenaRelease step) {
    if (release_hook()) release_hook()(step);
}

} // namespace

void set_graph_arena_release_hook(std::function<void(GraphArenaRelease)> hook) {
    release_hook() = std::move(hook);
}

GraphArena::GraphArena(ggml_backend_t retire_backend, const ggml_init_params & params)
    : retire_backend_(retire_backend), ctx_(ggml_init(params)) {}

GraphArena::~GraphArena() {
    report_release(GraphArenaRelease::scheduler);
    sched_.reset();
    report_release(GraphArenaRelease::allocator);
    alloc_.reset();
    report_release(GraphArenaRelease::captures);
    retire_cuda_graph_arena(retire_backend_, ctx_.get(), nullptr, 0);
    if (second_backend_ && second_backend_ != retire_backend_) {
        retire_cuda_graph_arena(second_backend_, ctx_.get(), nullptr, 0);
    }
    report_release(GraphArenaRelease::context);
    ctx_.reset();
}

ggml_gallocr_t GraphArena::adopt_alloc(ggml_gallocr_t alloc) {
    alloc_.reset(alloc);
    return alloc;
}

ggml_backend_sched_t GraphArena::adopt_sched(ggml_backend_sched_t sched, ggml_backend_t second_backend) {
    sched_.reset(sched);
    second_backend_ = sched ? second_backend : nullptr;
    return sched;
}

} // namespace luce::common
