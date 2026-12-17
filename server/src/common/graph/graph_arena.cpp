// SPDX-License-Identifier: Apache-2.0

#include "graph_arena.h"

#include "common/step_graph.h"

namespace luce::common {

GraphArena::GraphArena(ggml_backend_t retire_backend, const ggml_init_params & params)
    : retire_backend_(retire_backend), ctx_(ggml_init(params)) {}

GraphArena::~GraphArena() {
    sched_.reset();
    alloc_.reset();
    retire_cuda_graph_arena(retire_backend_, ctx_.get(), nullptr, 0);
    if (second_backend_ && second_backend_ != retire_backend_) {
        retire_cuda_graph_arena(second_backend_, ctx_.get(), nullptr, 0);
    }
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
