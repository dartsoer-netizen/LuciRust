// SPDX-License-Identifier: Apache-2.0

#include "common/graph/graph_session.h"

#include "ggml-alloc.h"

#include <utility>

namespace luce::common {

std::unique_ptr<GraphDraft> GraphDraft::create(ggml_backend_t retire_backend, const GraphBudget & budget) {
    if (!retire_backend) return nullptr;
    ggml_init_params params{};
    params.mem_size   = budget.max_nodes * ggml_tensor_overhead() +
                        ggml_graph_overhead_custom(budget.max_nodes, false) + budget.extra_bytes;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    auto arena = std::make_unique<GraphArena>(retire_backend, params);
    if (!arena->ctx()) return nullptr;
    ggml_cgraph * gf = ggml_new_graph_custom(arena->ctx(), budget.max_nodes, false);
    return std::make_unique<GraphDraft>(Key{}, std::move(arena), gf);
}

GraphDraft::GraphDraft(Key, std::unique_ptr<GraphArena> arena, ggml_cgraph * gf)
    : arena_(std::move(arena)), gf_(gf) {}

std::unique_ptr<GraphSession> GraphSession::allocate(std::unique_ptr<GraphDraft> draft, ggml_backend_t backend) {
    if (!draft || !backend) return nullptr;
    ggml_gallocr_t ga =
        draft->arena_->adopt_alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ga || !ggml_gallocr_alloc_graph(ga, draft->gf())) return nullptr;
    return std::make_unique<GraphSession>(Key{}, std::move(draft), backend);
}

GraphSession::GraphSession(Key, std::unique_ptr<GraphDraft> draft, ggml_backend_t backend)
    : draft_(std::move(draft)), backend_(backend) {}

ggml_status GraphSession::compute() const {
    return ggml_backend_graph_compute(backend_, draft_->gf());
}

} // namespace luce::common
