// SPDX-License-Identifier: Apache-2.0
//
// common/graph/graph_session.h on the CPU backend: a draft needs a retire
// backend, a session allocates and computes a small graph, a failed allocation
// destroys the draft, and destruction runs GraphArena's release order.

#include "CppUnitTestFramework.hpp"
#include "common/graph/graph_session.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <array>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

using namespace CppUnitTestFramework;
using luce::common::GraphArenaRelease;
using luce::common::GraphBudget;
using luce::common::GraphDraft;
using luce::common::GraphSession;

static_assert(!std::is_copy_constructible_v<GraphDraft> && !std::is_copy_constructible_v<GraphSession>,
              "drafts and sessions are owned through unique_ptr, never copied");

namespace {

struct GraphSessionFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

constexpr GraphBudget kSmall{ 16, 0 };

// Records ~GraphArena's release steps while it is alive.
class ReleaseLog {
public:
    ReleaseLog() {
        luce::common::set_graph_arena_release_hook([this](GraphArenaRelease s) { steps_.push_back(s); });
    }
    ~ReleaseLog() { luce::common::set_graph_arena_release_hook({}); }

    ReleaseLog(const ReleaseLog &) = delete;
    ReleaseLog & operator=(const ReleaseLog &) = delete;

    const std::vector<GraphArenaRelease> & steps() const { return steps_; }

private:
    std::vector<GraphArenaRelease> steps_;
};

const std::vector<GraphArenaRelease> kArenaOrder = {
    GraphArenaRelease::scheduler,
    GraphArenaRelease::allocator,
    GraphArenaRelease::captures,
    GraphArenaRelease::context,
};

// out = a + b in the draft's graph, with a and b marked as inputs.
struct AddGraph {
    ggml_tensor * a;   // borrowed: lives in the draft's context
    ggml_tensor * b;   // borrowed: lives in the draft's context
    ggml_tensor * out; // borrowed: lives in the draft's context
};

AddGraph build_add(const GraphDraft & draft, int64_t n) {
    ggml_context * c = draft.ctx();
    ggml_tensor *  a = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
    ggml_tensor *  b = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
    ggml_set_input(a);
    ggml_set_input(b);
    ggml_tensor * out = ggml_add(c, a, b);
    ggml_set_output(out);
    ggml_build_forward_expand(draft.gf(), out);
    return { a, b, out };
}

} // namespace

TEST_CASE(GraphSessionFixture, draft_without_retire_backend_is_refused) {
    CHECK_NULL(GraphDraft::create(nullptr, kSmall).get());
}

TEST_CASE(GraphSessionFixture, draft_has_context_and_graph_of_the_budget) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<GraphDraft> draft = GraphDraft::create(backend.get(), GraphBudget{ 64, 4096 });
    REQUIRE_NOT_NULL(draft.get());
    REQUIRE_NOT_NULL(draft->ctx());
    REQUIRE_NOT_NULL(draft->gf());
    CHECK_EQUAL(ggml_get_mem_size(draft->ctx()),
                64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false) + 4096);
    CHECK_EQUAL(ggml_graph_size(draft->gf()), 64);
}

TEST_CASE(GraphSessionFixture, allocate_and_compute_on_cpu) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<GraphDraft> draft = GraphDraft::create(backend.get(), kSmall);
    REQUIRE_NOT_NULL(draft.get());
    const AddGraph g = build_add(*draft, 4);
    std::unique_ptr<GraphSession> session = GraphSession::allocate(std::move(draft), backend.get());
    REQUIRE_NOT_NULL(session.get());
    CHECK_EQUAL(ggml_graph_n_nodes(session->gf()), 1);

    const std::array<float, 4> a = { 1, 2, 3, 4 };
    const std::array<float, 4> b = { 10, 20, 30, 40 };
    ggml_backend_tensor_set(g.a, a.data(), 0, sizeof(a));
    ggml_backend_tensor_set(g.b, b.data(), 0, sizeof(b));
    REQUIRE_EQUAL((int) session->compute(), (int) GGML_STATUS_SUCCESS);
    std::array<float, 4> out{};
    ggml_backend_tensor_get(g.out, out.data(), 0, sizeof(out));
    for (size_t i = 0; i < out.size(); ++i) CHECK_EQUAL(out[i], a[i] + b[i]);
}

// The failure is forced with 2^46-element F32 tensors (256 TiB each): the CPU
// buffer type's aligned malloc fails, so ggml_gallocr_alloc_graph returns false.
TEST_CASE(GraphSessionFixture, failed_allocation_destroys_the_draft) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<GraphDraft> draft = GraphDraft::create(backend.get(), kSmall);
    REQUIRE_NOT_NULL(draft.get());
    build_add(*draft, int64_t(1) << 46);
    ReleaseLog log;
    std::unique_ptr<GraphSession> session = GraphSession::allocate(std::move(draft), backend.get());
    CHECK_NULL(session.get());
    CHECK_NULL(draft.get());
    CHECK(log.steps() == kArenaOrder);
}

TEST_CASE(GraphSessionFixture, destroying_a_draft_runs_the_arena_release_order) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    ReleaseLog log;
    std::unique_ptr<GraphDraft> draft = GraphDraft::create(backend.get(), kSmall);
    REQUIRE_NOT_NULL(draft.get());
    CHECK(log.steps().empty());
    draft.reset();
    CHECK(log.steps() == kArenaOrder);
}

TEST_CASE(GraphSessionFixture, destroying_a_session_runs_the_arena_release_order_once) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<GraphDraft> draft = GraphDraft::create(backend.get(), kSmall);
    REQUIRE_NOT_NULL(draft.get());
    build_add(*draft, 4);
    ReleaseLog log;
    std::unique_ptr<GraphSession> session = GraphSession::allocate(std::move(draft), backend.get());
    REQUIRE_NOT_NULL(session.get());
    CHECK(log.steps().empty());
    session.reset();
    CHECK(log.steps() == kArenaOrder);
}
