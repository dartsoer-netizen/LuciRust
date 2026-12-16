// SPDX-License-Identifier: Apache-2.0
//
// Unit test of the shared graph-fingerprint support library (test/support):
// the recording backend records graph_compute calls in order, honours
// pause / resume, and reads back zeros.

#include "recording_backend.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace luce_test;

namespace {

int g_failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool contains(const std::string & s, const char * part) { return s.find(part) != std::string::npos; }

// A two-leaf graph: out = a + b, allocated on the recording backend.
struct TinyGraph {
    ggml_context_ptr ctx;
    ggml_gallocr_ptr alloc;
    ggml_cgraph *    graph = nullptr; // owned by ctx
    ggml_tensor *    a     = nullptr; // owned by ctx
    ggml_tensor *    out   = nullptr; // owned by ctx

    explicit TinyGraph(ggml_backend_t be) {
        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(p));
        a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
        ggml_tensor * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_input(a);
        ggml_set_input(b);
        out = ggml_add(ctx.get(), a, b);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)));
        ggml_gallocr_alloc_graph(alloc.get(), graph);
    }
};

void recording(ggml_backend_t be) {
    check(recording_backend_is(be), "recording_backend_is accepts the recording backend");
    check(!recording_backend_is(nullptr), "recording_backend_is rejects null");

    TinyGraph g(be);
    check(ggml_backend_graph_compute(be, g.graph) == GGML_STATUS_SUCCESS, "compute before recording succeeds");

    recording_start(be);
    ggml_backend_graph_compute(be, g.graph);
    recording_pause(be);
    ggml_backend_graph_compute(be, g.graph); // not recorded
    recording_resume(be);
    ggml_backend_graph_compute(be, g.graph);
    const std::string text = recording_stop(be);

    check(contains(text, "graph 0 leafs 2 nodes 1\n"), "first recorded graph is graph 0");
    check(contains(text, "graph 1 leafs 2 nodes 1\n"), "the call after resume is graph 1");
    check(!contains(text, "graph 2"), "the paused call is not recorded");
    check(contains(text, "L0 a f32 8,1,1,1\n"), "leafs carry name, type and shape");
    check(contains(text, "N0 ADD p=- f32 ne=8,1,1,1 nb=4,32,32,32 offs=0 vs=- src=L0,L1\n"),
          "the node line carries op, params, layout and sources");

    ggml_backend_graph_compute(be, g.graph);
    recording_start(be);
    check(recording_stop(be).empty(), "recording_start clears earlier graphs, calls after stop are not kept");

    std::vector<float> host = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(g.a, host.data(), 0, ggml_nbytes(g.a));
    ggml_backend_tensor_get(g.a, host.data(), 0, ggml_nbytes(g.a));
    bool zeros = true;
    for (float v : host) zeros = zeros && v == 0.0f;
    check(zeros, "tensor reads return zeros whatever was written");
}

} // namespace

int main() {
    const BackendPtr backend = recording_backend_new();
    recording(backend.get());
    if (g_failures) return 1;
    std::printf("fingerprint support: all checks passed\n");
    return 0;
}
