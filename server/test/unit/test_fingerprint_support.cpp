// SPDX-License-Identifier: Apache-2.0
//
// Unit test of the shared graph-fingerprint support library (test/support):
// - the recording backend records graph_compute calls in order, honours
//   pause / resume, and reads back zeros;
// - the fingerprint format round-trips through serialize_graph and
//   parse_fingerprint, and compare_strict reports a changed op param.

#include "graph_fingerprint.h"
#include "recording_backend.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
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

// out = scale(view(a, 4 elements at offset 2), 0.5), plus a node with a null
// src before a set one: every field of the node line is exercised.
struct FormatGraph {
    ggml_context_ptr ctx;
    ggml_cgraph *    graph = nullptr; // owned by ctx
    ggml_tensor *    scale = nullptr; // owned by ctx

    FormatGraph() {
        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(p));
        ggml_context * c = ctx.get();
        ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 8);
        ggml_set_name(a, "blk.0 weight"); // the space is written as %20
        ggml_tensor * v = ggml_view_1d(c, a, 4, 2 * sizeof(float));
        scale = ggml_scale(c, v, 0.5f);
        ggml_tensor * odd = ggml_add(c, scale, scale);
        odd->src[0] = nullptr; // src=-,N1
        graph = ggml_new_graph(c);
        ggml_build_forward_expand(graph, scale);
        ggml_build_forward_expand(graph, odd);
    }
};

void format() {
    FormatGraph g;
    const std::string text = serialize_graph(g.graph, 3);
    check(contains(text, "graph 3 leafs 1 nodes 3\n"), "graph header carries index and counts");
    check(contains(text, "L0 blk.0%20weight f32 8,1,1,1\n"), "leaf names escape bytes outside [A-Za-z0-9._-]");
    check(contains(text, " nb=4,16,16,16 offs=8 vs=L0 src=L0\n"), "a view carries its offset and root");
    check(contains(text, "N1 SCALE p=3f000000 f32"), "op params are hex words up to the last non-zero one");
    check(contains(text, " src=-,N1\n"), "a null src before a set one is written as -");

    std::vector<FpGraph> parsed;
    std::string err;
    check(parse_fingerprint(text, parsed, err), "a serialized graph parses");
    check(parsed.size() == 1 && parsed[0].leafs.size() == 1 && parsed[0].nodes.size() == 3,
          "parse keeps one graph with its leafs and nodes");
    if (parsed.size() == 1 && parsed[0].nodes.size() == 3) {
        const FpNode & n = parsed[0].nodes[1];
        check(n.op == "SCALE" && n.params == "3f000000" && n.type == "f32", "parse reads op, params and type");
        check(n.ne == "4,1,1,1" && n.vs == "-" && n.srcs.size() == 1 && n.srcs[0] == "N0",
              "parse reads shape, view source and sources");
        const FpNode & odd = parsed[0].nodes[2];
        check(odd.srcs.size() == 2 && odd.srcs[0] == "-" && odd.srcs[1] == "N1", "parse keeps null srcs in place");
    }
    check(!parse_fingerprint("L0 a f32 1,1,1,1\n", parsed, err), "an entry before a graph header is rejected");
    check(!parse_fingerprint("graph 0 leafs 1 nodes 0\nL1 a f32 1,1,1,1\n", parsed, err),
          "an out-of-order leaf is rejected");

    check(compare_strict(text, text).empty(), "compare_strict accepts equal texts");
    const float half = 0.25f;
    std::memcpy(g.scale->op_params, &half, sizeof(half));
    const std::string changed = serialize_graph(g.graph, 3);
    const std::string d = compare_strict(text, changed);
    check(contains(d, "first difference at line 4") && contains(d, "p=3f000000") && contains(d, "p=3e800000"),
          "compare_strict reports the line of a changed op param, expected and actual");
    check(!compare_strict(text, text + "graph 4 leafs 0 nodes 0\n").empty(), "compare_strict reports an extra graph");

    set_op_params_pointer_scan(true);
    const int hits0 = op_params_pointer_hits();
    const ggml_tensor * self = g.scale;
    std::memcpy(g.scale->op_params, &self, sizeof(self));
    serialize_graph(g.graph, 0);
    check(op_params_pointer_hits() > hits0, "the pointer scan reports a pointer in op_params");
    set_op_params_pointer_scan(false);
}

} // namespace

int main() {
    const BackendPtr backend = recording_backend_new();
    recording(backend.get());
    format();
    if (g_failures) return 1;
    std::printf("fingerprint support: all checks passed\n");
    return 0;
}
