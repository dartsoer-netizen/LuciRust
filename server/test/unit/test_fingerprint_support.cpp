// SPDX-License-Identifier: Apache-2.0
//
// Unit test of the shared graph-fingerprint support library (test/support):
// - the recording backend records graph_compute calls in order, honours
//   pause / resume, and reads back zeros;
// - it records set_tensor uploads (tensor, byte range, content hash) in blocks
//   that end at the next recorded graph or at pause / stop;
// - the fingerprint format round-trips through serialize_graph and
//   parse_fingerprint, and compare_strict reports a changed op param;
// - the GGUF writer's output loads with gguf_init_from_file, the safetensors
//   header matches its data, and the .pt file is a stored ZIP;
// - the harness writes fixtures with --update, then passes on them, fails on
//   a changed fixture or a failing scenario, and parses its options; with
//   record_uploads it does the same for the values fixture.

#include "fingerprint_harness.h"
#include "graph_fingerprint.h"
#include "model_writers.h"
#include "recording_backend.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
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
    ggml_tensor *    b     = nullptr; // owned by ctx
    ggml_tensor *    out   = nullptr; // owned by ctx

    explicit TinyGraph(ggml_backend_t be) {
        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(p));
        a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
        b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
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

std::string fnv_hex(const void * data, size_t size) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < size; ++i) h = (h ^ static_cast<const unsigned char *>(data)[i]) * 1099511628211ULL;
    char out[17];
    std::snprintf(out, sizeof(out), "%016llx", (unsigned long long) h);
    return out;
}

void uploads(ggml_backend_t be) {
    TinyGraph g(be);
    const std::vector<float> va = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::vector<float> vb = { 9, 10 };

    ggml_backend_tensor_set(g.a, va.data(), 0, ggml_nbytes(g.a)); // before recording: not kept
    recording_start(be);
    ggml_backend_tensor_set(g.a, va.data(), 0, ggml_nbytes(g.a));
    ggml_backend_tensor_set(g.b, vb.data(), 4 * sizeof(float), vb.size() * sizeof(float));
    ggml_backend_graph_compute(be, g.graph);
    ggml_backend_graph_compute(be, g.graph); // no upload: no block
    ggml_backend_tensor_set(g.a, vb.data(), 0, vb.size() * sizeof(float));
    recording_pause(be);
    ggml_backend_tensor_set(g.a, va.data(), 0, ggml_nbytes(g.a)); // paused: not kept
    ggml_backend_graph_compute(be, g.graph);
    recording_resume(be);
    ggml_backend_tensor_set(g.b, va.data(), 0, ggml_nbytes(g.b));
    recording_stop(be);
    const std::string text = recording_uploads(be);

    const std::string expected =
        "uploads 2 graph 0\n"
        "U0 L0 a off=0 size=32 fnv=" + fnv_hex(va.data(), 32) + "\n"
        "U1 L1 b off=16 size=8 fnv=" + fnv_hex(vb.data(), 8) + "\n"
        "uploads 1 graph -\n"
        "U2 - a off=0 size=8 fnv=" + fnv_hex(vb.data(), 8) + "\n"
        "uploads 1 graph -\n"
        "U3 - b off=0 size=32 fnv=" + fnv_hex(va.data(), 32) + "\n";
    check(text == expected, "uploads are recorded per block with ref, name, range and hash");
    if (text != expected) std::printf("  got:\n%s  expected:\n%s", text.c_str(), expected.c_str());
    check(fnv_hex(va.data(), 32) != fnv_hex(vb.data(), 8), "different bytes hash differently");

    recording_start(be);
    ggml_backend_tensor_set(g.a, va.data(), 0, ggml_nbytes(g.a));
    recording_start(be);
    recording_stop(be);
    check(recording_uploads(be).empty(), "recording_start clears earlier uploads");
    ggml_backend_tensor_set(g.a, va.data(), 0, ggml_nbytes(g.a));
    check(recording_uploads(be).empty(), "uploads after stop are not kept");
}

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

std::string read_all(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void gguf_writer(const std::string & dir) {
    const std::string path = dir + "/w.gguf";
    std::string err;
    {
        GgufWriter w;
        gguf_set_val_str(w.meta(), "general.architecture", "test_arch");
        gguf_set_val_u32(w.meta(), "test_arch.block_count", 3);
        w.add("a.weight", GGML_TYPE_F32, 16);
        w.add("b.weight", GGML_TYPE_Q8_0, 64, 4);
        w.add("c.weight", GGML_TYPE_F16, 8, 2, 5);
        check(w.write(path, err), "GgufWriter::write succeeds");
    }

    ggml_context * raw = nullptr;
    gguf_init_params p = { /*no_alloc=*/false, &raw };
    const gguf_context_ptr g(gguf_init_from_file(path.c_str(), p));
    const ggml_context_ptr ctx(raw);
    check(g != nullptr && ctx != nullptr, "the written GGUF loads with gguf_init_from_file");
    if (!g || !ctx) return;
    const int64_t arch = gguf_find_key(g.get(), "general.architecture");
    check(arch >= 0 && std::strcmp(gguf_get_val_str(g.get(), arch), "test_arch") == 0, "string metadata survives");
    const int64_t blocks = gguf_find_key(g.get(), "test_arch.block_count");
    check(blocks >= 0 && gguf_get_val_u32(g.get(), blocks) == 3, "u32 metadata survives");
    check(gguf_get_n_tensors(g.get()) == 3, "every added tensor is written");

    const ggml_tensor * b = ggml_get_tensor(ctx.get(), "b.weight");
    check(b && b->type == GGML_TYPE_Q8_0 && b->ne[0] == 64 && b->ne[1] == 4 && ggml_n_dims(b) == 2,
          "a 2-D tensor keeps its type and shape");
    const ggml_tensor * c = ggml_get_tensor(ctx.get(), "c.weight");
    check(c && c->ne[0] == 8 && c->ne[1] == 2 && c->ne[2] == 5 && ggml_n_dims(c) == 3, "a 3-D tensor keeps its shape");
    const ggml_tensor * a = ggml_get_tensor(ctx.get(), "a.weight");
    bool zeros = a && ggml_n_dims(a) == 1;
    for (int i = 0; zeros && i < 16; ++i) zeros = ((const float *) a->data)[i] == 0.0f;
    check(zeros, "a 1-D tensor is zero-filled");
}

void safetensors_writer(const std::string & dir) {
    const std::string path = dir + "/w.safetensors";
    std::string err;
    SafetensorsWriter st;
    st.add("z.weight", { 4, 3 });
    st.add("a.bias", { 5 }, "F32");
    check(st.write(path, err), "SafetensorsWriter::write succeeds");

    const std::string bytes = read_all(path);
    uint64_t hdr_len = 0;
    if (bytes.size() >= sizeof(hdr_len)) std::memcpy(&hdr_len, bytes.data(), sizeof(hdr_len));
    check(hdr_len % 8 == 0 && sizeof(hdr_len) + hdr_len <= bytes.size(), "the header length is 8-aligned and in range");
    if (hdr_len % 8 != 0 || sizeof(hdr_len) + hdr_len > bytes.size()) return;
    const auto hdr = nlohmann::json::parse(bytes.substr(sizeof(hdr_len), hdr_len), nullptr, false);
    check(!hdr.is_discarded() && hdr.contains("a.bias") && hdr.contains("z.weight"), "the header lists every tensor");
    if (hdr.is_discarded() || !hdr.contains("a.bias") || !hdr.contains("z.weight")) return;
    check(hdr["a.bias"]["dtype"] == "F32" && hdr["a.bias"]["data_offsets"] == nlohmann::json({ 0, 20 }),
          "tensors are laid out sorted by name, F32 at 4 bytes per element");
    check(hdr["z.weight"]["dtype"] == "BF16" && hdr["z.weight"]["shape"] == nlohmann::json({ 4, 3 }) &&
          hdr["z.weight"]["data_offsets"] == nlohmann::json({ 20, 44 }), "BF16 is the default dtype, 2 bytes per element");
    check(bytes.size() == sizeof(hdr_len) + hdr_len + 44, "the data section holds every tensor");
}

void torch_writer(const std::string & dir) {
    const std::string path = dir + "/w.pt";
    std::string err;
    check(write_torch_f32_vector_pt(path, 6, err), "write_torch_f32_vector_pt succeeds");
    const std::string bytes = read_all(path);
    check(bytes.compare(0, 4, "PK\x03\x04") == 0, "the .pt file starts with a ZIP local file header");
    check(bytes.find("archive/data.pkl") != std::string::npos && bytes.find("archive/data/0") != std::string::npos &&
          bytes.find("archive/version") != std::string::npos, "the .pt file holds the three torch.save records");
    check(bytes.size() >= 22 && bytes.compare(bytes.size() - 22, 4, "PK\x05\x06") == 0,
          "the .pt file ends with the ZIP end-of-central-directory record");
}

// A scenario that records `n_graphs` computes of a TinyGraph; `prepare_ok` /
// `body_ok` false make that step fail.
FingerprintScenario tiny_scenario(const std::string & id, int n_graphs, bool prepare_ok = true, bool body_ok = true) {
    return { id, [=](ggml_backend_t be, std::string & error) -> ScenarioBody {
        if (!prepare_ok) {
            error = "prepare failed";
            return {};
        }
        auto g = std::make_shared<TinyGraph>(be);
        ggml_backend_graph_compute(be, g->graph); // set-up: not recorded
        return [=](std::string & err) {
            for (int i = 0; i < n_graphs; ++i) ggml_backend_graph_compute(be, g->graph);
            if (!body_ok) err = "body failed";
            return body_ok;
        };
    } };
}

// A scenario that uploads `value` into a TinyGraph's input, then computes it.
FingerprintScenario upload_scenario(const std::string & id, float value) {
    return { id, [=](ggml_backend_t be, std::string &) -> ScenarioBody {
        auto g = std::make_shared<TinyGraph>(be);
        return [=](std::string &) {
            const std::vector<float> v(8, value);
            ggml_backend_tensor_set(g->a, v.data(), 0, ggml_nbytes(g->a));
            return ggml_backend_graph_compute(be, g->graph) == GGML_STATUS_SUCCESS;
        };
    } };
}

void harness_uploads(const std::string & dir) {
    FingerprintSuite suite;
    suite.header = "test fingerprint v1";
    suite.record_uploads = true;
    suite.scenarios = { upload_scenario("u/one", 1.0f) };

    FingerprintOptions opt;
    opt.fixture_dir = dir + "/fixtures-uploads";
    opt.update = true;
    check(run_fingerprint_suite(suite, opt) == 0, "--update writes the graph and values fixtures");
    std::string values;
    check(read_file(opt.fixture_dir + "/u/one.values.txt", values) &&
          values.rfind("# test fingerprint v1 uploads: u/one\nuploads 1 graph 0\nU0 L0 a off=0 size=32 fnv=", 0) == 0,
          "the values fixture holds the header line and the uploads");
    check(std::filesystem::exists(opt.fixture_dir + "/u/one.txt"), "the graph fixture is written too");

    opt.update = false;
    check(run_fingerprint_suite(suite, opt) == 0, "the suite passes on the values fixture it wrote");
    suite.scenarios = { upload_scenario("u/one", 2.0f) };
    check(run_fingerprint_suite(suite, opt) == 1, "a changed uploaded value fails");
    std::filesystem::remove(opt.fixture_dir + "/u/one.values.txt");
    check(run_fingerprint_suite(suite, opt) == 1, "a missing values fixture fails");
}

void harness(const std::string & dir) {
    const TempDir tmp("luce-fp-harness");
    check(!tmp.path().empty() && std::filesystem::is_directory(tmp.path()), "TempDir creates a directory");

    FingerprintSuite suite;
    suite.header = "test fingerprint v1";
    suite.scenarios = { tiny_scenario("g/one", 1), tiny_scenario("g/two", 2) };
    std::map<std::string, std::string> seen;
    suite.check_recorded = [&](const std::map<std::string, std::string> & rec) {
        seen = rec;
        return true;
    };

    FingerprintOptions opt;
    opt.fixture_dir = dir + "/fixtures";
    opt.update = true;
    check(run_fingerprint_suite(suite, opt) == 0, "--update writes the fixtures");
    std::string one;
    check(read_file(opt.fixture_dir + "/g/one.txt", one) && one.rfind("# test fingerprint v1: g/one\ngraph 0 ", 0) == 0 &&
          !contains(one, "graph 1"), "a fixture holds the header line and only the recorded graphs");
    check(seen.size() == 2 && seen["g/two"].find("graph 1") != std::string::npos, "check_recorded sees every recording");

    opt.update = false;
    check(run_fingerprint_suite(suite, opt) == 0, "the suite passes on the fixtures it wrote");

    check(write_file(opt.fixture_dir + "/g/one.txt", one + "graph 1 leafs 0 nodes 0\n"), "fixture rewrite");
    check(run_fingerprint_suite(suite, opt) == 1, "a changed fixture fails");
    opt.only = "two";
    check(run_fingerprint_suite(suite, opt) == 0, "--only skips scenarios that do not match");
    opt.only = "nothing";
    check(run_fingerprint_suite(suite, opt) == 1, "no matching scenario fails");
    opt.only.clear();

    FingerprintSuite bad = suite;
    bad.scenarios = { tiny_scenario("g/two", 2, /*prepare_ok=*/false) };
    check(run_fingerprint_suite(bad, opt) == 1, "a failing prepare fails");
    bad.scenarios = { tiny_scenario("g/two", 2, true, /*body_ok=*/false) };
    check(run_fingerprint_suite(bad, opt) == 1, "a failing body fails");
    bad.scenarios = { tiny_scenario("g/two", 2) };
    bad.check_recorded = [](const std::map<std::string, std::string> &) { return false; };
    check(run_fingerprint_suite(bad, opt) == 1, "a failing check_recorded fails");

    const char * argv_ok[] = { "t", "--update", "--only=x", "--dump=d", "--fixtures=f", "--scan-op-params" };
    FingerprintOptions parsed;
    check(parse_fingerprint_options(6, const_cast<char **>(argv_ok), parsed) && parsed.update && parsed.scan_op_params &&
          parsed.only == "x" && parsed.dump_dir == "d" && parsed.fixture_dir == "f", "every option parses");
    const char * argv_bad[] = { "t", "--nope" };
    check(!parse_fingerprint_options(2, const_cast<char **>(argv_bad), parsed), "an unknown option is rejected");

#if !defined(_WIN32)
    setenv("LUCE_FP_SUPPORT_TEST", "1", 1);
    clear_luce_env();
    check(std::getenv("LUCE_FP_SUPPORT_TEST") == nullptr, "clear_luce_env unsets LUCE_* variables");
#endif
}

} // namespace

int main() {
    const BackendPtr backend = recording_backend_new();
    recording(backend.get());
    uploads(backend.get());
    format();

    const TempDir dir("luce-fp-support");
    gguf_writer(dir.path());
    safetensors_writer(dir.path());
    torch_writer(dir.path());
    harness(dir.path());
    harness_uploads(dir.path());
    if (g_failures) return 1;
    std::printf("fingerprint support: all checks passed\n");
    return 0;
}
