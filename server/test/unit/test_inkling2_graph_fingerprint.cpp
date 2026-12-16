// SPDX-License-Identifier: Apache-2.0
//
// Inkling2 graph fingerprint test (single GPU path, no GPU needed).
//
// Builds a synthetic Inkling 2 Mini model (see inkling2_synthetic_model.h),
// loads it onto a recording backend (see inkling2_recording_backend.h), drives
// the Inkling2 graph builders directly, and compares the recorded graphs with
// the fixtures in test/fixtures/inkling2_fingerprint/<variant>/<scenario>.txt,
// in strict and canonical mode (see inkling2_fingerprint.h).
//
//   test_inkling2_graph_fingerprint                     run every scenario, both modes
//   test_inkling2_graph_fingerprint --update            rewrite the fixtures
//   test_inkling2_graph_fingerprint --mode=canonical    compare in one mode only
//   test_inkling2_graph_fingerprint --only=<scenario>   run matching scenarios only
//   test_inkling2_graph_fingerprint --dump=<dir>        also write the recordings
//   test_inkling2_graph_fingerprint --scan-op-params    report pointer-like op_params
//   test_inkling2_graph_fingerprint --mixed-wavefront-segv
//       run the `mixed` wavefront prefill in a child process; passes only if the
//       child dies by SIGSEGV (the known wqgrs == nullptr crash, #1114)

#include "inkling2_fingerprint.h"
#include "inkling2_recording_backend.h"
#include "inkling2_synthetic_model.h"
#include "inkling2_tensor_names.h"

#include "inkling2_2dsd_draft.h"
#include "inkling2_2dsd_graph.h"
#include "inkling2_cache.h"
#include "inkling2_graph.h"
#include "inkling2_internal.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#endif

#ifndef LUCE_INKLING2_FINGERPRINT_FIXTURE_DIR
#define LUCE_INKLING2_FINGERPRINT_FIXTURE_DIR "test/fixtures/inkling2_fingerprint"
#endif

namespace fs = std::filesystem;
using namespace luce::common;
using namespace luce_test::inkling2_fp;

namespace {

// ── Environment ─────────────────────────────────────────────────────────────

// Unsets every LUCE_* variable so a developer's shell cannot change the graphs.
// A scenario that needs a flag sets it with luce_test::ScopedEnvVar
// (test/scoped_env.h).
void clear_luce_env() {
#if defined(_WIN32)
    // The test does not run on Windows (no check-cpu there); nothing to clear.
#else
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (std::strncmp(*e, "LUCE_", 5) == 0 && eq) names.emplace_back(*e, (size_t) (eq - *e));
    }
    for (const auto & n : names) unsetenv(n.c_str());
#endif
}

// ── ggml ownership ──────────────────────────────────────────────────────────

struct GgmlContextFree {
    void operator()(ggml_context * c) const { ggml_free(c); }
};
struct GallocrFree {
    void operator()(ggml_gallocr * g) const { ggml_gallocr_free(g); }
};

// ── Model loading ───────────────────────────────────────────────────────────

enum class Drafter { DSpark, TwoDSD };

constexpr int kMaxCtx   = 2048;
constexpr int kMaxChunk = 512;

struct LoadedModel {
    Inkling2Weights w;
    Inkling2Cache   cache;
    bool            loaded = false;

    ~LoadedModel() {
        if (loaded) {
            free_inkling2_cache(cache);
            free_inkling2_weights(w);
        }
    }
};

bool load_model(ggml_backend_t be, const SyntheticModelPaths & paths, Drafter drafter,
                LoadedModel & m, std::string & error) {
    if (!load_inkling2_gguf(paths.gguf, be, /*expert_backend=*/nullptr, m.w, error)) return false;
    m.loaded = true;
    const bool ok = (drafter == Drafter::DSpark)
        ? load_inkling2_dspark_safetensors(paths.dspark, be, m.w, error)
        : load_inkling2_2dsd_drafter(paths.twodsd_dir, be, m.w, error);
    if (!ok) return false;
    if (!create_inkling2_cache(be, /*expert_backend=*/nullptr, m.w, kMaxCtx, kMaxChunk,
                               GGML_TYPE_Q8_0, m.cache, error)) {
        return false;
    }
    // Give every persistent tensor a field-derived name, so the fingerprints
    // tell layers apart (see inkling2_tensor_names.h), and fail if any is left.
    name_inkling2_tensors(m.w, m.cache);
    const auto unnamed = unnamed_inkling2_tensors(m.w, m.cache);
    if (!unnamed.empty()) {
        error = std::to_string(unnamed.size()) + " persistent tensor(s) without a stable name, first: " + unnamed[0];
        for (const auto & u : unnamed) std::fprintf(stderr, "  unnamed: %s\n", u.c_str());
        return false;
    }
    return true;
}

std::vector<int32_t> make_tokens(int n) {
    std::vector<int32_t> t((size_t) n);
    for (int i = 0; i < n; ++i) t[(size_t) i] = (int32_t) ((i * 37 + 11) % SyntheticDims::vocab_unpadded);
    return t;
}

// ── Scenarios ───────────────────────────────────────────────────────────────

struct ScenarioCtx {
    ggml_backend_t be;    // non-owning handle; owned by the BackendPtr in run_scenarios
    LoadedModel &  model; // owned by run_scenarios
    std::string    error;

    bool fail(const std::string & what) {
        if (error.empty()) error = what;
        return false;
    }
    void pause() { recording_pause(be); }
    void resume() { recording_resume(be); }
};

struct Scenario {
    Inkling2Variant                     variant;
    const char *                        name;
    Drafter                             drafter;
    std::function<bool(ScenarioCtx &)>  run;
};

// Unrecorded chunked prefill of `n` tokens from position 0.
bool setup_prefill(ScenarioCtx & s, int n) {
    s.pause();
    const auto toks = make_tokens(n);
    const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, toks.data(), n, 0,
                                    /*verify=*/false, /*need_logits=*/false, /*capture_taps=*/true);
    s.resume();
    return r.ok || s.fail("set-up prefill failed");
}

// Unrecorded 2DSD prefill of `n` tokens from position 0.
bool setup_2dsd_prefill(ScenarioCtx & s, int n) {
    s.pause();
    const auto toks = make_tokens(n);
    int32_t greedy = -1;
    const bool ok = inkling2_2dsd_prefill_chunk(s.be, s.model.w, s.model.cache, toks.data(), n, 0,
                                                /*is_last_chunk=*/true, greedy);
    s.resume();
    return ok || s.fail("set-up 2DSD prefill failed");
}

// A small speculation tree after a committed prefix of length P:
//   slot 0: pos P,   one loop done (depth 1)
//   slot 1: pos P+1, child of 0      slot 2: pos P+1, child of 0 (sibling)
//   slot 3: pos P+2, child of 1
// `extra_depth` advances every node's depth, as after one more advance call.
std::vector<Inkling2TwoDSDNodeDesc> make_tree_nodes(int P, int extra_depth) {
    std::vector<Inkling2TwoDSDNodeDesc> nodes(4);
    nodes[0] = { 101, 0, P,     1 + extra_depth, {} };
    nodes[1] = { 102, 1, P + 1, 0 + extra_depth, { 0 } };
    nodes[2] = { 103, 2, P + 1, 0 + extra_depth, { 0 } };
    nodes[3] = { 104, 3, P + 2, 0 + extra_depth, { 0, 1 } };
    return nodes;
}

constexpr uint32_t kReadoutMask = (1u << 1) | (1u << 2) | (1u << 3);
constexpr int      kTreePrefix  = 64;

std::vector<Scenario> make_scenarios() {
    std::vector<Scenario> v;
    const auto F = Inkling2Variant::Fused;
    const auto X = Inkling2Variant::Mixed;

    for (const auto variant : { F, X }) {
        for (const int pos0 : { 0, 11 }) {
            v.push_back({ variant, pos0 == 0 ? "prefill_t512_pos0" : "prefill_t512_pos11", Drafter::DSpark,
                [pos0](ScenarioCtx & s) {
                    const auto toks = make_tokens(512);
                    const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, toks.data(), 512, pos0,
                                                    false, false, /*capture_taps=*/true);
                    return r.ok || s.fail("inkling2_forward failed");
                } });
        }
    }

    for (const auto variant : { F, X }) {
        v.push_back({ variant, "decode_t1", Drafter::DSpark, [](ScenarioCtx & s) {
            if (!setup_prefill(s, 512)) return false;
            const int32_t tok = 42;
            const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, &tok, 1, 512, false, false, true);
            return r.ok || s.fail("decode failed");
        } });

        v.push_back({ variant, "verify_t4", Drafter::DSpark, [](ScenarioCtx & s) {
            if (!setup_prefill(s, 512)) return false;
            const auto toks = make_tokens(4);
            const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, toks.data(), 4, 512,
                                            /*verify=*/true, false, /*capture_taps=*/true);
            if (!r.ok) return s.fail("verify forward failed");
            // The real caller derives `retained` from the verify read-back (zeros
            // here); the rollback graph does not depend on its value.
            return inkling2_verify_rollback(s.be, s.model.w, s.model.cache, 512, /*retained=*/2) ||
                   s.fail("verify rollback failed");
        } });
    }

    // Verify past the graph builder's token-count thresholds: T <= 8 selects the
    // fused SWA K/V conv + write and a cached verify workspace, T <= 16 the fused
    // loop-controller and router kernels. T=12 crosses the first, T=24 both
    // (checked against verify_t4 in check_verify_thresholds).
    for (const int T : { 12, 24 }) {
        v.push_back({ F, T == 12 ? "verify_t12" : "verify_t24", Drafter::DSpark, [T](ScenarioCtx & s) {
            if (!setup_prefill(s, 512)) return false;
            const auto toks = make_tokens(T);
            const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, toks.data(), T, 512,
                                            /*verify=*/true, false, /*capture_taps=*/true);
            return r.ok || s.fail("verify forward failed");
        } });
    }

    // Decode with sampling on: the forward graph, then the cached top-candidate
    // extraction graph over its logits (need_logits and fast_sample_temp > 0).
    v.push_back({ F, "decode_t1_top_cands", Drafter::DSpark, [](ScenarioCtx & s) {
        if (!setup_prefill(s, 512)) return false;
        const int32_t tok = 42;
        const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, &tok, 1, 512, false,
                                        /*need_logits=*/true, true, /*allow_split=*/true,
                                        /*fast_sample_temp=*/0.8f);
        return r.ok || s.fail("decode with top candidates failed");
    } });

    // From 4 chunks on the wavefront replays its cached stage graphs: stage 1
    // from 4 chunks, stage 3 from 5, stage 2 from 6.
    for (const int n_chunks : { 2, 3, 6 }) {
        const char * name = n_chunks == 2 ? "wavefront_2streams" : n_chunks == 3 ? "wavefront_3streams" : "wavefront_6streams";
        v.push_back({ F, name, Drafter::DSpark,
            [n_chunks](ScenarioCtx & s) {
                const int chunk = 64;
                const auto toks = make_tokens(chunk * n_chunks);
                const auto r = inkling2_prefill_wavefront(s.be, s.model.w, s.model.cache, toks.data(),
                                                          chunk * n_chunks, 0, chunk, false, true);
                return r.ok || s.fail("wavefront prefill failed");
            } });
    }

    v.push_back({ F, "dspark_draft_commit_taps", Drafter::DSpark, [](ScenarioCtx & s) {
        if (!setup_prefill(s, 512)) return false;
        std::vector<int32_t> drafts;
        if (!inkling2_dspark_draft(s.be, s.model.w, s.model.cache, /*anchor=*/42, /*anchor_pos=*/512,
                                   /*n_draft=*/7, drafts, /*max_draft=*/7)) {
            return s.fail("dspark draft failed");
        }
        // Unrecorded verify of the anchor + 7 drafts, then commit 3 of its taps.
        s.pause();
        const auto toks = make_tokens(8);
        const auto r = inkling2_forward(s.be, s.model.w, s.model.cache, toks.data(), 8, 512, true, false, true);
        const bool rb = r.ok && inkling2_verify_rollback(s.be, s.model.w, s.model.cache, 512, 3);
        s.resume();
        if (!rb || !s.model.cache.verify_ws[8].taps_out) return s.fail("set-up verify failed");
        return inkling2_dspark_commit_taps(s.be, s.model.w, s.model.cache, s.model.cache.verify_ws[8].taps_out, 512, 3) ||
               s.fail("dspark commit taps failed");
    } });

    for (const auto variant : { F, X }) {
        v.push_back({ variant, "2dsd_prefill_chunk", Drafter::TwoDSD, [](ScenarioCtx & s) {
            const auto toks = make_tokens(512);
            int32_t greedy = -1;
            return inkling2_2dsd_prefill_chunk(s.be, s.model.w, s.model.cache, toks.data(), 512, 0, true, greedy) ||
                   s.fail("2DSD prefill chunk failed");
        } });

        v.push_back({ variant, "2dsd_prefill_wavefront", Drafter::TwoDSD, [](ScenarioCtx & s) {
            const auto toks = make_tokens(192);
            int32_t greedy = -1;
            return inkling2_2dsd_prefill_wavefront(s.be, s.model.w, s.model.cache, toks.data(), 192, 0, 64, greedy) ||
                   s.fail("2DSD prefill wavefront failed");
        } });

        v.push_back({ variant, "2dsd_advance_nodes", Drafter::TwoDSD, [](ScenarioCtx & s) {
            if (!setup_2dsd_prefill(s, kTreePrefix)) return false;
            std::vector<int> rows;
            std::vector<int32_t> argmax;
            // First call: prelude (3 fresh nodes) + core (4 rows, one later pass) + coda.
            // Second call: no fresh node, so no prelude.
            for (const int extra : { 0, 1 }) {
                if (!inkling2_2dsd_advance_nodes(s.be, s.model.w, s.model.cache, make_tree_nodes(kTreePrefix, extra),
                                                 kReadoutMask, /*allow_split=*/false, rows, argmax)) {
                    return s.fail("2DSD advance failed");
                }
            }
            return true;
        } });
    }

    v.push_back({ F, "2dsd_commit_nodes", Drafter::TwoDSD, [](ScenarioCtx & s) {
        if (!setup_2dsd_prefill(s, kTreePrefix)) return false;
        s.pause();
        std::vector<int> rows;
        std::vector<int32_t> argmax;
        bool ok = true;
        for (const int extra : { 0, 1 }) {
            ok = ok && inkling2_2dsd_advance_nodes(s.be, s.model.w, s.model.cache, make_tree_nodes(kTreePrefix, extra),
                                                   kReadoutMask, false, rows, argmax);
        }
        s.resume();
        if (!ok) return s.fail("set-up advance failed");
        const int slots[2] = { 0, 1 };
        return inkling2_2dsd_commit_nodes(s.be, s.model.w, s.model.cache, slots, 2) || s.fail("2DSD commit failed");
    } });

    v.push_back({ F, "2dsd_draft_batch", Drafter::TwoDSD, [](ScenarioCtx & s) {
        if (!setup_2dsd_prefill(s, kTreePrefix)) return false;
        s.pause();
        std::vector<int> rows;
        std::vector<int32_t> argmax;
        const bool ok = inkling2_2dsd_advance_nodes(s.be, s.model.w, s.model.cache, make_tree_nodes(kTreePrefix, 0),
                                                    kReadoutMask, false, rows, argmax);
        s.resume();
        if (!ok) return s.fail("set-up advance failed");
        // One leaf drafting from the committed prefix (depth 3, no span) and one
        // from an in-flight depth-1 readout over its ancestor span.
        std::vector<Inkling2TwoDSDDraftReq> reqs(2);
        reqs[0] = { 102, kTreePrefix + 1, 3, {} };
        reqs[1] = { 104, kTreePrefix + 3, 1, { 0, 1, 3 } };
        std::vector<Inkling2TwoDSDDraftOut> out;
        return inkling2_2dsd_draft_batch(s.be, s.model.w, s.model.cache, reqs, out) || s.fail("2DSD draft batch failed");
    } });

    v.push_back({ F, "2dsd_prefix_store", Drafter::TwoDSD, [](ScenarioCtx & s) {
        if (!setup_2dsd_prefill(s, kTreePrefix)) return false;
        // inkling2_2dsd_append_prefix_kv_graph only adds nodes to a caller's
        // graph; build that graph here the way the prefill builders do.
        const int T = 4;
        const size_t max_nodes = 512;
        ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true };
        const std::unique_ptr<ggml_context, GgmlContextFree> ctx(ggml_init(gp));
        ggml_context * c = ctx.get();
        ggml_cgraph * gf = ggml_new_graph_custom(c, max_nodes, false);
        ggml_tensor * feats = ggml_new_tensor_2d(c, GGML_TYPE_F16, 5 * s.model.w.n_embd, T);
        ggml_tensor * pos   = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
        ggml_tensor * wpos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
        ggml_set_input(feats);
        ggml_set_input(pos);
        ggml_set_input(wpos);
        inkling2_2dsd_append_prefix_kv_graph(c, gf, s.model.w.twodsd, s.model.cache.tree, feats, pos, wpos);
        const std::unique_ptr<ggml_gallocr, GallocrFree> ga(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(s.be)));
        const bool built = ga && ggml_gallocr_alloc_graph(ga.get(), gf) &&
                           ggml_backend_graph_compute(s.be, gf) == GGML_STATUS_SUCCESS;
        if (!built) return s.fail("append prefix KV graph failed");
        const int slots[3] = { 0, 1, 2 };
        return inkling2_2dsd_commit_prefix_kv_from_slots(s.be, s.model.w, s.model.cache, slots, 3, kTreePrefix) ||
               s.fail("commit prefix KV from slots failed");
    } });

    return v;
}

// ── Driver ──────────────────────────────────────────────────────────────────

struct Options {
    bool        update = false;
    bool        strict = true;
    bool        canonical = true;
    bool        scan_op_params = false;
    bool        mixed_wavefront_segv = false;
    std::string only;
    std::string dump_dir;
    std::string fixture_dir = LUCE_INKLING2_FINGERPRINT_FIXTURE_DIR;
};

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_file(const std::string & path, const std::string & text) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::binary);
    f << text;
    return (bool) f;
}

struct TempDir {
    std::string path;
    TempDir() {
        std::string tmpl = (fs::temp_directory_path() / "inkling2-fp-XXXXXX").string();
#if defined(_WIN32)
        path = tmpl;
        fs::create_directories(path);
#else
        if (mkdtemp(tmpl.data())) path = tmpl;
#endif
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

#if !defined(_WIN32)
// Runs the `mixed` wavefront prefill in a child process. On the current code it
// dereferences a null wqgrs (inkling2_graph.cpp run_single_layer and the fused
// core); the test passes only if the child dies by SIGSEGV.
int run_mixed_wavefront_segv() {
    TempDir tmp;
    SyntheticModelPaths paths;
    std::string err;
    if (tmp.path.empty() || !write_synthetic_model(tmp.path, Inkling2Variant::Mixed, paths, err)) {
        std::fprintf(stderr, "FAIL: could not write the synthetic model: %s\n", err.c_str());
        return 1;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) {
        std::perror("fork");
        return 1;
    }
    if (pid == 0) {
        rlimit no_core = { 0, 0 };
        setrlimit(RLIMIT_CORE, &no_core);
        clear_luce_env();
        const BackendPtr backend = recording_backend_new();
        ggml_backend_t be = backend.get();
        LoadedModel m;
        std::string error;
        if (!load_model(be, paths, Drafter::DSpark, m, error)) {
            std::fprintf(stderr, "child: model load failed: %s\n", error.c_str());
            _exit(2);
        }
        const auto toks = make_tokens(128);
        const auto r = inkling2_prefill_wavefront(be, m.w, m.cache, toks.data(), 128, 0, 64, false, true);
        std::fprintf(stderr, "child: wavefront prefill returned ok=%d\n", r.ok ? 1 : 0);
        _exit(r.ok ? 0 : 3);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        std::perror("waitpid");
        return 1;
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV) {
        std::printf("PASS mixed/wavefront: child died by SIGSEGV (known wqgrs == nullptr crash)\n");
        return 0;
    }
    if (WIFSIGNALED(status)) {
        std::printf("FAIL mixed/wavefront: child died by signal %d, expected SIGSEGV\n", WTERMSIG(status));
    } else {
        std::printf("FAIL mixed/wavefront: child exited with code %d, expected death by SIGSEGV\n",
                    WEXITSTATUS(status));
    }
    return 1;
}
#endif

// Leaf names in a fingerprint that are empty ("-") or ggml-generated (leaf_N,
// node_N, "... (view)"): every leaf must carry a real or derived name, so
// fingerprints never depend on ggml's build-order numbering.
std::vector<std::string> auto_named_leafs(const std::string & text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (line.size() < 2 || line[0] != 'L' || line[1] < '0' || line[1] > '9') continue;
        std::istringstream ls(line);
        std::string idx, name;
        ls >> idx >> name;
        std::string decoded;
        for (size_t i = 0; i < name.size(); ++i) {
            if (name[i] == '%' && i + 2 < name.size()) {
                decoded.push_back((char) std::stoi(name.substr(i + 1, 2), nullptr, 16));
                i += 2;
            } else {
                decoded.push_back(name[i]);
            }
        }
        if (name == "-" || is_auto_tensor_name(decoded)) out.push_back(line);
    }
    // References outside the graph are written as X:<name>.
    for (size_t at = text.find("X:"); at != std::string::npos; at = text.find("X:", at + 2)) {
        out.push_back(text.substr(at, text.find_first_of(" ,\n", at) - at));
    }
    return out;
}

// Histogram of a graph's compute ops: op name plus, for INKLING2_OP, its
// sub-op (first op-param word). Views and reshapes are left out.
std::map<std::string, int> op_histogram(const FpGraph & g) {
    std::map<std::string, int> h;
    for (const auto & n : g.nodes) {
        if (n.op == "VIEW" || n.op == "RESHAPE" || n.op == "PERMUTE" || n.op == "TRANSPOSE") continue;
        std::string key = n.op;
        if (n.op == "INKLING2_OP") key += ":" + n.params.substr(0, n.params.find('.'));
        ++h[key];
    }
    return h;
}

std::string histogram_diff(const std::map<std::string, int> & a, const std::map<std::string, int> & b) {
    std::string out;
    std::map<std::string, int> keys = a;
    for (const auto & kv : b) keys[kv.first];
    for (const auto & kv : keys) {
        const auto ia = a.find(kv.first), ib = b.find(kv.first);
        const int na = ia == a.end() ? 0 : ia->second, nb = ib == b.end() ? 0 : ib->second;
        if (na != nb) out += " " + kv.first + " " + std::to_string(na) + "->" + std::to_string(nb);
    }
    return out;
}

// The verify forward graphs (graph 0) at T=4, 12 and 24 must use different
// kernels where the builder's thresholds switch (T <= 8, T <= 16): each must
// differ from the previous one in its compute-op mix, not just in sizes.
bool check_verify_thresholds(const std::map<std::string, std::string> & recorded) {
    const char * ids[3] = { "fused/verify_t4", "fused/verify_t12", "fused/verify_t24" };
    std::map<std::string, int> hist[3];
    for (int i = 0; i < 3; ++i) {
        const auto it = recorded.find(ids[i]);
        if (it == recorded.end()) return true; // not all three ran (--only)
        std::vector<FpGraph> g;
        std::string err;
        if (!parse_fingerprint(it->second, g, err) || g.empty()) {
            std::printf("FAIL verify thresholds: %s does not parse: %s\n", ids[i], err.c_str());
            return false;
        }
        hist[i] = op_histogram(g[0]);
    }
    bool ok = true;
    for (int i = 1; i < 3; ++i) {
        const std::string d = histogram_diff(hist[i - 1], hist[i]);
        std::printf("%s verify thresholds: %s -> %s:%s\n", d.empty() ? "FAIL" : "PASS", ids[i - 1], ids[i],
                    d.empty() ? " same compute ops" : d.c_str());
        ok = ok && !d.empty();
    }
    return ok;
}

int run_scenarios(const Options & opt) {
    const auto t0 = std::chrono::steady_clock::now();
    TempDir tmp;
    if (tmp.path.empty()) {
        std::fprintf(stderr, "FAIL: could not create a temp directory\n");
        return 1;
    }
    SyntheticModelPaths paths[2];
    for (const auto variant : { Inkling2Variant::Fused, Inkling2Variant::Mixed }) {
        std::string err;
        const std::string dir = tmp.path + "/" + variant_name(variant);
        fs::create_directories(dir);
        if (!write_synthetic_model(dir, variant, paths[(int) variant], err)) {
            std::fprintf(stderr, "FAIL: could not write the %s model: %s\n", variant_name(variant), err.c_str());
            return 1;
        }
    }

    recording_set_pointer_scan(opt.scan_op_params);
    const BackendPtr backend = recording_backend_new();
    ggml_backend_t be = backend.get();
    int n_run = 0, n_fail = 0, n_updated = 0;
    size_t fixture_bytes = 0;
    std::map<std::string, std::string> recorded;

    for (const auto & sc : make_scenarios()) {
        const std::string id = std::string(variant_name(sc.variant)) + "/" + sc.name;
        if (!opt.only.empty() && id.find(opt.only) == std::string::npos) continue;
        ++n_run;
        clear_luce_env();
        const auto ts = std::chrono::steady_clock::now();

        LoadedModel m;
        ScenarioCtx ctx{ be, m, {} };
        if (!load_model(be, paths[(int) sc.variant], sc.drafter, m, ctx.error)) {
            std::printf("FAIL %s: model load failed: %s\n", id.c_str(), ctx.error.c_str());
            ++n_fail;
            continue;
        }

        recording_start(be);
        const bool ok = sc.run(ctx);
        std::string text = "# inkling2 graph fingerprint v1: " + id + "\n" + recording_stop(be);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        if (!ok) {
            std::printf("FAIL %s: %s\n", id.c_str(), ctx.error.c_str());
            ++n_fail;
            continue;
        }
        if (!opt.dump_dir.empty()) write_file(opt.dump_dir + "/" + id + ".txt", text);
        const auto auto_names = auto_named_leafs(text);
        if (!auto_names.empty()) {
            std::printf("FAIL %s: %zu leaf(s) without a stable name, first: %s\n", id.c_str(), auto_names.size(),
                        auto_names[0].c_str());
            ++n_fail;
            continue;
        }
        recorded[id] = text;

        const std::string fixture = opt.fixture_dir + "/" + id + ".txt";
        fixture_bytes += text.size();
        if (opt.update) {
            std::string old;
            const bool same = read_file(fixture, old) && old == text;
            if (!same && !write_file(fixture, text)) {
                std::printf("FAIL %s: could not write %s\n", id.c_str(), fixture.c_str());
                ++n_fail;
                continue;
            }
            n_updated += same ? 0 : 1;
            std::printf("%s %s (%.2f s)\n", same ? "SAME   " : "UPDATED", id.c_str(), secs);
            continue;
        }

        std::string expected;
        if (!read_file(fixture, expected)) {
            std::printf("FAIL %s: missing fixture %s (run with --update)\n", id.c_str(), fixture.c_str());
            ++n_fail;
            continue;
        }
        const auto fixture_auto = auto_named_leafs(expected);
        if (!fixture_auto.empty()) {
            std::printf("FAIL %s: fixture has %zu leaf(s) without a stable name, first: %s (run with --update)\n",
                        id.c_str(), fixture_auto.size(), fixture_auto[0].c_str());
            ++n_fail;
            continue;
        }
        std::string verdict;
        bool pass = true;
        if (opt.strict) {
            const std::string d = compare_strict(expected, text);
            verdict += d.empty() ? " strict=PASS" : " strict=FAIL";
            if (!d.empty()) {
                pass = false;
                std::printf("  %s strict: %s\n", id.c_str(), d.c_str());
            }
        }
        if (opt.canonical) {
            const std::string d = compare_canonical(expected, text);
            verdict += d.empty() ? " canonical=PASS" : " canonical=FAIL";
            if (!d.empty()) {
                pass = false;
                std::printf("  %s canonical:\n%s", id.c_str(), d.c_str());
            }
        }
        std::printf("%s %s:%s (%.2f s)\n", pass ? "PASS" : "FAIL", id.c_str(), verdict.c_str(), secs);
        if (!pass) ++n_fail;
    }
    if (!check_verify_thresholds(recorded)) ++n_fail;
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d scenario(s), %d failed%s, %.1f KiB of fingerprints, %.1f s\n", n_run, n_fail,
                opt.update ? (", " + std::to_string(n_updated) + " fixture(s) rewritten").c_str() : "",
                fixture_bytes / 1024.0, total);
    if (opt.scan_op_params) {
        std::printf("op_params pointer candidates: %d\n", recording_pointer_hits());
    }
    if (n_run == 0) {
        std::printf("FAIL: no scenario matched\n");
        return 1;
    }
    return n_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--update") opt.update = true;
        else if (a == "--scan-op-params") opt.scan_op_params = true;
        else if (a == "--mixed-wavefront-segv") opt.mixed_wavefront_segv = true;
        else if (a == "--mode=strict") opt.canonical = false;
        else if (a == "--mode=canonical") opt.strict = false;
        else if (a == "--mode=both") { opt.strict = opt.canonical = true; }
        else if (a.rfind("--only=", 0) == 0) opt.only = a.substr(7);
        else if (a.rfind("--dump=", 0) == 0) opt.dump_dir = a.substr(7);
        else if (a.rfind("--fixtures=", 0) == 0) opt.fixture_dir = a.substr(11);
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (opt.mixed_wavefront_segv) {
#if defined(_WIN32)
        std::fprintf(stderr, "--mixed-wavefront-segv needs fork()\n");
        return 2;
#else
        return run_mixed_wavefront_segv();
#endif
    }
    return run_scenarios(opt);
}
