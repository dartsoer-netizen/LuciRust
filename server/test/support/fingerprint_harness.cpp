// SPDX-License-Identifier: Apache-2.0

#include "fingerprint_harness.h"

#include "graph_fingerprint.h"
#include "recording_backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if !defined(_WIN32)
#include <unistd.h>
extern char ** environ;
#endif

namespace fs = std::filesystem;

namespace luce_test {
namespace {

struct Tally {
    int    run     = 0;
    int    failed  = 0;
    int    updated = 0;
    size_t bytes   = 0;
};

// Writes `text` to the fixture unless it already holds it.
void update_fixture(const std::string & id, const std::string & fixture, const std::string & text, double secs,
                    Tally & t) {
    std::string old;
    const bool same = read_file(fixture, old) && old == text;
    if (!same && !write_file(fixture, text)) {
        std::printf("FAIL %s: could not write %s\n", id.c_str(), fixture.c_str());
        ++t.failed;
        return;
    }
    t.updated += same ? 0 : 1;
    std::printf("%s %s (%.2f s)\n", same ? "SAME   " : "UPDATED", id.c_str(), secs);
}

void compare_fixture(const std::string & id, const std::string & fixture, const std::string & text, double secs,
                     Tally & t) {
    std::string expected;
    if (!read_file(fixture, expected)) {
        std::printf("FAIL %s: missing fixture %s (run with --update)\n", id.c_str(), fixture.c_str());
        ++t.failed;
        return;
    }
    const std::string d = compare_strict(expected, text);
    const bool pass = d.empty();
    if (!pass) std::printf("  %s: %s\n", id.c_str(), d.c_str());
    std::printf("%s %s (%.2f s)\n", pass ? "PASS" : "FAIL", id.c_str(), secs);
    if (!pass) ++t.failed;
}

void check_fixture(const std::string & id, const std::string & fixture, const std::string & text, double secs,
                   const FingerprintOptions & opt, Tally & t) {
    t.bytes += text.size();
    if (opt.update) {
        update_fixture(id, fixture, text, secs, t);
    } else {
        compare_fixture(id, fixture, text, secs, t);
    }
}

// Prepares, records and checks one scenario. Returns the recording, or "" if
// the scenario failed before it was compared.
std::string run_one(ggml_backend_t be, const FingerprintSuite & suite, const FingerprintScenario & sc,
                    const FingerprintOptions & opt, Tally & t) {
    ++t.run;
    clear_luce_env();
    const auto ts = std::chrono::steady_clock::now();

    std::string error;
    const ScenarioBody body = sc.prepare(be, error);
    if (!body) {
        std::printf("FAIL %s: %s\n", sc.id.c_str(), error.c_str());
        ++t.failed;
        return {};
    }
    recording_start(be);
    const bool ok = body(error);
    std::string text = "# " + suite.header + ": " + sc.id + "\n" + recording_stop(be);
    const std::string values = "# " + suite.header + " uploads: " + sc.id + "\n" + recording_uploads(be);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
    if (!ok) {
        std::printf("FAIL %s: %s\n", sc.id.c_str(), error.c_str());
        ++t.failed;
        return {};
    }
    if (!opt.dump_dir.empty()) write_file(opt.dump_dir + "/" + sc.id + ".txt", text);
    if (!opt.dump_dir.empty() && suite.record_uploads) write_file(opt.dump_dir + "/" + sc.id + ".values.txt", values);

    check_fixture(sc.id, opt.fixture_dir + "/" + sc.id + ".txt", text, secs, opt, t);
    if (suite.record_uploads) {
        check_fixture(sc.id + " values", opt.fixture_dir + "/" + sc.id + ".values.txt", values, secs, opt, t);
    }
    return text;
}

} // namespace

void clear_luce_env() {
#if !defined(_WIN32)
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (std::strncmp(*e, "LUCE_", 5) == 0 && eq) names.emplace_back(*e, (size_t) (eq - *e));
    }
    for (const auto & n : names) unsetenv(n.c_str());
#endif
}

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

TempDir::TempDir(const std::string & prefix) {
    std::string tmpl = (fs::temp_directory_path() / (prefix + "-XXXXXX")).string();
#if defined(_WIN32)
    path_ = tmpl;
    fs::create_directories(path_);
#else
    if (mkdtemp(tmpl.data())) path_ = tmpl;
#endif
}

TempDir::~TempDir() {
    std::error_code ec;
    if (!path_.empty()) fs::remove_all(path_, ec);
}

bool parse_fingerprint_options(int argc, char ** argv, FingerprintOptions & opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--update") opt.update = true;
        else if (a == "--scan-op-params") opt.scan_op_params = true;
        else if (a.rfind("--only=", 0) == 0) opt.only = a.substr(7);
        else if (a.rfind("--dump=", 0) == 0) opt.dump_dir = a.substr(7);
        else if (a.rfind("--fixtures=", 0) == 0) opt.fixture_dir = a.substr(11);
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

int run_fingerprint_suite(const FingerprintSuite & suite, const FingerprintOptions & opt) {
    const auto t0 = std::chrono::steady_clock::now();
    set_op_params_pointer_scan(opt.scan_op_params);
    const BackendPtr backend = recording_backend_new();
    Tally t;
    std::map<std::string, std::string> recorded;

    for (const auto & sc : suite.scenarios) {
        if (!opt.only.empty() && sc.id.find(opt.only) == std::string::npos) continue;
        std::string text = run_one(backend.get(), suite, sc, opt, t);
        if (!text.empty()) recorded[sc.id] = std::move(text);
    }
    if (suite.check_recorded && !suite.check_recorded(recorded)) ++t.failed;

    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d scenario(s), %d failed%s, %.1f KiB of fingerprints, %.1f s\n", t.run, t.failed,
                opt.update ? (", " + std::to_string(t.updated) + " fixture(s) rewritten").c_str() : "",
                t.bytes / 1024.0, total);
    if (opt.scan_op_params) {
        std::printf("op_params pointer candidates: %d\n", op_params_pointer_hits());
    }
    if (t.run == 0) {
        std::printf("FAIL: no scenario matched\n");
        return 1;
    }
    return t.failed == 0 ? 0 : 1;
}

} // namespace luce_test
