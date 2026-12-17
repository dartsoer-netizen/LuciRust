// SPDX-License-Identifier: Apache-2.0
//
// Driver for graph fingerprint tests: runs a list of scenarios on one
// recording backend (recording_backend.h), records the graphs each one
// computes, and compares the text with its fixture (graph_fingerprint.h), or
// rewrites the fixtures with --update.
//
// A model's test supplies the scenarios: each one prepares its unrecorded
// state (loads the synthetic model, runs set-up calls) and returns the body
// whose graphs are recorded. See test/README.md.

#pragma once

#include "ggml-backend.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace luce_test {

// Unsets every LUCE_* environment variable, so a developer's shell cannot
// change the graphs. A scenario that needs a flag sets it itself
// (luce_test::ScopedEnvVar, test/scoped_env.h). No-op on Windows.
void clear_luce_env();

bool read_file(const std::string & path, std::string & out);
// Creates the parent directories.
bool write_file(const std::string & path, const std::string & text);

// A fresh directory under the system temp directory, removed with its contents
// on destruction. path() is empty if it could not be created.
class TempDir {
public:
    explicit TempDir(const std::string & prefix);
    ~TempDir();
    TempDir(const TempDir &) = delete;
    TempDir & operator=(const TempDir &) = delete;

    const std::string & path() const { return path_; }

private:
    std::string path_;
};

// Command-line options shared by every fingerprint test:
//   --update            rewrite the fixtures instead of comparing
//   --only=<text>       run scenarios whose id contains <text>
//   --dump=<dir>        also write each recording to <dir>/<id>.txt
//   --fixtures=<dir>    read / write fixtures under <dir>
//   --scan-op-params    report pointer-like op_params (graph_fingerprint.h)
struct FingerprintOptions {
    bool        update         = false;
    bool        scan_op_params = false;
    std::string only;
    std::string dump_dir;
    std::string fixture_dir;
};

// Parses argv into `opt`, keeping its values for options not given. Prints the
// offending argument and returns false on an unknown one.
bool parse_fingerprint_options(int argc, char ** argv, FingerprintOptions & opt);

// The recorded part of a scenario. Sets `error` and returns false on failure.
using ScenarioBody = std::function<bool(std::string & error)>;

struct FingerprintScenario {
    // "<group>/<name>"; the fixture is <fixture_dir>/<id>.txt.
    std::string id;
    // Called with recording off, after clear_luce_env(): does the unrecorded
    // set-up (loads the model onto `be`, ...) and returns the body to record,
    // which owns that state. Returns an empty body and sets `error` on failure.
    std::function<ScenarioBody(ggml_backend_t be, std::string & error)> prepare;
};

struct FingerprintSuite {
    // Every fingerprint starts with the line "# <header>: <id>".
    std::string                      header;
    std::vector<FingerprintScenario> scenarios;
    // When set, each scenario also records its set_tensor uploads
    // (recording_uploads, recording_backend.h) and compares them with
    // <fixture_dir>/<id>.values.txt, which starts with the line
    // "# <header> uploads: <id>". --update rewrites both fixtures.
    bool record_uploads = false;
    // Optional. Runs after every scenario on the recordings that passed, by id;
    // returning false counts as one failure.
    std::function<bool(const std::map<std::string, std::string> & recorded)> check_recorded;
};

// Runs every scenario that matches opt.only, prints one PASS / FAIL /
// UPDATED / SAME line per scenario and a summary, and returns the process
// exit code (0 when nothing failed and at least one scenario ran).
int run_fingerprint_suite(const FingerprintSuite & suite, const FingerprintOptions & opt);

} // namespace luce_test
