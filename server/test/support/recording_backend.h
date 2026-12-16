// SPDX-License-Identifier: Apache-2.0
//
// Recording ggml backend for graph fingerprint tests.
//
// The backend owns one host buffer type (plain RAM, is_host = true), so a
// model loader's upload takes its direct-host path and the graph builders
// allocate their graphs on it with ggml_gallocr. graph_compute does not
// compute: when recording is on, it serializes the graph it was given and
// appends it to the current scenario's fingerprint. Tensor reads return zeros,
// so every host read-back sees the same value on every run.

#pragma once

#include "ggml-backend.h"

#include <memory>
#include <string>

namespace luce_test {

struct BackendFree {
    void operator()(ggml_backend_t backend) const;
};
using BackendPtr = std::unique_ptr<ggml_backend, BackendFree>;

// Creates the recording backend; the returned pointer frees it.
BackendPtr recording_backend_new();

bool recording_backend_is(ggml_backend_t backend);

// Starts a scenario: clears the recorded graphs and turns recording on.
void recording_start(ggml_backend_t backend);
// Pause / resume recording inside a scenario, around set-up calls whose graphs
// are not part of the fingerprint.
void recording_pause(ggml_backend_t backend);
void recording_resume(ggml_backend_t backend);
// Turns recording off and returns the fingerprint of every recorded
// graph_compute call since recording_start, in call order, in the format of
// graph_fingerprint.h.
std::string recording_stop(ggml_backend_t backend);

} // namespace luce_test
