// SPDX-License-Identifier: Apache-2.0
//
// Recording ggml backend for the Inkling2 graph fingerprint test.
//
// The backend owns one host buffer type (plain RAM, is_host = true), so the
// loader's upload helper takes its direct-host path and the single-GPU graph
// builders allocate their graphs on it with ggml_gallocr. graph_compute does
// not compute: when recording is on, it serializes the graph it was given and
// appends it to the current scenario's fingerprint. Tensor reads return zeros,
// so every host read-back sees the same value on every run.

#pragma once

#include "ggml-backend.h"

#include <memory>
#include <string>

namespace luce_test::inkling2_fp {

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
// graph_compute call since recording_start, in call order.
std::string recording_stop(ggml_backend_t backend);

// Diagnostic: while on, every serialized node's op_params are scanned for
// 8-byte values that point into mapped memory (/proc/self/maps), and each hit is
// reported on stderr. Returns the number of hits so far.
void recording_set_pointer_scan(bool on);
int  recording_pointer_hits();

// True for an empty name, a ggml auto-name (leaf_12, node_3) and the names ggml
// derives from them for views (" (view)", "leaf_12 (reshaped)", ...).
bool is_auto_tensor_name(const std::string & name);

// Serializes one graph in the strict fingerprint format (see the format notes
// in inkling2_fingerprint.h). `index` is the graph's position in the scenario.
// A leaf without a real name (one the graph builder created and left unnamed:
// token and position inputs, tap outputs, wavefront ring buffers) is written as
// "in:<op>.<slot>[@<name>]": the op and source slot of its first consumer and,
// when it has one, the first real name among that consumer's other inputs
// (in:GET_ROWS.1@token_embd.weight, in:MUL.0@blk.3.attn_norm). Such names
// depend only on what the leaf feeds, not on build order.
std::string serialize_graph(const struct ggml_cgraph * graph, int index);

} // namespace luce_test::inkling2_fp
