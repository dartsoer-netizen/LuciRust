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
//
// While recording, every set_tensor upload into a recording buffer is also
// recorded: which tensor, which byte range, and an FNV-1a 64 hash of the bytes.
// The uploads are text in this format, in upload order:
//
//   uploads <n> graph <index>
//   U<j> <ref> <name> off=<offset> size=<size> fnv=<16 hex digits>
//   ...
//
// - A block lists the uploads made since the previous block. It ends at the
//   next recorded graph_compute (graph <index>, as in the graph fingerprint),
//   or at recording_pause / recording_stop ("graph -"). Empty blocks are left
//   out; <j> counts uploads across the whole scenario.
// - <ref> is the uploaded tensor's L<i> / N<i> in the graph that ends the
//   block, or "-" when it is not one of that graph's leafs or nodes (or the
//   block has no graph). <name> is encoded as in graph_fingerprint.h.
// - Uploads with recording paused or off are not recorded. Writes that do not
//   go through set_tensor (memset_tensor, cpy_tensor, a memcpy into tensor->data
//   of a host buffer) are not recorded either.
//
// The upload hook belongs to the buffer type, which every recording backend
// shares: only one recording backend may be recording at a time.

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
// The uploads recorded since recording_start, in the format above. Call after
// recording_stop; recording_start clears them.
std::string recording_uploads(ggml_backend_t backend);

} // namespace luce_test
