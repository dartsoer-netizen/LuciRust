// SPDX-License-Identifier: Apache-2.0
//
// Inkling2StepCtx: the per-step values one Inkling2 graph build passes to its
// layer builders, instead of long lists of loose tensors, counts and flags.
//
// It is a plain parameter bundle, not a class: it has no invariant to protect
// (every field is a value the builder already chose, and a null input tensor
// just means the path has none). Builders take it as `const Inkling2StepCtx &`,
// so nothing below a graph build changes its fields; a builder that runs one
// graph over several planes or streams makes one context per plane / stream
// (at_plane).
//
// The fields are fixed, but `graph` points at state the layer builders do
// change: they add nodes to graph.ctx / graph.gf and append to the vector behind
// graph.expert_nodes. `graph` is the graph under construction, not a step
// input; GraphSession (refactor step 8) takes it over.
//
// It holds no model weights, no cache and no attention-residual state (blocks,
// bank, bank_out stay parameters of the layer builders).

#pragma once

#include "ggml.h"

#include <vector>

namespace luce::common {

// What a graph build computes. Known before the graph's inputs exist, so the
// builders that create the inputs take it alone.
struct Inkling2StepMode {
    int  n_tokens        = 0;     // rows of the step (2DSD tree: the row bucket)
    bool verify          = false; // target verify: conv state goes to the verify ring
    bool use_split       = false; // experts (and the target LM head) split onto the expert backend
    bool use_split_kv    = false; // target global KV split onto the remote backend
    bool capture_taps    = false; // target: record the DSpark taps
    bool has_later       = false; // 2DSD core: later passes mix the bank of the previous pass
    int  path_b          = 0;     // 2DSD tree: path-width bucket
    bool fused_loop_ctrl = false; // 2DSD: fused loop-controller kernels where the shapes allow

    // Target conv-state write mode: 2 = write the verify ring, 1 = update the live state.
    int write_mode() const { return verify ? 2 : 1; }
};

// The graph under construction. Reached through a const Inkling2StepCtx, but
// mutable: builders add nodes to ctx / gf and push to *expert_nodes.
struct Inkling2StepGraph {
    ggml_context *               ctx          = nullptr;
    ggml_cgraph *                gf           = nullptr; // null: the caller expands the outputs
    std::vector<ggml_tensor *> * expert_nodes = nullptr; // nodes the scheduler puts on the expert backend
};

// Per-step graph inputs; null where a path has none.
struct Inkling2StepInputs {
    ggml_tensor * pos        = nullptr; // I32 [T] positions (RoPE / relative bias)
    ggml_tensor * write_pos  = nullptr; // I32 [T] cache rows to write (2DSD drafter)
    ggml_tensor * meta       = nullptr; // I32 KV meta ([4], or [m_stride, T] for the tree)
    ggml_tensor * flags      = nullptr; // I32 [T] 2DSD row flags
    ggml_tensor * prefix_len = nullptr; // I32 [1] 2DSD committed prefix length
};

struct Inkling2StepCtx {
    Inkling2StepGraph  graph = {};
    Inkling2StepInputs in    = {};
    int                plane = 0; // loop pass / 2DSD prefix plane
    Inkling2StepMode   mode  = {};

    // The same step on another loop pass / plane.
    Inkling2StepCtx at_plane(int p) const {
        Inkling2StepCtx s = *this;
        s.plane = p;
        return s;
    }
};

} // namespace luce::common
