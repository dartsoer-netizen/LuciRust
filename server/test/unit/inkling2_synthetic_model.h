// SPDX-License-Identifier: Apache-2.0
//
// Synthetic Inkling 2 Mini model for the graph fingerprint test.
//
// Writes a tiny `inkling2_loop` GGUF, a bundled DSpark `mtp.safetensors`, and a
// 2DSD drafter directory (config.json + model.safetensors + mask_embedding.pt)
// with the real model's topology: 24 physical layers, a 6-layer prelude, a
// 12-layer core run for 3 passes, a 6-layer coda, SWA and global layers, block
// AttnRes, loop controllers, and the DSpark / 2DSD drafters. Only the widths
// shrink. Tensor names and metadata keys are the ones inkling2_loader.cpp reads.
// Weight values are zeros: the test never computes anything.

#pragma once

#include <string>

namespace luce_test::inkling2_fp {

enum class Inkling2Variant {
    // Q, Gate, R, Sink, K, V, K-conv-proj and V-conv-proj share Q8_0, so the
    // loader builds the fused wqgrs / wqkvgrs / wk_dyn / wv_dyn projections.
    Fused,
    // Q / Gate / R / Sink have different types and K differs from its conv
    // projection, so the loader builds neither wqgrs nor wk_dyn (issue #1114).
    Mixed,
};

const char * variant_name(Inkling2Variant v);

// Synthetic widths. Everything else keeps the real model's values.
struct SyntheticDims {
    static constexpr int n_layer_phys   = 24;
    static constexpr int core_start     = 6;
    static constexpr int core_end       = 18;
    static constexpr int n_passes       = 3;
    static constexpr int gate_rank      = 64;   // the fused loop-controller kernels require 64
    static constexpr int n_embd         = 128;
    static constexpr int n_head         = 4;
    static constexpr int n_head_kv      = 2;
    static constexpr int head_dim       = 32;
    static constexpr int n_ff_exp       = 64;
    static constexpr int n_expert       = 8;
    static constexpr int n_expert_used  = 2;
    // 2DSD drafting refuses vocabularies under 1024 (top-1024 Markov candidates).
    static constexpr int vocab_unpadded = 1024;
    static constexpr int vocab_padded   = 1088;
    static constexpr int d_rel          = 16;
    static constexpr int sconv_kernel   = 4;
    static constexpr int twodsd_n_ff    = 256;
};

struct SyntheticModelPaths {
    std::string gguf;       // target model
    std::string dspark;     // bundled DSpark mtp.safetensors
    std::string twodsd_dir; // 2DSD drafter directory
};

// Writes the model files for `variant` under `dir`. Returns false and sets
// `error` on failure.
bool write_synthetic_model(const std::string & dir,
                           Inkling2Variant variant,
                           SyntheticModelPaths & out,
                           std::string & error);

// Writes an uncompressed PyTorch ZIP holding one F32 tensor of `n` elements,
// as torch.save writes it (archive/data.pkl, archive/data/0, archive/version).
bool write_torch_f32_vector_pt(const std::string & path, int n, std::string & error);

} // namespace luce_test::inkling2_fp
