#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/config.h>

#include <cstdint>

namespace luci::inkling2 {

// The model sizes that the vendored kernels can run, all in one place. Beyond
// them a kernel aborts, leaves values out or reads past its data. The kernels are
// in deps/llama.cpp/ggml/src/ggml-cuda/inkling2-ops.cu.
class KernelLimits {
public:
    static Result<void> check(const Config & config);
    // What only the GPU kernels assert: Inkling2Model::load asks for it on a GPU. It is
    // not part of check, because the recorded graphs are of a model with narrow
    // heads, which the CPU reads and builds graphs of without computing them.
    static Result<void> check_on_gpu(const Config & config);

private:
    // The short convolutions (inkling2_sconv_kernel and the other sconv kernels)
    // keep a state of 3 values per channel and weights of 4.
    static constexpr std::int64_t taps = 4;
    // ATTN_RES_MIX asserts `n_blocks + 1 <= 8`.
    static constexpr std::int64_t most_mixed_blocks = 7;
    // The relative table kernels (inkling2_clip_r_rel_table_kernel,
    // inkling2_clip_qr_rel_table_kernel) add up at most 16 features.
    static constexpr std::int64_t most_relative_width = 16;
    // The top-k kernels (inkling2_sigmoid_topk_ids_kernel,
    // inkling2_sigmoid_topk_packed_kernel) take 8 experts on each of 32 lanes.
    static constexpr std::int64_t most_experts = 256;
    // inkling2_sigmoid_topk_packed_kernel keeps 16 chosen experts, and
    // inkling2_moe_masked_sum_kernel adds up at most 16.
    static constexpr std::int64_t most_experts_used = 16;
    // ATTN_REL, SCONV_KV_WRITE and the fused K and V write assert a head width of
    // 128, and ATTN_REL asserts 3 query heads for each key head.
    static constexpr std::int64_t head_width = 128;
    static constexpr std::int64_t queries_per_key = 3;
};

}  // namespace luci::inkling2
