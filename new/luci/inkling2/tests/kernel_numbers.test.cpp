#include <luci/inkling2/ops/kernel.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <ggml.h>

#include <array>
#include <utility>

using luci::testing::Check;

namespace {

// The numbers of ops/kernel.h are those of the vendored library.
class KernelNumbersTest {
public:
    void are_those_of_the_library() {
        using luci::inkling2::ops::Kernel;
        const auto kernels = std::to_array<std::pair<Kernel, ggml_inkling2_subop>>({
            {Kernel::attn_res_mix, GGML_INKLING2_ATTN_RES_MIX},
            {Kernel::controller_norm, GGML_INKLING2_LOOP_CTRL_PRE},
            {Kernel::controller_apply, GGML_INKLING2_LOOP_CTRL_POST},
            {Kernel::sconv, GGML_INKLING2_SCONV},
            {Kernel::attn_rel, GGML_INKLING2_ATTN_REL},
            {Kernel::situ, GGML_INKLING2_SITU},
            {Kernel::top_ids, GGML_INKLING2_SIGMOID_TOPK_IDS},
            {Kernel::top_weights, GGML_INKLING2_SIGMOID_TOPK_WTS},
            {Kernel::softcap_slice, GGML_INKLING2_SOFTCAP_SLICE},
            {Kernel::masked_sum, GGML_INKLING2_MOE_MASKED_SUM},
            {Kernel::top_candidates, GGML_INKLING2_EXACT_GPU_TOP_CANDS},
            {Kernel::sconv_kv_write, GGML_INKLING2_SCONV_KV_WRITE},
            {Kernel::router_q8_topk, GGML_INKLING2_FUSED_ROUTER_Q8_TOPK},
            {Kernel::controller_down, GGML_INKLING2_FUSED_LOOP_CTRL_PRE_DOWN},
            {Kernel::kv_write_both, GGML_INKLING2_FUSED_SCONV_KV_WRITE_KV},
            {Kernel::expert_sum, GGML_INKLING2_FUSED_MOE_MASKED_SUM_SCONV_ADD},
            {Kernel::clip_rel_table, GGML_INKLING2_FUSED_CLIP_QR_REL_TABLE},
            {Kernel::controller_blend, GGML_INKLING2_FUSED_LOOP_CTRL_GF_BLEND},
            {Kernel::rms_norm, GGML_INKLING2_RMS_NORM_BATCHED},
        });
        Check::that(luci::inkling2::ops::kernel_operation == GGML_OP_INKLING2_OP);
        for (const auto & [ours, library] : kernels) {
            Check::that(static_cast<int>(ours) == static_cast<int>(library));
        }
    }
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return KernelNumbersTest(); },
        {
            {"are_those_of_the_library", &KernelNumbersTest::are_those_of_the_library},
        });
}
