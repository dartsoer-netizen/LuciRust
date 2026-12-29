#pragma once

#include <cstdint>

namespace luci::inkling2 {

// The loop controllers: in fused kernels, or in products with a kernel each
// side of them.
enum class ControllerKernels { fused, separate };

// The router: one kernel that selects and weighs, or one for each.
enum class RouterKernel { fused, separate };

// K and V of a sliding window layer: written by one kernel, or by one each.
enum class KvWriteKernel { both, each };

// The sum of the experts after the fused router: together with the FFN
// convolution and the residual, or on its own.
enum class ExpertSumKernel { with_convolution, masked };

// Where several kernels compute the same, which one a step uses depends on its
// token count (spec section 3.13).
class StepKernels {
public:
    StepKernels(std::int64_t tokens, std::int64_t experts_used)
        : controllers_(tokens <= most_tokens_fused ? ControllerKernels::fused
                                                   : ControllerKernels::separate),
          router_(tokens <= most_tokens_fused ? RouterKernel::fused : RouterKernel::separate),
          kv_write_(tokens <= most_tokens_both_writes ? KvWriteKernel::both
                                                      : KvWriteKernel::each),
          expert_sum_(tokens == 1 && experts_used <= most_experts_convolved
                          ? ExpertSumKernel::with_convolution
                          : ExpertSumKernel::masked) {}

    ControllerKernels controllers() const { return controllers_; }
    RouterKernel router() const { return router_; }
    KvWriteKernel kv_write() const { return kv_write_; }
    ExpertSumKernel expert_sum() const { return expert_sum_; }

private:
    static constexpr std::int64_t most_tokens_fused = 16;
    static constexpr std::int64_t most_tokens_both_writes = 8;
    static constexpr std::int64_t most_experts_convolved = 8;

    ControllerKernels controllers_;
    RouterKernel router_;
    KvWriteKernel kv_write_;
    ExpertSumKernel expert_sum_;
};

}  // namespace luci::inkling2
