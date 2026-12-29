#pragma once

#include <luci/graph/custom_node.h>

#include <cstdint>

namespace luci::inkling2::ops {

// The operation of the vendored library that holds the kernels of this model.
inline constexpr std::int32_t kernel_operation = 113;

// The numbers of the kernels. inkling2/tests/kernel_numbers.test.cpp compares
// them with the library's.
enum class Kernel : std::int32_t {
    attn_res_mix = 0,
    controller_norm = 1,
    controller_apply = 2,
    sconv = 3,
    attn_rel = 7,
    situ = 9,
    top_ids = 10,
    top_weights = 11,
    softcap_slice = 12,
    masked_sum = 20,
    sconv_kv_write = 22,
    router_q8_topk = 24,
    controller_down = 25,
    kv_write_both = 27,
    expert_sum = 28,
    clip_rel_table = 31,
    top_candidates = 32,
    controller_blend = 33,
    rms_norm = 34,
};

class Kernels {
public:
    // The node of `kernel` with a result of `type` and `shape`.
    static CustomNode node(Kernel kernel, ElementType type, const Shape & shape) {
        return CustomNode(kernel_operation, static_cast<std::int32_t>(kernel), type, shape);
    }
};

}  // namespace luci::inkling2::ops
