// SPDX-License-Identifier: Apache-2.0

#include "custom_op.h"

#include <algorithm>
#include <cstring>

namespace luce::common {

void set_op_i32(ggml_tensor * t, int idx, int32_t v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

void set_op_f32(ggml_tensor * t, int idx, float v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

ggml_tensor * set_custom_op(ggml_tensor * t, CustomOp op, std::initializer_list<ggml_tensor *> srcs) {
    GGML_ASSERT(srcs.size() <= GGML_MAX_SRC);
    t->op = op.op;
    set_op_i32(t, 0, op.sub_op);
    std::copy(srcs.begin(), srcs.end(), t->src);
    return t;
}

ggml_tensor * new_custom_op(ggml_context * c, CustomOp op, ggml_type type,
                            std::initializer_list<int64_t> ne, std::initializer_list<ggml_tensor *> srcs) {
    GGML_ASSERT(ne.size() >= 1 && ne.size() <= GGML_MAX_DIMS);
    return set_custom_op(ggml_new_tensor(c, type, (int) ne.size(), ne.begin()), op, srcs);
}

} // namespace luce::common
