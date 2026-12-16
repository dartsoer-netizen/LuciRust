// SPDX-License-Identifier: Apache-2.0
//
// Helpers for ggml ops that carry a sub-op id in op_params[0] and their own
// parameters in the following op_params slots.

#pragma once

#include "ggml.h"

#include <cstdint>
#include <initializer_list>

namespace luce::common {

// Writes v into op_params[idx] of t.
void set_op_i32(ggml_tensor * t, int idx, int32_t v);
void set_op_f32(ggml_tensor * t, int idx, float v);

// Which op a custom-op tensor computes: a ggml op and the sub-op id it carries in op_params[0].
struct CustomOp {
    ggml_op op;
    int32_t sub_op;
};

// Makes t a node of op reading srcs as src[0], src[1], ... in order; a nullptr
// source stays unset. Sources past the list are left as they are. Returns t.
ggml_tensor * set_custom_op(ggml_tensor * t, CustomOp op, std::initializer_list<ggml_tensor *> srcs);

// Creates a tensor of the given type and shape (1 to 4 dimensions, ne[0] first)
// and makes it a node of op reading srcs, as set_custom_op does.
ggml_tensor * new_custom_op(ggml_context * c, CustomOp op, ggml_type type,
                            std::initializer_list<int64_t> ne, std::initializer_list<ggml_tensor *> srcs);

} // namespace luce::common
