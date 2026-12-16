// SPDX-License-Identifier: Apache-2.0
//
// common/graph/tensor_views.h and common/graph/custom_op.h: view shapes,
// strides and offsets, op_params, sources and null handling. Builds tensors
// in a no-alloc context; nothing is computed.

#include "common/graph/custom_op.h"
#include "common/graph/tensor_views.h"

#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

using luce::common::CustomOp;
using luce::common::new_custom_op;
using luce::common::row_view_2d;
using luce::common::set_custom_op;
using luce::common::set_op_f32;
using luce::common::set_op_i32;
using luce::common::token_view;

namespace {

int g_failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

int32_t op_i32(const ggml_tensor * t, int idx) {
    int32_t v;
    std::memcpy(&v, &t->op_params[idx], sizeof(v));
    return v;
}

float op_f32(const ggml_tensor * t, int idx) {
    float v;
    std::memcpy(&v, &t->op_params[idx], sizeof(v));
    return v;
}

bool same_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->type != b->type) return false;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] != b->ne[i] || a->nb[i] != b->nb[i]) return false;
    }
    return true;
}

void row_view(ggml_context * c) {
    ggml_tensor * src = ggml_new_tensor_2d(c, GGML_TYPE_F32, 10, 4);
    ggml_tensor * v = row_view_2d(c, src, 3, 5);
    check(v->op == GGML_OP_VIEW && v->view_src == src, "row_view_2d is a view of src");
    check(v->ne[0] == 5 && v->ne[1] == 4 && v->ne[2] == 1, "row_view_2d keeps every column, n_rows rows");
    check(v->nb[0] == src->nb[0] && v->nb[1] == src->nb[1], "row_view_2d keeps src strides");
    check(v->view_offs == 3 * sizeof(float), "row_view_2d starts at row_off elements");

    ggml_tensor * h = ggml_new_tensor_2d(c, GGML_TYPE_F16, 16, 3);
    ggml_tensor * hv = row_view_2d(c, h, 6, 2);
    check(hv->view_offs == 6 * sizeof(uint16_t) && hv->nb[1] == h->nb[1], "row_view_2d offsets by the element size");
}

void tok_view(ggml_context * c) {
    ggml_tensor * src = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 6);
    ggml_tensor * v = token_view(c, src, 2, 3);
    check(v->op == GGML_OP_VIEW && v->view_src == src, "token_view is a view of src");
    check(v->ne[0] == 8 && v->ne[1] == 3 && v->ne[2] == 1, "token_view keeps every row, len tokens");
    check(v->nb[1] == src->nb[1], "token_view keeps the token stride");
    check(v->view_offs == 2 * src->nb[1], "token_view starts at tok_off tokens");
    check(token_view(c, nullptr, 2, 3) == nullptr, "token_view of null is null");
}

void op_params(ggml_context * c) {
    ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    set_op_i32(t, 1, -7);
    set_op_f32(t, 2, 0.25f);
    set_op_i32(t, 15, 123456);
    check(op_i32(t, 1) == -7, "set_op_i32 writes the slot");
    check(op_f32(t, 2) == 0.25f, "set_op_f32 writes the slot bit-exact");
    check(op_i32(t, 15) == 123456, "set_op_i32 reaches the last slot");
    check(op_i32(t, 0) == 0 && op_i32(t, 3) == 0, "other slots stay zero");
}

void set_op(ggml_context * c) {
    ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    ggml_tensor * b = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    ggml_tensor * keep = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    t->src[3] = keep;
    check(set_custom_op(t, CustomOp{ GGML_OP_CUSTOM, 29 }, { a, nullptr, b }) == t, "set_custom_op returns t");
    check(t->op == GGML_OP_CUSTOM && op_i32(t, 0) == 29, "set_custom_op sets the op and the sub-op id");
    check(t->src[0] == a && t->src[1] == nullptr && t->src[2] == b, "sources in order; null stays unset");
    check(t->src[3] == keep, "sources past the list are left as they are");

    // Re-targeting an existing node keeps its sources and op_params past slot 0.
    set_op_f32(t, 1, 0.5f);
    set_custom_op(t, CustomOp{ GGML_OP_CUSTOM, 30 }, { b });
    check(op_i32(t, 0) == 30 && t->src[0] == b && op_f32(t, 1) == 0.5f, "re-targeting updates sub-op and src[0] only");
}

void new_op(ggml_context * c) {
    ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    const CustomOp op{ GGML_OP_CUSTOM, 42 };

    ggml_tensor * t1 = new_custom_op(c, op, GGML_TYPE_I32, { 1 }, { a });
    check(same_layout(t1, ggml_new_tensor_1d(c, GGML_TYPE_I32, 1)), "1D layout matches ggml_new_tensor_1d");
    ggml_tensor * t2 = new_custom_op(c, op, GGML_TYPE_F16, { 7, 3 }, { a });
    check(same_layout(t2, ggml_new_tensor_2d(c, GGML_TYPE_F16, 7, 3)), "2D layout matches ggml_new_tensor_2d");
    ggml_tensor * t3 = new_custom_op(c, op, GGML_TYPE_F32, { 5, 4, 2 }, { a });
    check(same_layout(t3, ggml_new_tensor_3d(c, GGML_TYPE_F32, 5, 4, 2)), "3D layout matches ggml_new_tensor_3d");
    ggml_tensor * t4 = new_custom_op(c, op, GGML_TYPE_F32, { 2, 3, 4, 5 }, { a });
    check(same_layout(t4, ggml_new_tensor_4d(c, GGML_TYPE_F32, 2, 3, 4, 5)), "4D layout matches ggml_new_tensor_4d");

    check(t3->op == GGML_OP_CUSTOM && op_i32(t3, 0) == 42, "new_custom_op sets the op and the sub-op id");
    check(t3->src[0] == a && t3->src[1] == nullptr, "new_custom_op sets the sources");
    check(t3->data == nullptr && t3->buffer == nullptr, "new_custom_op allocates no data in a no-alloc context");

    ggml_tensor * none = new_custom_op(c, op, GGML_TYPE_I32, { 1 }, {});
    check(none->src[0] == nullptr, "an empty source list leaves every source unset");
}

} // namespace

int main() {
    ggml_init_params params = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    row_view(ctx.get());
    tok_view(ctx.get());
    op_params(ctx.get());
    set_op(ctx.get());
    new_op(ctx.get());
    if (g_failures) return 1;
    std::printf("graph helpers: all checks passed\n");
    return 0;
}
