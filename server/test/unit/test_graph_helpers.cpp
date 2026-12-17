// SPDX-License-Identifier: Apache-2.0
//
// common/graph/tensor_views.h and common/graph/custom_op.h: view shapes,
// strides and offsets, token concat order, op_params, sources and null
// handling. Builds tensors in a no-alloc context; nothing is computed.

#include "common/graph/custom_op.h"
#include "common/graph/tensor_views.h"

#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <array>
#include <cstring>
#include <span>

using luce::common::CustomOp;
using luce::common::concat_tokens;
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

// The fold concat_tokens must match: concat_s in inkling2_graph.cpp before 6b.
ggml_tensor * reference_concat(ggml_context * c, std::span<ggml_tensor * const, 3> arr) {
    ggml_tensor * r = arr[0];
    for (size_t si = 1; si < arr.size(); ++si) r = ggml_concat(c, r, arr[si], 1);
    return r;
}

bool same_concat_node(const ggml_tensor * a, const ggml_tensor * b) {
    return a->op == GGML_OP_CONCAT && b->op == GGML_OP_CONCAT && same_layout(a, b) &&
           a->op_params[0] == b->op_params[0] && a->src[1] == b->src[1];
}

void concat(ggml_context * c) {
    // Borrowed ggml handles: c owns them.
    const std::array<ggml_tensor *, 3> p = {
        ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 2),
        ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 3),
        ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 5),
    };

    const size_t used = ggml_used_mem(c);
    check(concat_tokens(c, std::span{p}.first<1>()) == p[0], "concat_tokens of one part is the part itself");
    check(ggml_used_mem(c) == used, "concat_tokens of one part adds no node");

    ggml_tensor * two = concat_tokens(c, std::span{p}.first<2>());
    check(two->op == GGML_OP_CONCAT && op_i32(two, 0) == 1, "two parts: one concat on dim 1");
    check(two->src[0] == p[0] && two->src[1] == p[1], "two parts: concat(p0, p1)");
    check(two->ne[0] == 8 && two->ne[1] == 5 && two->type == GGML_TYPE_F32, "two parts: [8, 2 + 3]");

    ggml_tensor * three = concat_tokens(c, p);
    ggml_tensor * inner = three->src[0];
    check(three->op == GGML_OP_CONCAT && op_i32(three, 0) == 1 && three->src[1] == p[2],
          "three parts: outer concat(acc, p2) on dim 1");
    check(inner->op == GGML_OP_CONCAT && inner->src[0] == p[0] && inner->src[1] == p[1] && op_i32(inner, 0) == 1,
          "three parts: inner concat(p0, p1) on dim 1, a new node");
    check(inner != two, "three parts: builds its own nodes");
    check(inner->ne[1] == 5 && three->ne[0] == 8 && three->ne[1] == 10, "three parts: [8, 5] then [8, 10]");

    ggml_tensor * ref = reference_concat(c, p);
    check(same_concat_node(three, ref) && same_concat_node(inner, ref->src[0]) && inner->src[0] == ref->src[0]->src[0],
          "three parts: same node sequence as the concat_s fold");

    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, three);
    check(ggml_graph_n_nodes(gf) == 2 && ggml_graph_node(gf, 0) == inner && ggml_graph_node(gf, 1) == three,
          "three parts: graph order inner, outer");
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
    ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    row_view(ctx.get());
    tok_view(ctx.get());
    concat(ctx.get());
    op_params(ctx.get());
    set_op(ctx.get());
    new_op(ctx.get());
    if (g_failures) return 1;
    std::printf("graph helpers: all checks passed\n");
    return 0;
}
