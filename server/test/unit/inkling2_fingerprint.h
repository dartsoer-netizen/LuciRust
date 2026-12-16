// SPDX-License-Identifier: Apache-2.0
//
// Inkling2 graph fingerprint: text format, parser and comparison.
//
// The format is plain text and depends only on graph structure, so another
// graph builder (the planned Rust one) can emit the same text and be compared
// against the same fixtures. A scenario's fingerprint is the sequence of graphs
// passed to graph_compute, in call order:
//
//   graph <index> leafs <n_leafs> nodes <n_nodes>
//   L<i> <name> <type> <ne0>,<ne1>,<ne2>,<ne3>
//   ...
//   N<i> <op> p=<op_params> <type> ne=<ne0..3> nb=<nb0..3> offs=<view_offs> vs=<ref> src=<ref>,...
//   ...
//
// - Leafs come first, then nodes, each in ggml graph order.
// - <name> is the tensor name with bytes outside [A-Za-z0-9._-] written as %XX;
//   "-" when empty.
// - <op> is ggml_op_desc (unary and GLU ops give their sub-op name).
// - <op_params> is the op_params array as 32-bit words in 8-digit lowercase hex,
//   '.'-separated, up to the last non-zero word; "-" when all are zero.
// - <ref> is L<i> or N<i> by position in this graph, or "-" for none.
//   vs is the view source (ggml keeps it pointing at the root tensor and
//   view_offs relative to that root). src lists src[0..k], where k is the last
//   non-null src; null srcs before it are "-".
//
// - Leaf names are positional where the graph builder left a tensor unnamed:
//   ggml names it leaf_<n> by its position in the graph. Persistent tensors of
//   the model and cache carry field-derived names (inkling2_tensor_names.h).
//
// Comparison is strict: byte-for-byte equality of the text. Two uses of one
// tensor point to the same L<i>, so aliasing two tensors shows as a difference.

#pragma once

#include <string>
#include <vector>

namespace luce_test::inkling2_fp {

struct FpLeaf {
    std::string name;
    std::string type;
    std::string ne;
};

struct FpNode {
    std::string              op;
    std::string              params;
    std::string              type;
    std::string              ne;
    std::string              nb;
    std::string              offs;
    std::string              vs;
    std::vector<std::string> srcs;
};

struct FpGraph {
    std::vector<FpLeaf> leafs;
    std::vector<FpNode> nodes;
};

bool parse_fingerprint(const std::string & text, std::vector<FpGraph> & out, std::string & error);

// Returns "" when equal, else a description of the first difference.
std::string compare_strict(const std::string & expected, const std::string & actual);

} // namespace luce_test::inkling2_fp
