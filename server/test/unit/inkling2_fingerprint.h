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
// Strict comparison: byte-for-byte equality of the text.
//
// Canonical comparison: every leaf and node gets a 64-bit FNV-1a hash of a
// canonical string, recursively over its inputs:
//   leaf:       "L|" + name + "|" + type + "|" + ne
//               (ggml's auto-names leaf_<n> / node_<n> count as no name: "")
//   view-like   (VIEW, RESHAPE, PERMUTE, TRANSPOSE):
//               "V|" + type + "|" + ne + "|" + nb + "|" + offs + "|" + hash(vs)
//               + "|" + hash(producer), where producer is the first input
//               reached from src[0] through view-like nodes. A view therefore
//               hashes by its final shape and offset in its root tensor, not by
//               the chain of views that produced it.
//   other node: "N|" + op + "|" + op_params + "|" + type + "|" + ne + "|" + nb
//               + "|" + offs + "|" + (hash(vs) or "-") + "|" + src hashes
//               (hex, ',' separated, "-" for null)
// Node names are never hashed. Two graphs match canonically when they have the
// same multiset of output hashes (nodes no other node reads) and the same
// multiset of non-view node hashes. Build order does not matter.

#pragma once

#include <cstdint>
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

// Strict mode. Returns "" when equal, else a description of the first difference.
std::string compare_strict(const std::string & expected, const std::string & actual);

// Canonical mode. Returns "" when equal, else a description of the difference.
std::string compare_canonical(const std::string & expected, const std::string & actual);

uint64_t fnv1a64(const std::string & s);

} // namespace luce_test::inkling2_fp
