// SPDX-License-Identifier: Apache-2.0

#include "inkling2_fingerprint.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace luce_test::inkling2_fp {
namespace {

bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    out.push_back(cur);
    return out;
}

// ggml names unnamed tensors leaf_<n> / node_<n> while building a graph; those
// names depend on build order, so canonical mode treats them as no name.
bool is_auto_name(const std::string & name) {
    for (const char * prefix : { "leaf_", "node_" }) {
        if (!starts_with(name, prefix)) continue;
        const std::string digits = name.substr(std::char_traits<char>::length(prefix));
        if (!digits.empty() && std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c); })) {
            return true;
        }
    }
    return false;
}

bool is_view_op(const std::string & op) {
    return op == "VIEW" || op == "RESHAPE" || op == "PERMUTE" || op == "TRANSPOSE";
}

std::string hex64(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016" PRIx64, v);
    return buf;
}

std::string field(const std::string & token, const char * key, bool & ok) {
    const std::string k = std::string(key) + "=";
    if (!starts_with(token, k.c_str())) {
        ok = false;
        return {};
    }
    return token.substr(k.size());
}

struct CanonicalSummary {
    std::vector<uint64_t> outputs;
    std::vector<uint64_t> nodes;
};

CanonicalSummary canonical_summary(const FpGraph & g) {
    std::vector<uint64_t> leaf_hash(g.leafs.size());
    for (size_t i = 0; i < g.leafs.size(); ++i) {
        const auto & l = g.leafs[i];
        const std::string name = (l.name == "-" || is_auto_name(l.name)) ? "" : l.name;
        leaf_hash[i] = fnv1a64("L|" + name + "|" + l.type + "|" + l.ne);
    }

    // Graph order is topological, so every node's inputs are hashed before it.
    std::vector<uint64_t> node_hash(g.nodes.size(), 0);
    std::vector<bool> used(g.nodes.size(), false);
    auto ref_hash = [&](const std::string & r) -> std::string {
        if (r == "-") return "-";
        if (r.size() < 2 || (r[0] != 'L' && r[0] != 'N') || !std::isdigit((unsigned char) r[1])) return r;
        const size_t idx = std::stoul(r.substr(1));
        if (r[0] == 'L' && idx < leaf_hash.size()) return hex64(leaf_hash[idx]);
        if (r[0] == 'N' && idx < node_hash.size()) return hex64(node_hash[idx]);
        return "?" + r;
    };
    auto mark_used = [&](const std::string & r) {
        if (r.size() > 1 && r[0] == 'N' && std::isdigit((unsigned char) r[1])) {
            const size_t idx = std::stoul(r.substr(1));
            if (idx < used.size()) used[idx] = true;
        }
    };
    // First input reached from src[0] through view-like nodes.
    std::function<std::string(const std::string &)> producer = [&](const std::string & r) -> std::string {
        if (r.size() > 1 && r[0] == 'N' && std::isdigit((unsigned char) r[1])) {
            const size_t idx = std::stoul(r.substr(1));
            if (idx < g.nodes.size() && is_view_op(g.nodes[idx].op) && !g.nodes[idx].srcs.empty()) {
                return producer(g.nodes[idx].srcs[0]);
            }
        }
        return ref_hash(r);
    };

    CanonicalSummary s;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const auto & n = g.nodes[i];
        std::string key;
        if (is_view_op(n.op)) {
            key = "V|" + n.type + "|" + n.ne + "|" + n.nb + "|" + n.offs + "|" + ref_hash(n.vs) + "|" +
                  (n.srcs.empty() ? std::string("-") : producer(n.srcs[0]));
        } else {
            key = "N|" + n.op + "|" + n.params + "|" + n.type + "|" + n.ne + "|" + n.nb + "|" + n.offs + "|" +
                  ref_hash(n.vs) + "|";
            for (size_t k = 0; k < n.srcs.size(); ++k) {
                if (k) key.push_back(',');
                key += ref_hash(n.srcs[k]);
            }
        }
        node_hash[i] = fnv1a64(key);
        mark_used(n.vs);
        for (const auto & r : n.srcs) mark_used(r);
        if (!is_view_op(n.op)) s.nodes.push_back(node_hash[i]);
    }
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!used[i]) s.outputs.push_back(node_hash[i]);
    }
    std::sort(s.outputs.begin(), s.outputs.end());
    std::sort(s.nodes.begin(), s.nodes.end());
    return s;
}

// Number of elements of `a` missing from `b` (both sorted multisets).
size_t multiset_missing(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b) {
    std::vector<uint64_t> diff;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(diff));
    return diff.size();
}

} // namespace

uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char ch : s) {
        h ^= ch;
        h *= 0x100000001b3ull;
    }
    return h;
}

bool parse_fingerprint(const std::string & text, std::vector<FpGraph> & out, std::string & error) {
    out.clear();
    std::istringstream in(text);
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        auto fail = [&](const char * what) {
            error = "line " + std::to_string(line_no) + ": " + what + ": " + line;
            return false;
        };
        std::istringstream ls(line);
        std::vector<std::string> tok;
        for (std::string t; ls >> t;) tok.push_back(t);
        if (tok[0] == "graph") {
            out.emplace_back();
            continue;
        }
        if (out.empty()) return fail("entry before the first graph header");
        FpGraph & g = out.back();
        if (tok[0][0] == 'L') {
            if (tok.size() != 4) return fail("malformed leaf");
            if (tok[0] != "L" + std::to_string(g.leafs.size())) return fail("leaf out of order");
            g.leafs.push_back(FpLeaf{ tok[1], tok[2], tok[3] });
        } else if (tok[0][0] == 'N') {
            if (tok.size() != 9) return fail("malformed node");
            if (tok[0] != "N" + std::to_string(g.nodes.size())) return fail("node out of order");
            bool ok = true;
            FpNode n;
            n.op     = tok[1];
            n.params = field(tok[2], "p", ok);
            n.type   = tok[3];
            n.ne     = field(tok[4], "ne", ok);
            n.nb     = field(tok[5], "nb", ok);
            n.offs   = field(tok[6], "offs", ok);
            n.vs     = field(tok[7], "vs", ok);
            const std::string src = field(tok[8], "src", ok);
            if (!ok) return fail("malformed node field");
            if (src != "-") n.srcs = split(src, ',');
            g.nodes.push_back(std::move(n));
        } else {
            return fail("unknown entry");
        }
    }
    return true;
}

std::string compare_strict(const std::string & expected, const std::string & actual) {
    if (expected == actual) return "";
    std::istringstream a(expected), b(actual);
    std::string la, lb;
    int line_no = 0;
    while (true) {
        const bool ha = (bool) std::getline(a, la);
        const bool hb = (bool) std::getline(b, lb);
        ++line_no;
        if (!ha && !hb) return "texts differ only in trailing bytes";
        if (!ha || !hb || la != lb) {
            return "first difference at line " + std::to_string(line_no) + "\n  expected: " +
                   (ha ? la : std::string("<end of fixture>")) + "\n  actual:   " +
                   (hb ? lb : std::string("<end of recording>"));
        }
    }
}

std::string compare_canonical(const std::string & expected, const std::string & actual) {
    std::vector<FpGraph> ge, ga;
    std::string err;
    if (!parse_fingerprint(expected, ge, err)) return "fixture does not parse: " + err;
    if (!parse_fingerprint(actual, ga, err)) return "recording does not parse: " + err;
    if (ge.size() != ga.size()) {
        return "graph count differs: expected " + std::to_string(ge.size()) + ", got " + std::to_string(ga.size());
    }
    std::string report;
    for (size_t i = 0; i < ge.size(); ++i) {
        const CanonicalSummary se = canonical_summary(ge[i]);
        const CanonicalSummary sa = canonical_summary(ga[i]);
        if (se.outputs == sa.outputs && se.nodes == sa.nodes) continue;
        std::ostringstream os;
        os << "graph " << i << ": outputs " << se.outputs.size() << " -> " << sa.outputs.size()
           << " (" << multiset_missing(se.outputs, sa.outputs) << " missing, "
           << multiset_missing(sa.outputs, se.outputs) << " new), compute nodes " << se.nodes.size()
           << " -> " << sa.nodes.size() << " (" << multiset_missing(se.nodes, sa.nodes) << " missing, "
           << multiset_missing(sa.nodes, se.nodes) << " new)\n";
        report += os.str();
    }
    return report;
}

} // namespace luce_test::inkling2_fp
