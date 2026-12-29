// SPDX-License-Identifier: Apache-2.0

#include "graph_fingerprint.h"

#include "ggml-impl.h"
#include "ggml.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace luce_test {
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

std::string field(const std::string & token, const char * key, bool & ok) {
    const std::string k = std::string(key) + "=";
    if (!starts_with(token, k.c_str())) {
        ok = false;
        return {};
    }
    return token.substr(k.size());
}

// Names are written as one token: bytes outside [A-Za-z0-9._-] become %XX.
std::string encode_name(const char * name) {
    if (!name || !*name) return "-";
    static const char * kHex = "0123456789ABCDEF";
    std::string out;
    for (const char * p = name; *p; ++p) {
        const unsigned char ch = (unsigned char) *p;
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '.' || ch == '_' || ch == '-') {
            out.push_back((char) ch);
        } else {
            out.push_back('%');
            out.push_back(kHex[ch >> 4]);
            out.push_back(kHex[ch & 15]);
        }
    }
    return out;
}

// op_params as 32-bit words in hex, '.'-separated, up to the last non-zero word.
std::string encode_op_params(const ggml_tensor * t) {
    constexpr int kWords = GGML_MAX_OP_PARAMS / (int) sizeof(int32_t);
    int last = -1;
    for (int i = 0; i < kWords; ++i) {
        if (t->op_params[i] != 0) last = i;
    }
    if (last < 0) return "-";
    std::string out;
    char buf[16];
    for (int i = 0; i <= last; ++i) {
        std::snprintf(buf, sizeof(buf), "%08" PRIx32, (uint32_t) t->op_params[i]);
        if (i) out.push_back('.');
        out += buf;
    }
    return out;
}

bool g_pointer_scan = false;
int  g_pointer_hits = 0;

struct MappedRange {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

std::vector<MappedRange> read_mapped_ranges() {
    std::vector<MappedRange> out;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) out.push_back({ lo, hi });
    }
    return out;
}

// Reports 8-byte windows of op_params (at every 4-byte offset) whose value
// lies inside a mapped region of this process.
void scan_op_params(const ggml_tensor * t, int graph_index, int node_index,
                    const std::vector<MappedRange> & ranges) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(t->op_params);
    for (size_t off = 0; off + sizeof(uint64_t) <= GGML_MAX_OP_PARAMS; off += sizeof(int32_t)) {
        uint64_t v = 0;
        std::memcpy(&v, bytes + off, sizeof(v));
        if (v < 0x10000) continue;
        for (const auto & r : ranges) {
            if (v >= r.lo && v < r.hi) {
                ++g_pointer_hits;
                std::fprintf(stderr, "[fingerprint] op_params pointer candidate: graph %d node %d op %s byte %zu value 0x%" PRIx64 "\n",
                             graph_index, node_index, ggml_op_desc(t), off, v);
                break;
            }
        }
    }
}

std::string join4(const int64_t v[4]) {
    std::ostringstream os;
    os << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[3];
    return os.str();
}

std::string join4(const size_t v[4]) {
    std::ostringstream os;
    os << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[3];
    return os.str();
}

} // namespace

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

std::string encode_tensor_name(const char * name) { return encode_name(name); }

void set_op_params_pointer_scan(bool on) { g_pointer_scan = on; }

int op_params_pointer_hits() { return g_pointer_hits; }

std::string serialize_graph(const ggml_cgraph * graph, int index) {
    std::unordered_map<const ggml_tensor *, std::string> ref;
    ref.reserve((size_t) (graph->n_leafs + graph->n_nodes) * 2);
    for (int i = 0; i < graph->n_leafs; ++i) ref[graph->leafs[i]] = "L" + std::to_string(i);
    for (int i = 0; i < graph->n_nodes; ++i) ref[graph->nodes[i]] = "N" + std::to_string(i);
    auto ref_of = [&](const ggml_tensor * t) -> std::string {
        if (!t) return "-";
        auto it = ref.find(t);
        // Every src and view root of a built graph is one of its leafs or nodes;
        // anything else is written by name so the difference shows up.
        return it != ref.end() ? it->second : "X:" + encode_name(t->name);
    };

    std::vector<MappedRange> ranges;
    if (g_pointer_scan) ranges = read_mapped_ranges();

    std::ostringstream os;
    os << "graph " << index << " leafs " << graph->n_leafs << " nodes " << graph->n_nodes << '\n';
    for (int i = 0; i < graph->n_leafs; ++i) {
        const ggml_tensor * t = graph->leafs[i];
        os << 'L' << i << ' ' << encode_name(t->name) << ' ' << ggml_type_name(t->type)
           << ' ' << join4(t->ne) << '\n';
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * t = graph->nodes[i];
        if (g_pointer_scan) scan_op_params(t, index, i, ranges);
        int n_src = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) n_src = s + 1;
        }
        os << 'N' << i << ' ' << ggml_op_desc(t) << " p=" << encode_op_params(t)
           << ' ' << ggml_type_name(t->type) << " ne=" << join4(t->ne) << " nb=" << join4(t->nb)
           << " offs=" << t->view_offs << " vs=" << ref_of(t->view_src) << " src=";
        if (n_src == 0) os << '-';
        for (int s = 0; s < n_src; ++s) {
            if (s) os << ',';
            os << ref_of(t->src[s]);
        }
        os << '\n';
    }
    return os.str();
}

} // namespace luce_test
