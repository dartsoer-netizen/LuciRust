// SPDX-License-Identifier: Apache-2.0

#include "inkling2_fingerprint.h"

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

std::string field(const std::string & token, const char * key, bool & ok) {
    const std::string k = std::string(key) + "=";
    if (!starts_with(token, k.c_str())) {
        ok = false;
        return {};
    }
    return token.substr(k.size());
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

} // namespace luce_test::inkling2_fp
