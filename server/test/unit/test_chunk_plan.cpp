// SPDX-License-Identifier: Apache-2.0
//
// common/graph/chunk_plan.h: every chunk equals the one the reference loop
// below produces (the Inkling2 wavefront split before step 6b), by index and
// by iteration.

#include "CppUnitTestFramework.hpp"
#include "common/graph/chunk_plan.h"

#include <algorithm>
#include <vector>

using namespace CppUnitTestFramework;
using luce::common::ChunkPlan;
using luce::common::TokenChunk;

namespace {

struct ChunkPlanFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

std::vector<TokenChunk> reference_chunks(int n_tokens, int chunk_size, int pos0) {
    std::vector<TokenChunk> chunks;
    for (int off = 0; off < n_tokens; off += chunk_size) {
        const int len = std::min(chunk_size, n_tokens - off);
        chunks.push_back({off, len, pos0 + off});
    }
    return chunks;
}

bool same(const TokenChunk & a, const TokenChunk & b) {
    return a.off == b.off && a.len == b.len && a.pos == b.pos;
}

// True when plan matches the reference loop by index, by iteration and in is_full.
bool matches_reference(int n_tokens, int chunk_size, int pos0) {
    const ChunkPlan plan(n_tokens, chunk_size, pos0);
    const std::vector<TokenChunk> ref = reference_chunks(n_tokens, chunk_size, pos0);
    if (plan.size() != (int) ref.size()) return false;
    for (int i = 0; i < plan.size(); ++i) {
        if (!same(plan[i], ref[(size_t) i])) return false;
        if (plan.is_full(i) != (ref[(size_t) i].len == chunk_size)) return false;
    }
    size_t k = 0;
    for (const TokenChunk c : plan.chunks()) {
        if (k >= ref.size() || !same(c, ref[k])) return false;
        ++k;
    }
    return k == ref.size();
}

} // namespace

TEST_CASE(ChunkPlanFixture, exact_division) {
    const ChunkPlan plan(12, 4, 0);
    CHECK_EQUAL(plan.size(), 3);
    CHECK_EQUAL(plan[2].off, 8);
    CHECK_EQUAL(plan[2].len, 4);
    CHECK_TRUE(plan.is_full(0) && plan.is_full(1) && plan.is_full(2));
    CHECK_TRUE(matches_reference(12, 4, 0));
    CHECK_TRUE(matches_reference(4096, 512, 0));
}

TEST_CASE(ChunkPlanFixture, short_last_chunk) {
    const ChunkPlan plan(10, 4, 0);
    CHECK_EQUAL(plan.size(), 3);
    CHECK_EQUAL(plan[2].off, 8);
    CHECK_EQUAL(plan[2].len, 2);
    CHECK_TRUE(plan.is_full(1));
    CHECK_FALSE(plan.is_full(2));
    CHECK_TRUE(matches_reference(10, 4, 0));
    CHECK_TRUE(matches_reference(4097, 512, 0));
}

TEST_CASE(ChunkPlanFixture, fewer_tokens_than_chunk) {
    const ChunkPlan plan(3, 512, 0);
    CHECK_EQUAL(plan.size(), 1);
    CHECK_EQUAL(plan[0].off, 0);
    CHECK_EQUAL(plan[0].len, 3);
    CHECK_FALSE(plan.is_full(0));
    CHECK_TRUE(matches_reference(3, 512, 0));
    CHECK_TRUE(matches_reference(1, 1, 0));
}

TEST_CASE(ChunkPlanFixture, no_tokens) {
    const ChunkPlan plan(0, 4, 7);
    CHECK_EQUAL(plan.size(), 0);
    CHECK_TRUE(plan.chunks().empty());
    CHECK_TRUE(matches_reference(0, 4, 7));
}

TEST_CASE(ChunkPlanFixture, pos0_offset) {
    const ChunkPlan plan(10, 4, 100);
    CHECK_EQUAL(plan[0].pos, 100);
    CHECK_EQUAL(plan[1].pos, 104);
    CHECK_EQUAL(plan[2].pos, 108);
    CHECK_EQUAL(plan[2].off, 8);
    CHECK_TRUE(matches_reference(10, 4, 100));
    CHECK_TRUE(matches_reference(1000, 7, 12345));
}

TEST_CASE(ChunkPlanFixture, sweep_against_reference) {
    for (int n = 0; n <= 70; ++n) {
        for (int cs = 1; cs <= 17; ++cs) {
            for (int pos0 : {0, 1, 33}) {
                REQUIRE_TRUE(matches_reference(n, cs, pos0));
            }
        }
    }
}

TEST_CASE(ChunkPlanFixture, view_outlives_plan) {
    // The plan is a temporary that ends with the full expression; the view keeps its own copy.
    const auto view = ChunkPlan(10, 4, 100).chunks();
    const std::vector<TokenChunk> ref = reference_chunks(10, 4, 100);
    size_t k = 0;
    for (const TokenChunk c : view) {
        REQUIRE_TRUE(k < ref.size());
        CHECK_TRUE(same(c, ref[k]));
        ++k;
    }
    CHECK_EQUAL(k, ref.size());
}
