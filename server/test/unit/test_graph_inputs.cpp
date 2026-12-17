// SPDX-License-Identifier: Apache-2.0
//
// common/graph/graph_inputs.h: upload_positions round trip on the CPU backend.

#include "CppUnitTestFramework.hpp"
#include "common/graph/graph_inputs.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <vector>

using namespace CppUnitTestFramework;
using luce::common::upload_positions;

namespace {

struct GraphInputsFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

constexpr int kSlots = 8;
constexpr int32_t kSentinel = -12345;

// One I32 tensor of kSlots elements on the CPU backend, every element kSentinel.
struct PosTensor {
    ggml_backend_ptr backend{ggml_backend_cpu_init()};
    ggml_context_ptr ctx{ggml_init({ggml_tensor_overhead(), nullptr, true})};
    // Borrowed ggml handle: ctx owns the metadata, buf the data.
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, kSlots);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get())};

    PosTensor() {
        const std::vector<int32_t> fill(kSlots, kSentinel);
        ggml_backend_tensor_set(t, fill.data(), 0, sizeof(int32_t) * kSlots);
    }

    std::vector<int32_t> read() const {
        std::vector<int32_t> out(kSlots);
        ggml_backend_tensor_get(t, out.data(), 0, sizeof(int32_t) * kSlots);
        return out;
    }
};

} // namespace

TEST_CASE(GraphInputsFixture, writes_consecutive_positions) {
    PosTensor p;
    REQUIRE_NOT_NULL(p.buf.get());
    upload_positions(p.t, 100, kSlots);
    const std::vector<int32_t> got = p.read();
    for (int i = 0; i < kSlots; ++i) CHECK_EQUAL(got[(size_t) i], 100 + i);
}

TEST_CASE(GraphInputsFixture, writes_only_the_first_n) {
    PosTensor p;
    REQUIRE_NOT_NULL(p.buf.get());
    upload_positions(p.t, 7, 3);
    const std::vector<int32_t> got = p.read();
    CHECK_EQUAL(got[0], 7);
    CHECK_EQUAL(got[1], 8);
    CHECK_EQUAL(got[2], 9);
    for (int i = 3; i < kSlots; ++i) CHECK_EQUAL(got[(size_t) i], kSentinel);
}

TEST_CASE(GraphInputsFixture, zero_count_writes_nothing) {
    PosTensor p;
    REQUIRE_NOT_NULL(p.buf.get());
    upload_positions(p.t, 0, 0);
    for (int32_t v : p.read()) CHECK_EQUAL(v, kSentinel);
}

TEST_CASE(GraphInputsFixture, negative_and_zero_start) {
    PosTensor p;
    REQUIRE_NOT_NULL(p.buf.get());
    upload_positions(p.t, -2, 4);
    const std::vector<int32_t> got = p.read();
    CHECK_EQUAL(got[0], -2);
    CHECK_EQUAL(got[1], -1);
    CHECK_EQUAL(got[2], 0);
    CHECK_EQUAL(got[3], 1);
}
