// SPDX-License-Identifier: Apache-2.0
//
// common/graph/device_tensors.h: DeviceTensors on the CPU backend. Shapes and
// types follow the specs, data ranges are distinct, do not overlap and lie
// inside the allocation of one shared buffer; an empty spec list gives nullptr.

#include "CppUnitTestFramework.hpp"
#include "common/graph/device_tensors.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

using namespace CppUnitTestFramework;
using luce::common::DeviceTensors;
using luce::common::DeviceTensorSpec;

namespace {

struct DeviceTensorsFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

const std::vector<DeviceTensorSpec> kSpecs = {
    {GGML_TYPE_F32, 64, 3},
    {GGML_TYPE_F16, 32, 5},
    {GGML_TYPE_I32, 7, 1},
    {GGML_TYPE_F32, 64, 3},
};

// [begin, end) byte address of t's data. t is borrowed from the DeviceTensors.
std::pair<uintptr_t, uintptr_t> range_of(const ggml_tensor * t) {
    const uintptr_t b = (uintptr_t) t->data;
    return {b, b + ggml_nbytes(t)};
}

} // namespace

TEST_CASE(DeviceTensorsFixture, shapes_and_types_in_spec_order) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<DeviceTensors> dt = DeviceTensors::create(backend.get(), kSpecs);
    REQUIRE_NOT_NULL(dt.get());
    REQUIRE_EQUAL(dt->size(), kSpecs.size());
    for (size_t i = 0; i < kSpecs.size(); ++i) {
        const ggml_tensor * t = (*dt)[i];
        CHECK_EQUAL((int) t->type, (int) kSpecs[i].type);
        CHECK_EQUAL(t->ne[0], kSpecs[i].ne0);
        CHECK_EQUAL(t->ne[1], kSpecs[i].ne1);
        CHECK_EQUAL(t->ne[2], (int64_t) 1);
        CHECK_EQUAL(t->ne[3], (int64_t) 1);
    }
}

TEST_CASE(DeviceTensorsFixture, data_distinct_disjoint_and_inside_buffer) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    std::unique_ptr<DeviceTensors> dt = DeviceTensors::create(backend.get(), kSpecs);
    REQUIRE_NOT_NULL(dt.get());
    // Every tensor's buffer is the one buffer of the first; borrowed from dt.
    const ggml_backend_buffer_t buf = (*dt)[0]->buffer;
    REQUIRE_NOT_NULL(buf);

    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    for (size_t i = 0; i < dt->size(); ++i) {
        const ggml_tensor * t = (*dt)[i];
        REQUIRE_NOT_NULL(t->data);
        REQUIRE_NOT_NULL(t->buffer);
        CHECK_TRUE(t->buffer == buf);
        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(t->buffer);
        const uintptr_t end  = base + ggml_backend_buffer_get_size(t->buffer);
        const auto r = range_of(t);
        CHECK_TRUE(r.first >= base && r.second <= end);
        ranges.push_back(r);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        CHECK_TRUE(ranges[i - 1].first != ranges[i].first);
        CHECK_TRUE(ranges[i - 1].second <= ranges[i].first);
    }
}

TEST_CASE(DeviceTensorsFixture, tensors_hold_data) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    const std::array<DeviceTensorSpec, 2> specs = {{{GGML_TYPE_F32, 4, 2}, {GGML_TYPE_F32, 4, 2}}};
    std::unique_ptr<DeviceTensors> dt = DeviceTensors::create(backend.get(), specs);
    REQUIRE_NOT_NULL(dt.get());
    const std::vector<float> a = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<float> b = {-1, -2, -3, -4, -5, -6, -7, -8};
    ggml_backend_tensor_set((*dt)[0], a.data(), 0, sizeof(float) * a.size());
    ggml_backend_tensor_set((*dt)[1], b.data(), 0, sizeof(float) * b.size());
    std::vector<float> got(a.size());
    ggml_backend_tensor_get((*dt)[0], got.data(), 0, sizeof(float) * got.size());
    CHECK_TRUE(got == a);
    ggml_backend_tensor_get((*dt)[1], got.data(), 0, sizeof(float) * got.size());
    CHECK_TRUE(got == b);
}

TEST_CASE(DeviceTensorsFixture, empty_specs_give_null) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    const std::vector<DeviceTensorSpec> none;
    CHECK_NULL(DeviceTensors::create(backend.get(), none).get());
}
