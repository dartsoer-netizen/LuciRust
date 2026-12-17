// SPDX-License-Identifier: Apache-2.0

#include "common/graph/device_tensors.h"

#include "ggml-alloc.h"

#include <utility>

namespace luce::common {

namespace {

ggml_context_ptr new_metadata_ctx(size_t n_tensors) {
    ggml_init_params params{};
    params.mem_size   = n_tensors * ggml_tensor_overhead();
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    return ggml_context_ptr(ggml_init(params));
}

} // namespace

std::unique_ptr<DeviceTensors> DeviceTensors::create(ggml_backend_t backend,
                                                     const std::vector<DeviceTensorSpec> & specs) {
    if (specs.empty()) return nullptr;
    ggml_context_ptr ctx = new_metadata_ctx(specs.size());
    if (!ctx) return nullptr;
    std::vector<ggml_tensor *> tensors;
    tensors.reserve(specs.size());
    for (const DeviceTensorSpec & s : specs) {
        tensors.push_back(ggml_new_tensor_2d(ctx.get(), s.type, s.ne0, s.ne1));
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) return nullptr;
    return std::unique_ptr<DeviceTensors>(
        new DeviceTensors(std::move(ctx), std::move(tensors), std::move(buf)));
}

DeviceTensors::DeviceTensors(ggml_context_ptr ctx, std::vector<ggml_tensor *> tensors,
                             ggml_backend_buffer_ptr buf)
    : ctx_(std::move(ctx)), tensors_(std::move(tensors)), buf_(std::move(buf)) {}

} // namespace luce::common
