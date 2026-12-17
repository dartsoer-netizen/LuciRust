// SPDX-License-Identifier: Apache-2.0

#include "inkling2_chunk_ring.h"

#include "inkling2_internal.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace luce::common {

namespace {

// n tensors of F32 [n_embd, len].
std::unique_ptr<DeviceTensors> create_activations(ggml_backend_t backend, int64_t n_embd, int len, size_t n) {
    const std::vector<DeviceTensorSpec> specs(n, DeviceTensorSpec{ GGML_TYPE_F32, n_embd, len });
    return DeviceTensors::create(backend, specs);
}

} // namespace

std::unique_ptr<Inkling2TargetChunk> Inkling2TargetChunk::create(ggml_backend_t backend, const Inkling2Weights & w,
                                                                 int len) {
    std::unique_ptr<DeviceTensors> t = create_activations(backend, w.n_embd, len, 2 + kBlocks + kBank + kTaps);
    if (!t) return nullptr;
    return std::make_unique<Inkling2TargetChunk>(Key{}, std::move(t), len);
}

Inkling2TargetChunk::Inkling2TargetChunk(Key, std::unique_ptr<DeviceTensors> tensors, int len)
    : tensors_(std::move(tensors)), len_(len) {}

ggml_tensor * Inkling2TargetChunk::block(int i) const {
    GGML_ASSERT(i >= 0 && i < kBlocks);
    return tensor(2 + (size_t) i);
}

ggml_tensor * Inkling2TargetChunk::bank(int i) const {
    GGML_ASSERT(i >= 0 && i < kBank);
    return tensor(2 + kBlocks + (size_t) i);
}

ggml_tensor * Inkling2TargetChunk::tap(int i) const {
    GGML_ASSERT(i >= 0 && i < kTaps);
    return tensor(2 + kBlocks + kBank + (size_t) i);
}

std::unique_ptr<Inkling2TreeChunk> Inkling2TreeChunk::create(ggml_backend_t backend, const Inkling2Weights & w,
                                                             int len) {
    const int blk_div         = std::max(1, w.attn_res_block);
    const int n_block_tensors = (w.core_end / blk_div) + 2;
    const int n_bank_tensors  = ((w.core_end - w.core_start) / blk_div) + 2;
    std::unique_ptr<DeviceTensors> t =
        create_activations(backend, w.n_embd, len, (size_t) (4 + kCoreTaps + n_block_tensors + n_bank_tensors));
    if (!t) return nullptr;
    return std::make_unique<Inkling2TreeChunk>(Key{}, std::move(t), len, n_block_tensors, n_bank_tensors);
}

Inkling2TreeChunk::Inkling2TreeChunk(Key, std::unique_ptr<DeviceTensors> tensors, int len, int n_block_tensors,
                                     int n_bank_tensors)
    : tensors_(std::move(tensors)), len_(len), n_block_tensors_(n_block_tensors), n_bank_tensors_(n_bank_tensors) {}

ggml_tensor * Inkling2TreeChunk::core_tap(int i) const {
    GGML_ASSERT(i >= 0 && i < kCoreTaps);
    return tensor(4 + (size_t) i);
}

ggml_tensor * Inkling2TreeChunk::block(int i) const {
    GGML_ASSERT(i >= 0 && i < n_block_tensors_);
    return tensor(4 + kCoreTaps + (size_t) i);
}

ggml_tensor * Inkling2TreeChunk::bank(int i) const {
    GGML_ASSERT(i >= 0 && i < n_bank_tensors_);
    return tensor(4 + kCoreTaps + (size_t) n_block_tensors_ + (size_t) i);
}

} // namespace luce::common
