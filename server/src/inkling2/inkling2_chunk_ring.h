// SPDX-License-Identifier: Apache-2.0
//
// The chunk rings of the Inkling2 wavefront prefills: three slots, each holding
// the device tensors one in-flight chunk carries from stage to stage.

#pragma once

#include "common/graph/device_tensors.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <memory>

namespace luce::common {

struct Inkling2Weights;

// How many of a slot's block and bank tensors the chunk's current pass has
// filled. A plain bundle: the wavefront reads and writes it between stages.
struct Inkling2ChunkCounts {
    int n_prelude_blocks = 0;
    int n_blocks         = 0;
    int n_bank           = 0;
};

// One slot of the target wavefront (inkling2_prefill_wavefront). Every tensor
// is F32 [n_embd, len]; they are created in this order: prelude_cur, cur,
// blocks[kBlocks], bank[kBank], taps[kTaps].
//
// Lifetime rule: destroy it before the backend it was created on.
class Inkling2TargetChunk {
    // Passkey: only create() reaches the public constructor.
    struct Key {
        explicit Key() = default;
    };

public:
    static constexpr int kBlocks = 4;
    static constexpr int kBank   = 2;
    static constexpr int kTaps   = 3;

    // Returns nullptr if the tensors cannot be allocated. backend is borrowed
    // for the call.
    static std::unique_ptr<Inkling2TargetChunk> create(ggml_backend_t backend, const Inkling2Weights & w, int len);

    Inkling2TargetChunk(Key, std::unique_ptr<DeviceTensors> tensors, int len);

    int len() const { return len_; }

    // Borrowed ggml handles: they live until this slot is destroyed.
    ggml_tensor * prelude_cur() const { return tensor(0); }
    ggml_tensor * cur() const { return tensor(1); }
    ggml_tensor * block(int i) const;
    ggml_tensor * bank(int i) const;
    ggml_tensor * tap(int i) const;

    Inkling2ChunkCounts &       counts() { return counts_; }
    const Inkling2ChunkCounts & counts() const { return counts_; }

private:
    ggml_tensor * tensor(size_t i) const { return (*tensors_)[i]; }

    std::unique_ptr<DeviceTensors> tensors_;
    int                            len_;
    Inkling2ChunkCounts            counts_;
};

// One slot of the 2DSD tree wavefront (inkling2_2dsd_prefill_wavefront). Every
// tensor is F32 [n_embd, len]; they are created in this order: prelude_cur,
// core_cur, bank_out, tap_l2, core_taps[kCoreTaps], blocks[n_block_tensors],
// bank[n_bank_tensors], where the two sizes follow from the weights' loop
// layout.
//
// Lifetime rule: destroy it before the backend it was created on.
class Inkling2TreeChunk {
    struct Key {
        explicit Key() = default;
    };

public:
    static constexpr int kCoreTaps = 3;

    // Returns nullptr if the tensors cannot be allocated. backend is borrowed
    // for the call.
    static std::unique_ptr<Inkling2TreeChunk> create(ggml_backend_t backend, const Inkling2Weights & w, int len);

    Inkling2TreeChunk(Key, std::unique_ptr<DeviceTensors> tensors, int len, int n_block_tensors, int n_bank_tensors);

    int len() const { return len_; }

    // Borrowed ggml handles: they live until this slot is destroyed.
    ggml_tensor * prelude_cur() const { return tensor(0); }
    ggml_tensor * core_cur() const { return tensor(1); }
    ggml_tensor * bank_out() const { return tensor(2); }
    ggml_tensor * tap_l2() const { return tensor(3); }
    ggml_tensor * core_tap(int i) const;
    ggml_tensor * block(int i) const;
    ggml_tensor * bank(int i) const;

    Inkling2ChunkCounts &       counts() { return counts_; }
    const Inkling2ChunkCounts & counts() const { return counts_; }

private:
    ggml_tensor * tensor(size_t i) const { return (*tensors_)[i]; }

    std::unique_ptr<DeviceTensors> tensors_;
    int                            len_;
    int                            n_block_tensors_;
    int                            n_bank_tensors_;
    Inkling2ChunkCounts            counts_;
};

// Three chunk slots of type Slot, each empty or holding one chunk's tensors.
// Slot provides create(backend, weights, len) and len().
//
// Lifetime rule: the backend and weights are borrowed and must outlive the ring.
template <class Slot>
class Inkling2ChunkRing {
public:
    static constexpr int kSlots = 3;

    Inkling2ChunkRing(ggml_backend_t backend, const Inkling2Weights & w) : backend_(backend), w_(w) {}

    // Makes slot hold tensors for a chunk of len tokens. Keeps the slot when it
    // already has that length; otherwise releases it first, then allocates.
    // Returns false (the slot left empty) if the allocation fails.
    bool ensure(int slot, int len) {
        std::unique_ptr<Slot> & s = slots_.at((size_t) slot);
        if (s && s->len() == len) return true;
        s.reset();
        s = Slot::create(backend_, w_, len);
        return s != nullptr;
    }

    // The slot's chunk; the slot must hold one (ensure() returned true).
    Slot & at(int slot) { return *held(slot); }
    const Slot & at(int slot) const { return *held(slot); }

    // Releases every slot.
    void clear() {
        for (std::unique_ptr<Slot> & s : slots_) s.reset();
    }

private:
    // The slot's holder, asserted non-empty.
    const std::unique_ptr<Slot> & held(int slot) const {
        const std::unique_ptr<Slot> & s = slots_.at((size_t) slot);
        GGML_ASSERT(s != nullptr);
        return s;
    }

    ggml_backend_t                            backend_; // borrowed: the caller keeps it alive
    const Inkling2Weights &                   w_;
    std::array<std::unique_ptr<Slot>, kSlots> slots_;
};

} // namespace luce::common
