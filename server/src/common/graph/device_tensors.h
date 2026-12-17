// SPDX-License-Identifier: Apache-2.0
//
// DeviceTensors: a fixed set of 2-D tensors that live outside any graph, held
// in one metadata context and backed by one backend buffer.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace luce::common {

// One tensor of a DeviceTensors: [ne0, ne1] of type.
struct DeviceTensorSpec {
    ggml_type type;
    int64_t   ne0;
    int64_t   ne1;
};

// Tensor i has the shape and type of specs[i]. The destructor releases the
// buffer, then the context.
//
// Lifetime rule: destroy it before the backend it was created on.
class DeviceTensors {
    // Passkey: only create() can make one, so only create() reaches the
    // public constructor (which std::make_unique needs).
    struct Key {
        explicit Key() = default;
    };

public:
    // Returns nullptr if specs is empty or the context or buffer cannot be
    // created. backend is borrowed for the call; the caller keeps it alive
    // for the object's lifetime.
    static std::unique_ptr<DeviceTensors> create(ggml_backend_t backend,
                                                 std::span<const DeviceTensorSpec> specs);

    // Reachable only through create(). Takes ownership of ctx and buf; tensors
    // are ctx's, in spec order, allocated in buf.
    DeviceTensors(Key, ggml_context_ptr ctx, std::vector<ggml_tensor *> tensors, ggml_backend_buffer_ptr buf);

    DeviceTensors(const DeviceTensors &) = delete;
    DeviceTensors & operator=(const DeviceTensors &) = delete;
    DeviceTensors(DeviceTensors &&) = delete;
    DeviceTensors & operator=(DeviceTensors &&) = delete;

    size_t size() const { return tensors_.size(); }
    // Tensor i, 0 <= i < size(). Borrowed: it lives until this DeviceTensors
    // is destroyed.
    ggml_tensor * operator[](size_t i) const { return tensors_[i]; }

private:
    // Declaration order is release order reversed: buf_ goes before ctx_.
    ggml_context_ptr           ctx_;
    // Borrowed ggml handles: ctx_ owns their metadata, buf_ their data.
    std::vector<ggml_tensor *> tensors_;
    ggml_backend_buffer_ptr    buf_;
};

} // namespace luce::common
