// SPDX-License-Identifier: Apache-2.0
//
// Writers for synthetic model files in graph fingerprint tests: GGUF,
// safetensors and a minimal PyTorch .pt. Every tensor is zero-filled: a
// fingerprint test loads the files and records graphs, it never computes.

#pragma once

#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace luce_test {

// A GGUF file built in memory: metadata through meta(), tensors through add().
class GgufWriter {
public:
    // `tensor_bytes` bounds the total size of the added tensors.
    explicit GgufWriter(size_t tensor_bytes = (size_t) 64 << 20);

    // For gguf_set_val_* / gguf_set_arr_*; owned by the writer.
    gguf_context * meta() { return gguf_.get(); }

    // Adds a zero-filled tensor of 1 to 3 dimensions (ggml order: ne0 is the
    // row length). Trailing dimensions of 1 give the lower-rank tensor.
    void add(const std::string & name, ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1);

    bool write(const std::string & path, std::string & error) const;

private:
    ggml_context_ptr ctx_;
    gguf_context_ptr gguf_;
};

// A safetensors file of zero-filled tensors. Shapes are PyTorch order
// ([out, in]); dtypes "BF16", "F16" (2 bytes) or "F32" (4 bytes). Tensors are
// written sorted by name, like safetensors itself.
class SafetensorsWriter {
public:
    void add(const std::string & name, std::vector<int64_t> shape, const char * dtype = "BF16");

    bool write(const std::string & path, std::string & error) const;

private:
    struct Entry {
        std::string          dtype;
        std::vector<int64_t> shape;
    };
    std::map<std::string, Entry> entries_;
};

// Writes an uncompressed PyTorch ZIP holding one zero F32 tensor of `n`
// elements, as torch.save writes it (archive/data.pkl, archive/data/0,
// archive/version).
bool write_torch_f32_vector_pt(const std::string & path, int n, std::string & error);

} // namespace luce_test
