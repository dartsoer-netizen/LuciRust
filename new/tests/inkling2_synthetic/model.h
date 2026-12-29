#pragma once

#include <tests/inkling2_synthetic/file_writer.h>

#include <filesystem>
#include <string>

namespace luci::fixtures {

enum class Variant {
    // Q, gate, relative, sink, K, V and the convolution projections are all
    // q8_0, so their matrices can be joined.
    fused,
    // Gate, relative, sink and convolution projections have other types.
    mixed,
};

// What is wrong with the file, for tests of the loader.
enum class Defect {
    none,
    no_window_pattern,
    no_tensor,
    wrong_shape,
    other_architecture,
    empty_core,
    // Not wrong: an inkling2 file, which has one pass.
    no_loop,
    // Not wrong: no metadata key that has a default. Its tensors do not fit the
    // defaults, so it is only for reading the metadata.
    no_optional_keys,
};

// The attention heads of the model.
enum class Heads {
    // Those behind the recorded graphs.
    recorded,
    // 6 query and 2 KV heads of 128: what the attention kernels can compute.
    computable,
};

// The tiny Inkling2 Mini target model behind the recorded graphs: the topology
// of the real model with narrow layers, by default with zero weights. The recorded graphs
// hold its shapes, so no number here may change on its own.
class Model {
public:
    explicit Model(Variant variant, FileData data = FileData::zeros,
                   Defect defect = Defect::none,
                   Heads heads = Heads::recorded);

    Result<void> write(const std::filesystem::path & path) { return file_.write(path); }

private:
    void add_metadata();
    void add_window_pattern();
    void add_tensors();
    void add_layer(int layer);
    void add_attention(const std::string & prefix, int layer);
    void add_experts(const std::string & prefix);
    void add_loop_controllers(const std::string & prefix);

    Variant variant_;
    int heads_;
    int kv_heads_;
    int head_width_;
    Defect defect_;
    GgufFile file_;
};

}  // namespace luci::fixtures
