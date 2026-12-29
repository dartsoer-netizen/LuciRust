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
};

// The tiny Inkling2 Mini target model behind the recorded graphs: the topology
// of the real model with narrow layers, by default with zero weights. The recorded graphs
// hold its shapes, so no number here may change on its own.
class Model {
public:
    explicit Model(Variant variant, FileData data = FileData::zeros,
                   Defect defect = Defect::none);

    Result<void> write(const std::filesystem::path & path) { return file_.write(path); }

private:
    void add_metadata();
    void add_tensors();
    void add_layer(int layer);
    void add_attention(const std::string & prefix, int layer);
    void add_experts(const std::string & prefix);
    void add_loop_controllers(const std::string & prefix);

    Variant variant_;
    Defect defect_;
    GgufFile file_;
};

}  // namespace luci::fixtures
