#pragma once

#include <tests/inkling2_synthetic/gguf_file.h>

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

// The tiny Inkling2 Mini target model behind the recorded graphs: the topology
// of the real model with narrow layers and zero weights. The recorded graphs
// hold its shapes, so no number here may change on its own.
class Model {
public:
    explicit Model(Variant variant);

    bool write(const std::filesystem::path & path) { return file_.write(path); }
    const Error & error() const { return file_.error(); }

private:
    void add_metadata();
    void add_tensors();
    void add_layer(int layer);
    void add_attention(const std::string & prefix, int layer);
    void add_experts(const std::string & prefix);
    void add_loop_controllers(const std::string & prefix);

    Variant variant_;
    GgufFile file_;
};

}  // namespace luci::fixtures
