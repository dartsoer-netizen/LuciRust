#pragma once

#include <tests/gguf_writer/file_writer.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

// The attention heads of the model.
enum class Heads {
    // Those behind the recorded graphs.
    recorded,
    // 6 query and 2 KV heads of 128: what the attention kernels can compute.
    computable,
};

// One key of the metadata written other than usual. A name has no architecture
// prefix, the tokenizer keys have their full name.
class Change {
public:
    // The key is left out.
    static Change omit(std::string name) { return Change(std::move(name), Kind::omit, 0); }
    // The key has `value`, also if the model does not usually write it.
    static Change set(std::string name, std::uint32_t value) {
        return Change(std::move(name), Kind::set, value);
    }

    const std::string & name() const { return name_; }
    bool omits() const { return kind_ == Kind::omit; }
    std::uint32_t value() const { return value_; }

private:
    enum class Kind { omit, set };
    Change(std::string name, Kind kind, std::uint32_t value)
        : name_(std::move(name)), kind_(kind), value_(value) {}

    std::string name_;
    Kind kind_;
    std::uint32_t value_;
};

// The tiny Inkling2 Mini target model behind the recorded graphs: the topology
// of the real model with narrow layers, by default with zero weights. The recorded graphs
// hold its shapes, so no number here may change on its own.
class Model {
public:
    explicit Model(Variant variant, FileData data = FileData::zeros,
                   Defect defect = Defect::none,
                   Heads heads = Heads::recorded, std::vector<Change> changes = {});

    Result<void> write(const std::filesystem::path & path) { return file_.write(path); }

private:
    void add_metadata();
    const Change * change_of(std::string_view name) const;
    // What a Change gives a key, or `usual`.
    int changed(std::string_view name, int usual) const;
    // Writes a metadata key, or what its Change says.
    void number(std::string_view name, std::uint32_t value);
    void real(std::string_view name, float value);
    // The keys that only a Change gives.
    void add_changed_keys();
    std::string key(std::string_view name) const;
    void add_window_pattern();
    void add_tensors();
    void add_layer(int layer);
    void add_attention(const std::string & prefix, int layer);
    void add_experts(const std::string & prefix);
    void add_loop_controllers(const std::string & prefix);

    Variant variant_;
    int heads_;
    int kv_heads_ = 2;
    int head_width_;
    Defect defect_;
    std::vector<Change> changes_;
    std::vector<std::string> written_;
    GgufFile file_;
};

}  // namespace luci::fixtures
