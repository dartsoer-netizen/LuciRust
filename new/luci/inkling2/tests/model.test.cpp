#include <luci/inkling2/model.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using luci::fixtures::Defect;
using luci::fixtures::FileData;
using luci::fixtures::Variant;
using luci::inkling2::Inkling2Model;
using luci::inkling2::QueryWeights;
using luci::inkling2::TapWeights;

// Of the synthetic model. Its loop runs the layers from core_start on.
constexpr std::size_t layers = 24;
constexpr int core_start = 6;
constexpr int core_layers = 12;

// The weight leafs of a fixture as "name type shape". The other leafs belong to
// caches, inputs and the DSpark drafter; their names are kept apart.
class Leafs {
public:
    explicit Leafs(const std::filesystem::path & fixture) {
        std::ifstream stream(fixture);
        std::string line;
        std::getline(stream, line);  // the header
        std::getline(stream, line);  // the graph
        while (std::getline(stream, line) && line.starts_with('L')) {
            add(line);
        }
    }

    const std::set<std::string> & weights() const { return weights_; }
    const std::set<std::string> & others() const { return others_; }

private:
    void add(const std::string & line) {
        std::istringstream words(line);
        std::string place, name, type, shape;
        words >> place >> name >> type >> shape;
        const bool other = name.starts_with("cache.") || name.starts_with("leaf_") ||
                           name.starts_with("dspark.");
        if (other) {
            others_.insert(name);
        } else {
            weights_.insert(name + " " + type + " " + shape);
        }
    }

    std::set<std::string> weights_;
    std::set<std::string> others_;
};

// The sources of every tensor that is not stored as in the file, by its name.
class Derived {
public:
    Derived() {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            add_layer("blk." + std::to_string(layer) + ".");
        }
        for (int core = 0; core < core_layers; ++core) {
            add_controllers("loop." + std::to_string(core) + ".",
                            "blk." + std::to_string(core_start + core) + ".loop_");
        }
    }

    // Empty if `name` is in the file.
    std::vector<std::string> sources(const std::string & name) const {
        const auto found = sources_.find(name);
        return found == sources_.end() ? std::vector<std::string>() : found->second;
    }

private:
    void add_layer(const std::string & block) {
        const std::vector<std::string> queries{
            block + "attn_q.weight", block + "attn_gate.weight", block + "attn_rel.weight",
            block + "attn_sink_proj.weight"};
        sources_[block + "wqgrs"] = queries;
        sources_[block + "wqkvgrs"] = queries;
        sources_[block + "wqkvgrs"].push_back(block + "attn_k.weight");
        sources_[block + "wqkvgrs"].push_back(block + "attn_v.weight");
        sources_[block + "wk_dyn"] = {block + "attn_k.weight", block + "attn_k_conv_proj.weight"};
        sources_[block + "wv_dyn"] = {block + "attn_v.weight", block + "attn_v_conv_proj.weight"};
        sources_[block + "attn_qkv_norm"] = {block + "attn_q_inp_norm.weight",
                                             block + "attn_k_inp_norm.weight",
                                             block + "attn_v_inp_norm.weight"};
        sources_[block + "ffn_gate_inp_q8"] = {block + "ffn_gate_inp.weight"};
    }

    void add_controllers(const std::string & loop, const std::string & prefix) {
        for (const char * input : {"q", "k", "v"}) {
            const std::string controller = prefix + input + "_ctrl_";
            sources_[loop + "ctrl_down_qkv"].push_back(controller + "down.weight");
            sources_[loop + "ctrl_gf_qkv"].push_back(controller + "gain.weight");
            sources_[loop + "ctrl_gf_qkv"].push_back(controller + "forget.weight");
        }
        sources_[loop + "ctrl_down_f16.ffn"] = {prefix + "ffn_ctrl_down.weight"};
        sources_[loop + "ctrl_gf.ffn"] = {prefix + "ffn_ctrl_gain.weight",
                                          prefix + "ffn_ctrl_forget.weight"};
    }

    std::map<std::string, std::vector<std::string>> sources_;
};

// Whether q8_0 blocks hold `values` up to their rounding.
class Q8 {
public:
    static bool holds(const std::vector<std::byte> & blocks, const std::vector<float> & values) {
        // A Q8_0 block is an f16 scale and one int8 for each of its 32 values.
        constexpr std::size_t block_values = 32;
        constexpr std::size_t block_bytes = 34;
        // A value is off by at most half a step of its block, plus some slack
        // for the arithmetic in float.
        constexpr float steps_off = 0.6f;
        constexpr float slack = 1e-6f;
        if (blocks.size() != values.size() / block_values * block_bytes) {
            return false;
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::uint16_t half = 0;
            const std::size_t block = i / block_values * block_bytes;
            std::memcpy(&half, &blocks.at(block), sizeof(half));
            const float scale = as_float(half);
            const auto step = static_cast<std::int8_t>(
                blocks.at(block + sizeof(half) + i % block_values));
            const float value = scale * static_cast<float>(step);
            if (std::abs(value - values.at(i)) > steps_off * std::abs(scale) + slack) {
                return false;
            }
        }
        return true;
    }

private:
    static float as_float(std::uint16_t half) {
        // IEEE half: a sign bit, five exponent bits and ten mantissa bits.
        constexpr std::uint32_t sign_bit = 0x8000U;
        const std::uint32_t bits = half;
        // Five and ten bits: both fit an int.
        const auto exponent = static_cast<int>((bits >> 10U) & 31U);
        const int mantissa = static_cast<int>(bits & 1023U) + (exponent == 0 ? 0 : 1024);
        const float value = std::ldexp(static_cast<float>(mantissa), std::max(exponent, 1) - 25);
        return (bits & sign_bit) != 0 ? -value : value;
    }
};

class ModelTest {
public:
    ModelTest(luci::Backend & backend, std::filesystem::path directory,
              std::filesystem::path fixtures)
        : backend_(backend), directory_(std::move(directory)), fixtures_(std::move(fixtures)) {}

    void loads_the_weights_of_the_fixture(Variant variant, const std::string & name) {
        auto model = load(written(variant, FileData::zeros, Defect::none));
        check_.that(static_cast<bool>(model));
        if (!model) {
            return;
        }
        const Leafs leafs(fixtures_ / name / "decode_t1.txt");
        std::set<std::string> loaded;
        for (const luci::StoredTensor & tensor : model->tensors()) {
            loaded.insert(described(tensor));
        }
        check_.that(loaded == leafs.weights() && loaded.size() == model->tensors().size());
        report(name, leafs, loaded);
        chooses_weights(*model, variant);
        constexpr std::size_t looped_visits = 48;
        check_.that(model->layers().size() == layers &&
                    model->schedule().visits().size() == looped_visits);
    }

    // Each loaded tensor against the bytes of its sources in the file.
    void derives_the_values(Variant variant) {
        const auto path = written(variant, FileData::pattern, Defect::none);
        auto model = load(path);
        auto file = luci::WeightFile::open(path);
        check_.that(model && file);
        if (!model || !file) {
            return;
        }
        for (const luci::StoredTensor & tensor : model->tensors()) {
            const bool right = holds_its_sources(*file, tensor);
            check_.that(right);
            if (!right) {
                std::cerr << "wrong values: " << tensor.name() << '\n';
                return;
            }
        }
    }

    void loads_a_model_without_a_loop() {
        auto model = load(written(Variant::fused, FileData::zeros, Defect::no_loop));
        check_.that(static_cast<bool>(model));
        if (!model) {
            return;
        }
        check_.that(model->schedule().visits().size() == layers);
        for (const luci::StoredTensor & tensor : model->tensors()) {
            check_.that(!tensor.name().starts_with("loop."));
        }
        // A sliding layer of the core needs no paths for loop messages.
        constexpr std::size_t sliding_core_layer = 6;
        constexpr std::size_t tensors_without_loop_paths = 8;
        const auto & sliding = luci::testing::Element::at(model->layers(), sliding_core_layer);
        check_.that(sliding.attention().tensors().size() == tensors_without_loop_paths);
    }

    void refuses_wrong_files() {
        refuses(Defect::no_window_pattern,
                "the key inkling2_loop.attention.sliding_window_pattern is missing");
        refuses(Defect::no_tensor, "the tensor output_res_query.weight is missing");
        refuses(Defect::wrong_shape, "the tensor output_norm.weight has a wrong shape");
        refuses(Defect::other_architecture,
                "not an Inkling2 file: its architecture is 'llama'");
        refuses(Defect::empty_core, "wrong loop: layers 6 to 6 of 24, 3 passes");
    }

    void refuses_broken_files() {
        const auto path = written(Variant::fused, FileData::zeros, Defect::none);
        std::filesystem::resize_file(path, std::filesystem::file_size(path) / 2);
        fails_with(load(path), "the file is truncated");
        // Too short for the header of a GGUF file.
        constexpr std::uintmax_t cut_header_bytes = 100;
        std::filesystem::resize_file(path, cut_header_bytes);
        fails_with(load(path), "cannot read the GGUF header");
        fails_with(load(directory_ / "none.gguf"), "cannot read the GGUF header");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    std::filesystem::path written(Variant variant, FileData data, Defect defect) {
        const auto path = directory_ / "model.gguf";
        luci::fixtures::Model model(variant, data, defect);
        check_.that(static_cast<bool>(model.write(path)));
        return path;
    }

    luci::Result<Inkling2Model> load(const std::filesystem::path & path) {
        return Inkling2Model::load(backend_, path);
    }

    static std::string described(const luci::StoredTensor & tensor) {
        const luci::Shape shape = tensor.shape();
        const auto sizes = shape.sizes();
        std::string text = std::string(tensor.name()) + " " + std::string(tensor.type_name()) +
                           " " + std::to_string(sizes.front());
        for (const std::int64_t size : std::span(sizes).subspan(1)) {
            text += "," + std::to_string(size);
        }
        return text;
    }

    void report(const std::string & name, const Leafs & leafs,
                const std::set<std::string> & loaded) {
        std::cout << name << ": " << loaded.size() << " weights compared, " << leafs.others().size()
                  << " other leafs not covered:";
        for (const std::string & other : leafs.others()) {
            std::cout << ' ' << other;
        }
        std::cout << '\n';
        for (const std::string & one : leafs.weights()) {
            if (!loaded.contains(one)) {
                std::cerr << "not loaded: " << one << '\n';
            }
        }
        for (const std::string & one : loaded) {
            if (!leafs.weights().contains(one)) {
                std::cerr << "not in the fixture: " << one << '\n';
            }
        }
    }

    // Layer 0 has a sliding window, layer 5 sees the whole context.
    void chooses_weights(const Inkling2Model & model, Variant variant) {
        const bool fused = variant == Variant::fused;
        const auto & sliding = model.layers().front().attention();
        constexpr std::size_t global_layer = 5;
        const auto & global =
            luci::testing::Element::at(model.layers(), global_layer).attention();
        check_.that(sliding.query_weights() ==
                    (fused ? QueryWeights::all_joined : QueryWeights::separate));
        check_.that(global.query_weights() ==
                    (fused ? QueryWeights::queries_joined : QueryWeights::separate));
        check_.that(sliding.tap_weights() == TapWeights::none);
        check_.that(global.tap_weights() ==
                    (fused ? TapWeights::joined : TapWeights::separate));
    }

    bool holds_its_sources(luci::WeightFile & file, const luci::StoredTensor & tensor) {
        const std::string name(tensor.name());
        std::vector<std::string> sources = derived_.sources(name);
        if (sources.empty()) {
            sources = {name};
        }
        std::vector<std::byte> bytes;
        for (const std::string & source : sources) {
            auto found = file.tensor(source);
            if (!found) {
                return false;
            }
            auto part = file.read(*found, 0, found->bytes());
            if (!part) {
                return false;
            }
            const auto read = std::as_bytes(std::span(*part));
            bytes.insert(bytes.end(), read.begin(), read.end());
        }
        const std::vector<std::byte> loaded = tensor.read(0, tensor.bytes());
        const bool quantized = tensor.type_name() == "q8_0" &&
                               (name.starts_with("loop.") || name.ends_with("_q8"));
        if (!quantized) {
            return loaded == bytes;
        }
        std::vector<float> values(bytes.size() / sizeof(float));
        std::memcpy(values.data(), bytes.data(), bytes.size());
        return Q8::holds(loaded, values);
    }

    void refuses(Defect defect, const std::string & message) {
        fails_with(load(written(Variant::fused, FileData::zeros, defect)), message);
    }

    void fails_with(const luci::Result<Inkling2Model> & model, const std::string & message) {
        check_.that(!model && model.error().message().starts_with(message));
        if (!model) {
            std::cout << "refused: " << model.error().message() << '\n';
        }
    }

    luci::Backend & backend_;  // owned by main
    std::filesystem::path directory_;
    std::filesystem::path fixtures_;
    Derived derived_;
    luci::testing::Check check_;
};

}  // namespace

// The arguments are a directory for written files and the fixture directory.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv,
                 luci::testing::Takes::folder_and_fixtures, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        auto backend = luci::Backend::cpu();
        if (!backend) {
            return 1;
        }
        ModelTest test(*backend, arguments.folder(), arguments.fixtures());
        test.loads_the_weights_of_the_fixture(Variant::fused, "fused");
        test.loads_the_weights_of_the_fixture(Variant::mixed, "mixed");
        test.derives_the_values(Variant::fused);
        test.derives_the_values(Variant::mixed);
        test.loads_a_model_without_a_loop();
        test.refuses_wrong_files();
        test.refuses_broken_files();
        return test.exit_code();
    });
}
