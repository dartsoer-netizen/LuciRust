#include <luci/graph/tests/memory_log.h>
#include <luci/inkling2/engine.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using luci::Backend;
using luci::Error;
using luci::Result;
using luci::StateTensor;
using luci::Tensor;
using luci::inkling2::CacheSettings;
using luci::inkling2::Engine;
using luci::inkling2::Fit;
using luci::inkling2::KvStorage;
using luci::inkling2::KvType;
using luci::inkling2::Outputs;
using luci::inkling2::StepGraph;
using luci::inkling2::StepInput;
using luci::inkling2::StepResult;
using luci::inkling2::StepResultTensors;
using luci::inkling2::StreamTokens;
using luci::inkling2::TargetKey;
using luci::testing::MemoryEvent;
using luci::testing::MemoryLog;
using luci::testing::MemoryRecord;

using Device = luci::DeviceKind;

// The KV states of the synthetic model: one for every visit of a layer.
constexpr std::size_t kv_states = 48;
// All tensors of the KV storage, the rings of the verification included.
constexpr std::size_t cache_tensors = 192;

// Layer by layer the tiny model has no compute methods yet, so the graphs here
// are small ones over its real KV storage.
class Graphs {
public:
    // Writes its input into the conv state of state 0 and returns it.
    // Writes its input into the conv state of every state.
    static Result<StepGraph> writing(Backend & backend, const KvStorage & kv) {
        constexpr std::size_t capacity = 256;
        luci::Graph graph(capacity);
        const Tensor in = graph.input(kv.state(0).conv_state().shape());
                for (std::size_t index = 0; index < kv.states(); ++index) {
            graph.result(in.copy_to(graph.use(kv.state(index).conv_state())));
        }
        return compiled(backend, std::move(graph), in, {});
    }

    static Result<StepGraph> reading(Backend & backend, const KvStorage & kv) {
        const StateTensor state = kv.state(0).conv_state();
        constexpr std::size_t capacity = 16;
        luci::Graph graph(capacity);
        const Tensor in = graph.input(state.shape());
        const Tensor sum = graph.use(state).tensor().add(in);
        graph.result(sum);
        return compiled(backend, std::move(graph), in, {{StepResult::logits, sum}});
    }

private:
    static Result<StepGraph> compiled(Backend & backend, luci::Graph graph,
                                      const Tensor & in, StepResultTensors results) {
        auto made = backend.compile(std::move(graph));
        if (!made) {
            return made.error();
        }
        return StepGraph(std::move(*made), {{StepInput::ids, in}}, std::move(results));
    }
};

class EngineTest {
public:
    EngineTest(Device device, std::filesystem::path directory, std::filesystem::path fixtures)
        : device_(device), directory_(std::move(directory)), fixtures_(std::move(fixtures)) {}

    void holds_the_recorded_cache_tensors(luci::fixtures::Variant variant,
                                          const std::string & name) {
        auto engine = load(variant, name);
        if (!engine) {
            return;
        }
        std::map<std::string, std::string> made;
        for (const StateTensor & tensor : engine->kv().tensors()) {
            made.emplace(tensor.name(), described(tensor));
        }
        // decode_t1 has no ring; the verification has.
        const auto decode = recorded(fixtures_ / name / "decode_t1.txt");
        const auto verify = recorded(fixtures_ / name / "verify_t4.txt");
        constexpr std::size_t decode_cache_tensors = 144;
        check_.that(decode.size() == decode_cache_tensors && verify.size() == cache_tensors);
        for (const auto & leafs : {decode, verify}) {
            for (const auto & [leaf, description] : leafs) {
                check_.that(made.contains(leaf) && made[leaf] == description);
            }
        }
        check_.that(made.size() == cache_tensors && engine->kv().states() == kv_states);
    }

    void builds_one_graph_per_key() {
        auto engine = load(luci::fixtures::Variant::fused, "fused");
        if (!engine) {
            return;
        }
        const TargetKey key(StreamTokens(4), Outputs::last_token, luci::inkling2::NoTaps());
        check_.that(build(*engine, key) && build(*engine, key));
        check_.that(engine->graph_builds() == 1);
        const std::array others{
            TargetKey(StreamTokens(5), Outputs::last_token, luci::inkling2::NoTaps()),
            TargetKey(StreamTokens(4, 4), Outputs::last_token, luci::inkling2::NoTaps()),
            TargetKey(StreamTokens(4), Outputs::every_token, luci::inkling2::NoTaps()),
            TargetKey(StreamTokens(4), Outputs::last_token, luci::inkling2::TapPoints(5, 23, 41)),
            // As many streams and tokens in all, shared out in another way.
            TargetKey(StreamTokens(5, 3), Outputs::last_token, luci::inkling2::NoTaps()),
        };
        std::size_t builds = 1;
        for (const TargetKey & other : others) {
            check_.that(build(*engine, other) && engine->graph_builds() == ++builds);
            check_.that(build(*engine, other) && engine->graph_builds() == builds);
        }
        failed_build_is_not_kept(*engine);
    }

    void runs_two_conversations() {
        auto engine = load(luci::fixtures::Variant::fused, "fused");
        if (!engine) {
            return;
        }
        converse(*engine, 2);
        check_.that(engine->kv().states() == kv_states && conv_states_are(engine->kv(), 2));
        const std::size_t records = MemoryLog::records().size();
        const std::size_t builds = engine->graph_builds();
        engine->reset();
        check_.that(conv_states_are(engine->kv(), 0));
        constexpr float second_value = 5;
        converse(*engine, second_value);
        check_.that(conv_states_are(engine->kv(), second_value));
        check_.that(MemoryLog::records().size() == records);
        check_.that(engine->graph_builds() == builds && builds == 2);
    }

    // Graphs go first, then the KV storage, the weights and the device.
    void destroys_in_order() {
        std::size_t kv = 0;
        std::ptrdiff_t start = 0;
        {
            auto engine = load(luci::fixtures::Variant::fused, "fused");
            if (!engine) {
                return;
            }
            converse(*engine, 1);
            kv = engine->kv().memory();
            start = std::ssize(MemoryLog::records());
        }
        const std::vector<MemoryRecord> gone(MemoryLog::records().begin() + start,
                                             MemoryLog::records().end());
        const auto is_kv = [&](const MemoryRecord & record) {
            return record.event() == MemoryEvent::buffer_freed && record.bytes() == kv;
        };
        const auto storage = std::ranges::find_if(gone, is_kv);
        check_.that(storage != gone.end());
        if (storage == gone.end()) {
            return;
        }
        check_.that(std::ranges::count_if(gone, is_kv) == 1);
        check_.that(count(gone.begin(), storage, MemoryEvent::graph_allocator_freed) == 2);
        check_.that(count(storage, gone.end(), MemoryEvent::graph_allocator_freed) == 0);
        // Embedding, head and three sets and a bank per layer come after the KV.
        constexpr std::ptrdiff_t layers = 24;
        constexpr std::ptrdiff_t buffers_per_layer = 4;
        constexpr std::ptrdiff_t embedding_and_head = 2;
        check_.that(count(storage + 1, gone.end(), MemoryEvent::buffer_freed) >=
                    layers * buffers_per_layer + embedding_and_head);
        check_.that(!gone.empty() && gone.back().event() == MemoryEvent::device_closed);
        check_.that(count(gone.begin(), gone.end(), MemoryEvent::device_closed) == 1);
    }

    void refuses_what_does_not_fit() {
        auto backend = opened();
        const auto path = written(luci::fixtures::Variant::fused, "too_large");
        // 2^40 fits the signed type.
        constexpr auto tokens = static_cast<std::int64_t>(std::uint64_t{1} << 40U);
        const CacheSettings huge(512, KvType::q8_0, Fit::off, tokens);
        check_.that(static_cast<bool>(backend));
        if (!backend) {
            return;
        }
        const auto engine = Engine::load(std::move(*backend), path, huge);
        check_.that(!engine &&
                    engine.error().message().starts_with("the KV storage for max_ctx ") &&
                    engine.error().message().find(" bytes, free are ") != std::string::npos);
    }

    // For the GPU only: the load refuses the heads before it uploads weights.
    void refuses_heads_the_kernels_cannot_run() {
        using luci::fixtures::Change;
        constexpr std::uint32_t narrow_head_width = 64;
        constexpr std::uint32_t wrong_heads = 8;
        refuses({Change::set("attention.key_length", narrow_head_width)},
                "the key inkling2_loop.attention.key_length is 64: the GPU kernels take 128");
        refuses({Change::set("attention.head_count", wrong_heads)},
                "the key inkling2_loop.attention.head_count is 8: the GPU kernels take 3 times "
                "head_count_kv, 6");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void refuses(std::vector<luci::fixtures::Change> changes, const std::string & message) {
        const auto path = directory_ / "engine_heads.gguf";
        check_.that(static_cast<bool>(
            model(luci::fixtures::Variant::fused, std::move(changes)).write(path)));
        auto backend = opened();
        check_.that(static_cast<bool>(backend));
        if (!backend) {
            return;
        }
        const CacheSettings settings(512, KvType::q8_0, Fit::off, 2048);
        const auto engine = Engine::load(std::move(*backend), path, settings);
        check_.that(!engine && engine.error().message() == message);
    }

    static std::ptrdiff_t count(std::vector<MemoryRecord>::const_iterator from,
                                std::vector<MemoryRecord>::const_iterator to,
                                MemoryEvent event) {
        return std::count_if(from, to, [&](const MemoryRecord & record) {
            return record.event() == event;
        });
    }

    // The recorded model is too narrow for the GPU kernels, so a GPU loads
    // another one with its layers.
    luci::fixtures::Model model(luci::fixtures::Variant variant,
                                std::vector<luci::fixtures::Change> changes = {}) const {
        const auto heads = device_ == Device::gpu ? luci::fixtures::Heads::computable
                                                  : luci::fixtures::Heads::recorded;
        return luci::fixtures::Model(variant, luci::fixtures::FileData::zeros,
                                     luci::fixtures::Defect::none, heads, std::move(changes));
    }

    Result<Backend> opened() const {
        return device_ == Device::gpu ? Backend::gpu() : Backend::cpu();
    }

    std::filesystem::path written(luci::fixtures::Variant variant, const std::string & name) {
        const auto path = directory_ / ("engine_" + name + ".gguf");
        check_.that(static_cast<bool>(model(variant).write(path)));
        return path;
    }

    // The settings the graphs were recorded with.
    Result<Engine> load(luci::fixtures::Variant variant, const std::string & name) {
        auto backend = opened();
        if (!backend) {
            check_.that(false);
            return backend.error();
        }
        const CacheSettings settings(512, KvType::q8_0, Fit::off, 2048);
        auto engine = Engine::load(std::move(*backend), written(variant, name), settings);
        if (!engine) {
            std::cerr << engine.error().message() << '\n';
            check_.that(false);
        }
        return engine;
    }

    static std::string described(const StateTensor & tensor) {
        std::string text(tensor.type_name());
        char between = ' ';
        for (const std::int64_t size : tensor.shape().sizes()) {
            text += between + std::to_string(size);
            between = ',';
        }
        return text;
    }

    // The leafs "L<i> cache.<k|v|conv|conv_ring>.<state> <type> <shape>".
    static std::map<std::string, std::string> recorded(const std::filesystem::path & file) {
        std::ifstream lines(file);
        std::map<std::string, std::string> leafs;
        std::string line;
        while (std::getline(lines, line)) {
            std::istringstream words(line);
            std::string leaf;
            std::string name;
            std::string type;
            std::string shape;
            words >> leaf >> name >> type >> shape;
            if (leaf.starts_with('L') && name.starts_with("cache.") &&
                !name.starts_with("cache.dspark")) {
                leafs.emplace(name, type.append(" ").append(shape));
            }
        }
        return leafs;
    }

    bool build(Engine & engine, const TargetKey & key) {
        return static_cast<bool>(engine.with_graph(key, Graphs::reading, unused));
    }

    static Result<void> unused(StepGraph &) { return {}; }

    void failed_build_is_not_kept(Engine & engine) {
        const std::size_t builds = engine.graph_builds();
        const TargetKey key(StreamTokens(9), Outputs::last_token, luci::inkling2::NoTaps());
        const auto failing = [](Backend &, const KvStorage &) -> Result<StepGraph> {
            return Error("no graph");
        };
        check_.that(!engine.with_graph(key, failing, unused) &&
                    engine.graph_builds() == builds);
        check_.that(build(engine, key) && engine.graph_builds() == builds + 1);
    }

    static bool conv_states_are(const KvStorage & kv, float expected) {
        for (std::size_t index = 0; index < kv.states(); ++index) {
            const StateTensor state = kv.state(index).conv_state();
            const std::vector<std::byte> bytes = state.read(0, state.bytes());
            std::vector<float> values(bytes.size() / sizeof(float));
            std::memcpy(values.data(), bytes.data(), bytes.size());
            if (values != std::vector<float>(values.size(), expected)) {
                return false;
            }
        }
        return true;
    }

    // Reads the conv state, which must be zero, writes `value` into it with one
    // graph and reads it back with the other.
    void converse(Engine & engine, float value) {
        const TargetKey write(StreamTokens(1), Outputs::every_token, luci::inkling2::NoTaps());
        const TargetKey read(StreamTokens(1), Outputs::last_token, luci::inkling2::NoTaps());
        const Result<void> conversed =
            engine.with_graph(write, Graphs::writing, [&](StepGraph & writer) {
                return engine.with_graph(read, Graphs::reading,
                                         [&](StepGraph & reader) -> Result<void> {
                                             exchange(engine, writer, reader, value);
                                             return {};
                                         });
            });
        check_.that(static_cast<bool>(conversed));
    }

    void exchange(Engine & engine, StepGraph & writer, StepGraph & reader, float value) {
        const auto count = static_cast<std::size_t>(
            engine.kv().state(0).conv_state().shape().elements());
        const std::vector<float> ones(count, 1);
        const std::vector<float> values(count, value);
        check_.that(holds(reader, ones, 1));
        const std::array feeds{luci::Feed(writer.input(StepInput::ids), values)};
        check_.that(static_cast<bool>(writer.compute(feeds)));
        // Twice: HIP captures a graph on its second run.
        check_.that(holds(reader, ones, value + 1));
        check_.that(holds(reader, ones, value + 1));
    }

    static bool holds(StepGraph & reader, const std::vector<float> & ones, float expected) {
        const std::array feeds{luci::Feed(reader.input(StepInput::ids), ones)};
        const auto values = reader.compute(feeds);
        return values && std::get<std::vector<float>>(values->front()) ==
                             std::vector<float>(ones.size(), expected);
    }

    Device device_;
    std::filesystem::path directory_;
    std::filesystem::path fixtures_;
    luci::testing::Check check_;
};

}  // namespace

// usage: luci_engine_test directory fixtures [gpu]
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv,
                 luci::testing::Takes::folder_and_fixtures, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const Device device = arguments.device();
        // The exit code that CTest reads as a skip.
        constexpr int skipped = 77;
        if (device == Device::gpu && !Backend::gpu()) {
            return skipped;
        }
        EngineTest test(device, arguments.folder(), arguments.fixtures());
        if (device == Device::gpu) {
            test.refuses_heads_the_kernels_cannot_run();
        } else {
            // The recorded model, which only a CPU loads.
            test.holds_the_recorded_cache_tensors(luci::fixtures::Variant::fused, "fused");
            test.holds_the_recorded_cache_tensors(luci::fixtures::Variant::mixed, "mixed");
        }
        test.builds_one_graph_per_key();
        test.runs_two_conversations();
        test.destroys_in_order();
        test.refuses_what_does_not_fit();
        return test.exit_code();
    });
}
