#include <luci/inkling2/loaded_model.h>
#include <luci/inkling2/step_values.h>
#include <luci/inkling2/wavefront_graphs.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_graphs/scenario.h>
#include <tests/inkling2_synthetic/model.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using luci::testing::Check;

namespace {

using luci::Backend;
using luci::Result;
using luci::inkling2::CacheSettings;
using luci::inkling2::ChunkBuffers;
using luci::inkling2::ChunkPlace;
using luci::inkling2::Fit;
using luci::inkling2::FirstLayersGraph;
using luci::inkling2::KvType;
using luci::inkling2::LastLayersGraph;
using luci::inkling2::LoadedModel;
using luci::inkling2::StepGraph;
using luci::inkling2::StepValues;
using luci::inkling2::TapPoints;
using luci::inkling2::WavefrontChunk;
using luci::inkling2::WavefrontLayout;
using luci::fixtures::Variant;

// The visits of the schedule whose inputs are taps (spec section 6.1).
constexpr std::size_t first_tap = 5;
constexpr std::size_t second_tap = 23;
constexpr std::size_t third_tap = 41;
// How the tokens of a recorded prompt are made.
constexpr std::int32_t prompt_step = 37;
constexpr std::int32_t prompt_start = 11;
constexpr std::int32_t vocabulary = 1024;
// The tokens of a chunk of the recorded prompts, and of the short last chunk of
// one of them.
constexpr std::int64_t chunk_tokens = 64;
constexpr std::int64_t tail_tokens = 20;

enum class Tap { first, second, third };

// Where a graph is in a recording: its number and the uploads before it.
class Recorded {
public:
    constexpr Recorded(int graph, int uploads) : graph_(graph), uploads_(uploads) {}

    int graph() const { return graph_; }
    luci::Recorder recorder() const { return luci::Recorder(graph_, uploads_); }

private:
    int graph_;
    int uploads_;
};

// The leafs of a chunk that the recording names in the core graphs, which are
// not compared here: the numbers in the names of the second and third tap and of
// the first block of a pass. The next block has the next number.
class NamedByCore {
public:
    constexpr NamedByCore(int second_tap_leaf, int third_tap_leaf, int block_leaf)
        : second_(second_tap_leaf), third_(third_tap_leaf), block_(block_leaf) {}

    // Names the buffers as the core graphs would have, before the graph of the
    // last layers is expanded.
    void name(const ChunkBuffers & buffers, std::size_t first_pass_block) const {
        // One handle for each named buffer.
        constexpr std::size_t naming_capacity = 16;
        luci::Graph graph(naming_capacity, luci::KernelsOn::gpu_only);
        name(graph, buffers.taps().at(static_cast<std::size_t>(Tap::second)), second_);
        name(graph, buffers.taps().at(static_cast<std::size_t>(Tap::third)), third_);
        name(graph, buffers.blocks().at(first_pass_block), block_);
        name(graph, buffers.blocks().at(first_pass_block + 1), block_ + 1);
    }

private:
    static void name(luci::Graph & graph, const luci::PersistentTensor & buffer, int leaf) {
        graph.use(buffer).tensor().named("leaf_" + std::to_string(leaf));
    }

    int second_;
    int third_;
    int block_;
};

// The graphs of one chunk in a recorded wavefront, the same in both variants,
// and the names that differ between them.
class RecordedChunk {
public:
    constexpr RecordedChunk(Recorded first_layers, Recorded last_layers, NamedByCore fused,
                            NamedByCore mixed)
        : first_layers_(first_layers), last_layers_(last_layers), fused_(fused), mixed_(mixed) {}

    const Recorded & first_layers() const { return first_layers_; }
    const Recorded & last_layers() const { return last_layers_; }
    const NamedByCore & named(Variant variant) const {
        return variant == Variant::fused ? fused_ : mixed_;
    }

private:
    Recorded first_layers_;
    Recorded last_layers_;
    NamedByCore fused_;
    NamedByCore mixed_;
};

constexpr std::array two_streams{
    RecordedChunk({0, 0}, {5, 16}, {370, 374, 372}, {410, 414, 412}),
    RecordedChunk({2, 5}, {8, 23}, {375, 332, 330}, {415, 372, 370})};

constexpr std::array three_streams{
    RecordedChunk({0, 0}, {6, 21}, {370, 414, 412}, {410, 454, 452}),
    RecordedChunk({2, 5}, {9, 30}, {415, 374, 372}, {455, 414, 412}),
    RecordedChunk({4, 12}, {12, 37}, {375, 332, 330}, {415, 372, 370})};

constexpr std::array six_streams{
    RecordedChunk({0, 0}, {6, 21}, {370, 414, 412}, {410, 454, 452}),
    RecordedChunk({2, 5}, {10, 35}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({4, 12}, {14, 49}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({8, 26}, {18, 63}, {370, 414, 412}, {410, 454, 452}),
    RecordedChunk({12, 40}, {21, 72}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({16, 54}, {24, 79}, {415, 414, 412}, {455, 454, 452})};

constexpr std::array short_tail{
    RecordedChunk({0, 0}, {6, 21}, {370, 414, 412}, {410, 454, 452}),
    RecordedChunk({2, 5}, {10, 35}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({4, 12}, {14, 49}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({8, 26}, {18, 63}, {370, 414, 412}, {410, 454, 452}),
    RecordedChunk({12, 40}, {21, 72}, {415, 414, 412}, {455, 454, 452}),
    RecordedChunk({16, 54}, {24, 79}, {375, 332, 330}, {415, 372, 370})};

// A recorded wavefront: its chunks, all full but maybe the last.
class Wavefront {
public:
    constexpr Wavefront(std::string_view name, std::span<const RecordedChunk> chunks,
                        std::int64_t last_tokens)
        : name_(name), chunks_(chunks), last_tokens_(last_tokens) {}

    std::string name(Variant variant) const {
        return (variant == Variant::fused ? "fused/" : "mixed/") + std::string(name_);
    }
    std::span<const RecordedChunk> chunks() const { return chunks_; }
    std::int64_t tokens(std::size_t chunk) const {
        return chunk + 1 == chunks_.size() ? last_tokens_ : chunk_tokens;
    }
    ChunkPlace place(std::size_t chunk) const {
        return chunk + 1 == chunks_.size() ? ChunkPlace::last : ChunkPlace::earlier;
    }
    // The ids of the tokens of `chunk`.
    std::vector<std::int32_t> ids(std::size_t chunk) const {
        std::vector<std::int32_t> ids;
        const auto first = static_cast<std::int32_t>(position(chunk));
        for (std::int32_t i = first; i < first + tokens(chunk); ++i) {
            ids.push_back((i * prompt_step + prompt_start) % vocabulary);
        }
        return ids;
    }
    static std::int32_t position(std::size_t chunk) {
        return static_cast<std::int32_t>(chunk * chunk_tokens);
    }

private:
    std::string_view name_;                  // a literal
    std::span<const RecordedChunk> chunks_;  // of an array above
    std::int64_t last_tokens_;
};

constexpr std::array wavefronts{
    Wavefront("wavefront_2streams", two_streams, chunk_tokens),
    Wavefront("wavefront_3streams", three_streams, chunk_tokens),
    Wavefront("wavefront_6streams", six_streams, chunk_tokens),
    Wavefront("wavefront_short_tail", short_tail, tail_tokens)};

// A synthetic model on the CPU, with its KV storage.
class Loaded {
public:
    Loaded(const std::filesystem::path & path, Variant variant,
           luci::fixtures::Defect defect = luci::fixtures::Defect::none,
           std::vector<luci::fixtures::Change> changes = {})
        : backend_(Check::value(Backend::cpu())),
          model_(load(backend_, path, variant, defect, std::move(changes))) {}

    Backend & backend() { return backend_; }
    const LoadedModel & model() const { return model_; }
    ChunkBuffers buffers(std::int64_t tokens) {
        return Check::value(ChunkBuffers::create(backend_, model_.model(), tokens));
    }

private:
    static LoadedModel load(Backend & backend, const std::filesystem::path & path,
                            Variant variant, luci::fixtures::Defect defect,
                            std::vector<luci::fixtures::Change> changes) {
        luci::fixtures::Model model(variant, luci::fixtures::FileData::zeros, defect,
                                          luci::fixtures::Heads::recorded, std::move(changes));
        Check::succeeds(model.write(path));
        // The most tokens of one prefill chunk, and of the whole sequence.
        constexpr std::int64_t max_chunk_tokens = 512;
        constexpr std::int64_t max_ctx_tokens = 2048;
        const CacheSettings settings(max_chunk_tokens, KvType::q8_0, Fit::off, max_ctx_tokens);
        return Check::value(LoadedModel::load(backend, path, settings));
    }

    Backend backend_;
    LoadedModel model_;
};

// The graphs of the first and the last layers of the recorded wavefronts.
class WavefrontGraphsTest {
public:
    WavefrontGraphsTest(const std::filesystem::path & directory,
                        std::filesystem::path fixtures)
        : path_(directory / "wavefront_graphs.gguf"), fixtures_(std::move(fixtures)) {}

    void matches(Variant variant) {
        Loaded loaded(path_, variant);
        for (const Wavefront & wavefront : wavefronts) {
            const auto scenario =
                Check::value(luci::fixtures::Scenario::read(fixtures_, wavefront.name(variant)));
            std::cout << "compares " << wavefront.name(variant) << '\n';
            for (std::size_t chunk = 0; chunk < wavefront.chunks().size(); ++chunk) {
                matches(loaded, variant, scenario, wavefront, chunk);
            }
        }
    }

    // The comparison sees a graph that is not the recorded one: a first tap one
    // visit early, and logits where the chunk is not the last.
    void reports_a_wrong_graph() {
        Loaded loaded(path_, Variant::fused);
        const Wavefront & wavefront = wavefronts.front();
        const auto scenario = Check::value(
            luci::fixtures::Scenario::read(fixtures_, wavefront.name(Variant::fused)));
        const RecordedChunk & chunk = wavefront.chunks().front();
        const ChunkBuffers buffers = loaded.buffers(chunk_tokens);
        const TapPoints early(first_tap - 1, second_tap, third_tap);
        const WavefrontChunk wrong(loaded.model().model(), loaded.model().kv(), early, buffers);
        const StepValues values(wavefront.ids(0), 0);
        StepGraph first = Check::value(FirstLayersGraph(wrong).build(loaded.backend()));
        luci::Recorder first_recorder = chunk.first_layers().recorder();
        const auto first_run =
            Check::value(first.record(values.feeds(first), first_recorder));
        Check::fails(scenario.matches_graph(chunk.first_layers().graph(), first_run.graph()),
                     "fused/wavefront_2streams: graph 0 at N170\n"
                     "  expected: N170 CPY p=- f32 ne=128,64,1,1 nb=4,512,32768,32768 offs=0 "
                     "vs=L129 src=N133,L129\n"
                     "  actual:   N170 CPY p=- f32 ne=128,64,1,1 nb=4,512,32768,32768 offs=0 "
                     "vs=L129 src=N107,L129");

        chunk.named(Variant::fused).name(buffers, first_blocks(loaded));
        StepGraph last = Check::value(
            LastLayersGraph(wrong, ChunkPlace::last).build(loaded.backend()));
        luci::Recorder last_recorder = chunk.last_layers().recorder();
        const auto last_run =
            Check::value(last.record(values.cache_feeds(last), last_recorder));
        Check::fails(scenario.matches_graph(chunk.last_layers().graph(), last_run.graph()),
                     "fused/wavefront_2streams: graph 5 at N0\n"
                     "  expected: N0 RESHAPE p=- f32 ne=128,1,64,1 nb=4,512,512,32768 offs=0 "
                     "vs=L0 src=L0\n"
                     "  actual:   L133 output.weight q8_0 128,1088,1,1");
    }

    void rejects_what_it_cannot_build() {
        using luci::fixtures::Change;
        using luci::fixtures::Defect;
        Loaded loaded(path_, Variant::fused);
        const auto & model = loaded.model().model();
        Check::fails(ChunkBuffers::create(loaded.backend(), model, 0),
                     "a chunk has at least 1 token, not 0");
        const TapPoints taps(first_tap, second_tap, third_tap);
        // 1544: the tokens of the sliding ring beyond the window.
        constexpr std::int64_t too_many_tokens = 1545;
        rejects(loaded, taps, loaded.buffers(too_many_tokens),
                "a step takes 1 to 1544 tokens, not 1545");
        const ChunkBuffers buffers = loaded.buffers(chunk_tokens);
        const std::string_view late =
            "the tap visits of a wavefront must ascend and be before the last layers";
        // The first visit of the last layers.
        constexpr std::size_t first_late_visit = 42;
        rejects(loaded, TapPoints(first_tap, second_tap, first_late_visit), buffers, late);
        rejects(loaded, TapPoints(second_tap, first_tap, third_tap), buffers, late);

        // A core of layers 1 and 2 starts no block, so its chunks hold less.
        Loaded short_core(path_, Variant::fused, Defect::none,
                          {Change::set("loop.start", 1), Change::set("loop.end", 3)});
        rejects(loaded, taps, short_core.buffers(chunk_tokens),
                "the buffers of the chunk are not those of this model");

        Loaded unlooped(path_, Variant::fused, Defect::no_loop);
        const std::string_view no_loop = "a model without a loop has no wavefront";
        Check::fails(
            ChunkBuffers::create(unlooped.backend(), unlooped.model().model(), chunk_tokens),
            no_loop);
        rejects(unlooped, taps, buffers, no_loop);
    }

private:
    static std::size_t first_blocks(const Loaded & loaded) {
        return Check::value(WavefrontLayout::of(loaded.model().model())).first_blocks();
    }

    // Both graphs refuse the chunk with `error`.
    static void rejects(Loaded & loaded, const TapPoints & taps, const ChunkBuffers & buffers,
                        std::string_view error) {
        const WavefrontChunk chunk(loaded.model().model(), loaded.model().kv(), taps, buffers);
        Check::fails(FirstLayersGraph(chunk).build(loaded.backend()), error);
        Check::fails(LastLayersGraph(chunk, ChunkPlace::last).build(loaded.backend()), error);
    }

    // The two graphs of one chunk, on the same buffers as in a run.
    static void matches(Loaded & loaded, Variant variant,
                        const luci::fixtures::Scenario & scenario, const Wavefront & wavefront,
                        std::size_t number) {
        const RecordedChunk & recorded = wavefront.chunks().subspan(number, 1).front();
        const ChunkBuffers buffers = loaded.buffers(wavefront.tokens(number));
        const TapPoints taps(first_tap, second_tap, third_tap);
        const WavefrontChunk chunk(loaded.model().model(), loaded.model().kv(), taps, buffers);
        const StepValues values(wavefront.ids(number), Wavefront::position(number));

        StepGraph first = Check::value(FirstLayersGraph(chunk).build(loaded.backend()));
        matches(scenario, recorded.first_layers(), first, values.feeds(first));

        recorded.named(variant).name(buffers, first_blocks(loaded));
        StepGraph last = Check::value(
            LastLayersGraph(chunk, wavefront.place(number)).build(loaded.backend()));
        matches(scenario, recorded.last_layers(), last, values.cache_feeds(last));
    }

    static void matches(const luci::fixtures::Scenario & scenario, const Recorded & recorded,
                        StepGraph & graph, std::span<const luci::Feed> feeds) {
        luci::Recorder recorder = recorded.recorder();
        const auto recording = Check::value(graph.record(feeds, recorder));
        Check::succeeds(scenario.matches_graph(recorded.graph(), recording.graph()));
        Check::succeeds(scenario.matches_uploads(recorded.graph(), recording.uploads()));
    }

    std::filesystem::path path_;
    std::filesystem::path fixtures_;
};

}  // namespace

// Arguments: a directory for the model and the fixtures. The recorded model is
// too narrow for the GPU kernels, only a CPU loads it.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder_and_fixtures,
                      luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) {
            return WavefrontGraphsTest(arguments.folder(), arguments.fixtures());
        },
        {{"matches_the_fused_scenarios",
          [](WavefrontGraphsTest & test) { test.matches(Variant::fused); }},
         {"matches_the_mixed_scenarios",
          [](WavefrontGraphsTest & test) { test.matches(Variant::mixed); }},
         {"reports_a_wrong_graph", &WavefrontGraphsTest::reports_a_wrong_graph},
         {"rejects_what_it_cannot_build", &WavefrontGraphsTest::rejects_what_it_cannot_build}});
}
