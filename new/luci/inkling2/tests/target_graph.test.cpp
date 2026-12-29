#include <luci/inkling2/engine.h>
#include <luci/inkling2/step_values.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_graphs/scenario.h>
#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <variant>
#include <vector>

using luci::testing::Check;

namespace {

using luci::Backend;
using luci::Result;
using luci::inkling2::CacheSettings;
using luci::inkling2::Engine;
using luci::inkling2::Fit;
using luci::inkling2::KvType;
using luci::inkling2::NoTaps;
using luci::inkling2::StepValues;
using luci::inkling2::Outputs;
using luci::inkling2::StepGraph;
using luci::inkling2::StreamTokens;
using luci::inkling2::TapPoints;
using luci::inkling2::TargetKey;
using luci::fixtures::Variant;

using Device = luci::DeviceKind;

// The visits of the schedule whose inputs are taps (spec section 6.1).
constexpr std::size_t first_tap = 5;
constexpr std::size_t second_tap = 23;
constexpr std::size_t third_tap = 41;
// The token of a recorded decode, and how those of a recorded prompt are made.
constexpr std::int32_t decoded_token = 42;
constexpr std::int32_t prompt_step = 37;
constexpr std::int32_t prompt_start = 11;
constexpr std::int32_t vocabulary = 1024;
// The temperature of the recorded sampled request.
constexpr float temperature = 0.8f;
// The i32 words of the candidates of one token.
constexpr std::size_t candidate_words = 516;

constexpr int hash_digits = 16;

// What a scenario records beside the graph of the step.
enum class Extra { none, top_candidates };

// One recorded step of the target model: a prompt of `tokens` tokens at
// `position`. The single token of a decode is 42, and those of a prompt are
// those of the test that recorded them.
class Step {
public:
    Step(std::string name, std::int64_t tokens, std::int32_t position, Extra extra)
        : name_(std::move(name)), tokens_(tokens), position_(position), extra_(extra) {}

    const std::string & name() const { return name_; }
    Extra extra() const { return extra_; }
    std::int64_t tokens() const { return tokens_; }
    std::vector<std::int32_t> ids() const {
        if (tokens_ == 1) {
            return {decoded_token};
        }
        std::vector<std::int32_t> ids;
        ids.reserve(static_cast<std::size_t>(tokens_));
        for (std::int32_t i = 0; i < tokens_; ++i) {
            ids.push_back((i * prompt_step + prompt_start) % vocabulary);
        }
        return ids;
    }
    std::int32_t position() const { return position_; }
    TargetKey key() const {
        return TargetKey(StreamTokens(tokens_), Outputs::last_token, TapPoints(first_tap, second_tap, third_tap));
    }

private:
    std::string name_;
    std::int64_t tokens_;
    std::int32_t position_;
    Extra extra_;
};

// The target graphs of the decode and prefill scenarios.
class TargetGraphTest {
public:
    TargetGraphTest(Device device, const std::filesystem::path & directory,
                    const std::filesystem::path & fixtures)
        : device_(device), fixtures_(fixtures) {
        // The CPU and the GPU test run at the same time, each writes its own file.
        path_ = directory / (device == Device::gpu ? "target_graph_gpu.gguf"
                                                   : "target_graph.gguf");
    }

    // Every scenario of one variant, on one engine: graphs of equal keys are
    // one graph with other uploads.
    void matches(Variant variant, const std::vector<Step> & steps) {
        using luci::fixtures::FileData;
        using luci::fixtures::Heads;
        Engine engine = load(variant, FileData::zeros, Heads::recorded);
        const std::string folder = variant == Variant::fused ? "fused/" : "mixed/";
        for (const Step & step : steps) {
            matches(engine, folder + step.name(), step);
        }
    }

    // What the scenarios do not show: a graph is built once for each key, and
    // what is not built is an error.
    void builds_once() {
        Engine engine = load(Variant::fused, luci::fixtures::FileData::zeros,
                                     device_ == Device::gpu ? luci::fixtures::Heads::computable
                                                            : luci::fixtures::Heads::recorded);
        const TargetKey tapped = Step("", 1, 0, Extra::none).key();
        Check::succeeds(built(engine, tapped));
        Check::that(engine.graph_builds() == 1);
        Check::succeeds(built(engine, tapped));
        Check::that(engine.graph_builds() == 1);
        const TargetKey untapped(StreamTokens(1), Outputs::last_token, NoTaps());
        Check::succeeds(built(engine, untapped));
        Check::that(engine.graph_builds() == 2);
        const TargetKey moved(StreamTokens(1), Outputs::last_token, TapPoints(first_tap, second_tap, third_tap - 1));
        Check::succeeds(built(engine, moved));
        Check::that(engine.graph_builds() == 3);
        const TargetKey verify(StreamTokens(1), Outputs::every_token, NoTaps());
        const TargetKey empty(StreamTokens(0), Outputs::last_token, NoTaps());
        const TargetKey long_step(StreamTokens(4096), Outputs::last_token, NoTaps());
        Check::fails(built(engine, verify), "the graph of a verification is not built");
        // 1544: the tokens of the sliding ring beyond the window.
        Check::fails(built(engine, empty), "a step takes 1 to 1544 tokens, not 0");
        Check::fails(built(engine, long_step), "a step takes 1 to 1544 tokens, not 4096");
        Check::that(engine.graph_builds() == 3);
        const Result<void> refused =
            engine.with_target_graph(tapped, [&](StepGraph & graph) -> Result<void> {
                Check::fails(engine.with_top_candidates_graph(
                                 graph, 0.0f, [](StepGraph &) -> Result<void> { return {}; }),
                             "the temperature of the candidates must be above 0");
                return {};
            });
        Check::succeeds(refused);
    }

    // The recorded model is too narrow for the kernels, so another one with its
    // layers is computed. The first step prints the hash of the decode.
    void computes(Variant variant, const std::vector<Step> & steps) {
        Engine engine =
            load(variant, luci::fixtures::FileData::finite, luci::fixtures::Heads::computable);
        for (const Step & step : steps) {
            const Result<void> computed = engine.with_target_graph(
                step.key(), [&](StepGraph & graph) -> Result<void> {
                    stays(engine, graph, variant, step);
                    return {};
                });
            Check::succeeds(computed);
        }
    }

    // The graph of a schedule with the most passes fits the room taken for it,
    // with the kernels that take the most nodes. Beyond it ggml would abort.
    void builds_the_longest_schedule() {
        using luci::fixtures::Change;
        using luci::fixtures::FileData;
        using luci::fixtures::Heads;
        constexpr std::uint32_t most_passes = 64;
        Engine engine = load(Variant::mixed, FileData::zeros, Heads::recorded,
                                     {Change::set("loop.count", most_passes)});
        for (const std::int64_t tokens : {1, 512}) {
            const TargetKey key(StreamTokens(tokens), Outputs::last_token,
                                TapPoints(first_tap, second_tap, third_tap));
            Check::succeeds(built(engine, key));
        }
    }

    // No layer of a core of layers 1 and 2 starts a block, so a pass leaves no
    // blocks to the next one.
    void builds_a_core_without_blocks() {
        using luci::fixtures::Change;
        Engine engine =
            load(Variant::fused, luci::fixtures::FileData::zeros, luci::fixtures::Heads::recorded,
                 {Change::set("loop.start", 1), Change::set("loop.end", 3)});
        const TargetKey key(StreamTokens(1), Outputs::last_token, NoTaps());
        Check::succeeds(built(engine, key));
    }

private:
    Engine load(Variant variant, luci::fixtures::FileData data,
                        luci::fixtures::Heads heads,
                        std::vector<luci::fixtures::Change> changes = {}) {
        luci::fixtures::Model model(variant, data, luci::fixtures::Defect::none, heads,
                                    std::move(changes));
        Check::succeeds(model.write(path_));
        Backend backend =
            Check::value(device_ == Device::gpu ? Backend::gpu() : Backend::cpu());
        const CacheSettings settings(512, KvType::q8_0, Fit::off, 2048);
        return Check::value(Engine::load(std::move(backend), path_, settings));
    }

    // The CPU cannot compute the fused kernels, so nothing is computed here.
    void matches(Engine & engine, const std::string & name, const Step & step) {
        const auto scenario = Check::value(luci::fixtures::Scenario::read(fixtures_, name));
        Check::succeeds(engine.with_target_graph(step.key(), [&](StepGraph & graph) -> Result<void> {
            std::cout << "compares " << name << '\n';
            compares(engine, graph, step, scenario);
            return {};
        }));
    }

    void compares(Engine & engine, StepGraph & graph, const Step & step,
                  const luci::fixtures::Scenario & scenario) {
        const StepValues inputs(step.ids(), step.position());
        const auto feeds = inputs.feeds(graph);
        luci::Recorder recorder;
        const auto recording = Check::value(graph.record(feeds, recorder));
        Check::succeeds(scenario.matches_graph(0, recording.graph()));
        Check::succeeds(scenario.matches_uploads(0, recording.uploads()));
        if (step.extra() == Extra::top_candidates) {
            matches_candidates(engine, graph, scenario, recorder);
        }
    }

    void matches_candidates(Engine & engine, const StepGraph & step,
                            const luci::fixtures::Scenario & scenario,
                            luci::Recorder & recorder) {
        Check::succeeds(engine.with_top_candidates_graph(
            step, temperature, [&](StepGraph & graph) -> Result<void> {
                const auto recording = Check::value(graph.record({}, recorder));
                Check::succeeds(scenario.matches_graph(1, recording.graph()));
                return {};
            }));
    }

    // Builds the graph of `key`, or finds it, and does nothing with it.
    static Result<void> built(Engine & engine, const TargetKey & key) {
        return engine.with_target_graph(key,
                                        [](StepGraph &) -> Result<void> { return {}; });
    }

    // Three runs of one step, each as of a new conversation, give the same
    // finite results. HIP captures a graph on its second run. The hash is to
    // compare runs of the test.
    void stays(Engine & engine, StepGraph & graph, Variant variant, const Step & step) {
        const StepValues inputs(step.ids(), step.position());
        const auto feeds = inputs.feeds(graph);
        std::uint64_t first = 0;
        for (int run = 0; run < 3; ++run) {
            engine.reset();
            const auto values = Check::value(graph.compute(feeds));
            Check::that(values.size() == 3 && finite(values));
            first = run == 0 ? hash(values) : first;
            Check::that(hash(values) == first);
        }
        std::cout << (variant == Variant::fused ? "fused " : "mixed ") << step.name()
                  << ": hash of logits, greedy token and taps: " << std::hex << std::setw(hash_digits)
                  << std::setfill('0') << first << std::dec << '\n';
        if (step.extra() == Extra::top_candidates) {
            picks_candidates(engine, graph);
        }
    }

    // The candidates of the logits that the step left.
    void picks_candidates(Engine & engine, const StepGraph & step) {
        const auto values = Check::value(engine.with_top_candidates_graph(
            step, temperature, [](StepGraph & graph) { return graph.compute({}); }));
        const auto * words = std::get_if<std::vector<std::int32_t>>(&values.front());
        // A count of at least one comes first.
        Check::that(words && words->size() == candidate_words && words->front() > 0);
    }

    static bool finite(const std::vector<luci::Values> & all) {
        return std::ranges::all_of(all, [](const luci::Values & values) {
            const auto * reals = std::get_if<std::vector<float>>(&values);
            return !reals ||
                   std::ranges::all_of(*reals, [](float x) { return std::isfinite(x); });
        });
    }

    static std::uint64_t hash(const std::vector<luci::Values> & all) {
        // Byte-wise FNV-1a, to compare runs: any fixed start value serves.
        constexpr std::uint64_t hash_start = 1469598103934665603ULL;
        constexpr std::uint64_t fnv_prime = 1099511628211ULL;
        std::uint64_t value = hash_start;
        for (const luci::Values & values : all) {
            std::visit(
                [&](const auto & numbers) {
                    for (const std::byte byte : std::as_bytes(std::span(numbers))) {
                        value = (value ^ std::to_integer<std::uint64_t>(byte)) * fnv_prime;
                    }
                },
                values);
        }
        return value;
    }

    Device device_;
    std::filesystem::path path_;
    std::filesystem::path fixtures_;
};

// The steps of the recorded scenarios and of the runs that compute. A step has
// its name, tokens and position.
class Steps {
public:
    static Step decode() { return Step("decode_t1", one_token, cached, Extra::none); }
    static std::vector<Step> fused() {
        return {
            decode(),
            candidates(),
            prefill(),
            later_prefill(),
            Step("prefill_t4", few_tokens, cached, Extra::none),
            Step("prefill_t12", some_tokens, cached, Extra::none),
            Step("prefill_t24", more_tokens, cached, Extra::none)};
    }
    static std::vector<Step> mixed() { return {decode(), prefill(), later_prefill()}; }
    // Steps that compute write and read the cache from position 0. The decode
    // comes first, on the cache of zeros that its hash is of.
    static std::vector<Step> computed_fused() {
        return {
            decode(),
            candidates(),
            prefill(),
            Step("prefill_t4", few_tokens, empty_cache, Extra::none),
            Step("prefill_t12", some_tokens, empty_cache, Extra::none),
            Step("prefill_t24", more_tokens, empty_cache, Extra::none)};
    }
    static std::vector<Step> computed_mixed() { return {decode(), prefill()}; }

private:
    // The numbers that the names of the recorded scenarios say.
    static constexpr std::int64_t one_token = 1;
    static constexpr std::int64_t few_tokens = 4;
    static constexpr std::int64_t some_tokens = 12;
    static constexpr std::int64_t more_tokens = 24;
    static constexpr std::int64_t chunk_tokens = 512;
    static constexpr std::int32_t empty_cache = 0;
    // The position of a step after one chunk.
    static constexpr std::int32_t cached = 512;
    // A position that is no multiple of a chunk.
    static constexpr std::int32_t unaligned_position = 11;

    static Step candidates() {
        return Step("decode_t1_top_cands", one_token, cached, Extra::top_candidates);
    }
    static Step prefill() {
        return Step("prefill_t512_pos0", chunk_tokens, empty_cache, Extra::none);
    }
    static Step later_prefill() {
        return Step("prefill_t512_pos11", chunk_tokens, unaligned_position, Extra::none);
    }
};

}  // namespace

// Arguments: a directory for the model, the fixtures and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder_and_fixtures,
                      luci::testing::GpuWord::allowed);
    const bool gpu = start.device() == luci::DeviceKind::gpu;
    std::vector<luci::testing::Case<TargetGraphTest>> cases;
    // The recorded model is too narrow for the GPU kernels, only a CPU loads it.
    if (!gpu) {
        cases.emplace_back("matches_the_fused_scenarios", [](TargetGraphTest & test) {
            test.matches(Variant::fused, Steps::fused());
        });
        cases.emplace_back("matches_the_mixed_scenarios", [](TargetGraphTest & test) {
            test.matches(Variant::mixed, Steps::mixed());
        });
        cases.emplace_back("builds_the_longest_schedule",
                           &TargetGraphTest::builds_the_longest_schedule);
        cases.emplace_back("builds_a_core_without_blocks",
                           &TargetGraphTest::builds_a_core_without_blocks);
    }
    cases.emplace_back("builds_once", &TargetGraphTest::builds_once);
    if (gpu) {
        cases.emplace_back("computes_fused", [](TargetGraphTest & test) {
            test.computes(Variant::fused, Steps::computed_fused());
        });
        cases.emplace_back("computes_mixed", [](TargetGraphTest & test) {
            test.computes(Variant::mixed, Steps::computed_mixed());
        });
    }
    return start.run(
        [](const Start & arguments) {
            return TargetGraphTest(arguments.device(), arguments.folder(),
                                   arguments.fixtures());
        },
        std::move(cases));
}
