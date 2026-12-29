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
        Result<Engine> engine = load(variant, FileData::zeros, Heads::recorded);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const std::string folder = variant == Variant::fused ? "fused/" : "mixed/";
        for (const Step & step : steps) {
            matches(*engine, folder + step.name(), step);
        }
    }

    // What the scenarios do not show: a graph is built once for each key, and
    // what is not built is an error.
    void builds_once() {
        Result<Engine> engine = load(Variant::fused, luci::fixtures::FileData::zeros,
                                     device_ == Device::gpu ? luci::fixtures::Heads::computable
                                                            : luci::fixtures::Heads::recorded);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const TargetKey tapped = Step("", 1, 0, Extra::none).key();
        check_.that(built(*engine, tapped) && engine->graph_builds() == 1);
        check_.that(built(*engine, tapped) && engine->graph_builds() == 1);
        const TargetKey untapped(StreamTokens(1), Outputs::last_token, NoTaps());
        check_.that(built(*engine, untapped) && engine->graph_builds() == 2);
        const TargetKey moved(StreamTokens(1), Outputs::last_token, TapPoints(first_tap, second_tap, third_tap - 1));
        check_.that(built(*engine, moved) && engine->graph_builds() == 3);
        const TargetKey verify(StreamTokens(1), Outputs::every_token, NoTaps());
        const TargetKey empty(StreamTokens(0), Outputs::last_token, NoTaps());
        const TargetKey long_step(StreamTokens(4096), Outputs::last_token, NoTaps());
        check_.that(!built(*engine, verify) && !built(*engine, empty) &&
                    !built(*engine, long_step));
        check_.that(engine->graph_builds() == 3);
        const Result<void> refused =
            engine->with_target_graph(tapped, [&](StepGraph & graph) -> Result<void> {
                check_.that(!engine->with_top_candidates_graph(
                    graph, 0.0f, [](StepGraph &) -> Result<void> { return {}; }));
                return {};
            });
        check_.that(static_cast<bool>(refused));
    }

    // The recorded model is too narrow for the kernels, so another one with its
    // layers is computed. The first step prints the hash of the decode.
    void computes(Variant variant, const std::vector<Step> & steps) {
        Result<Engine> engine =
            load(variant, luci::fixtures::FileData::finite, luci::fixtures::Heads::computable);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        for (const Step & step : steps) {
            const Result<void> computed = engine->with_target_graph(
                step.key(), [&](StepGraph & graph) -> Result<void> {
                    stays(*engine, graph, variant, step);
                    return {};
                });
            check_.that(static_cast<bool>(computed));
        }
    }

    // The graph of a schedule with the most passes fits the room taken for it,
    // with the kernels that take the most nodes. Beyond it ggml would abort.
    void builds_the_longest_schedule() {
        using luci::fixtures::Change;
        using luci::fixtures::FileData;
        using luci::fixtures::Heads;
        constexpr std::uint32_t most_passes = 64;
        Result<Engine> engine = load(Variant::mixed, FileData::zeros, Heads::recorded,
                                     {Change::set("loop.count", most_passes)});
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        for (const std::int64_t tokens : {1, 512}) {
            const TargetKey key(StreamTokens(tokens), Outputs::last_token,
                                TapPoints(first_tap, second_tap, third_tap));
            check_.that(built(*engine, key));
        }
    }

    // No layer of a core of layers 1 and 2 starts a block, so a pass leaves no
    // blocks to the next one.
    void builds_a_core_without_blocks() {
        using luci::fixtures::Change;
        Result<Engine> engine =
            load(Variant::fused, luci::fixtures::FileData::zeros, luci::fixtures::Heads::recorded,
                 {Change::set("loop.start", 1), Change::set("loop.end", 3)});
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            std::cerr << engine.error().message() << '\n';
            return;
        }
        const TargetKey key(StreamTokens(1), Outputs::last_token, NoTaps());
        check_.that(built(*engine, key));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    Result<Engine> load(Variant variant, luci::fixtures::FileData data,
                        luci::fixtures::Heads heads,
                        std::vector<luci::fixtures::Change> changes = {}) {
        luci::fixtures::Model model(variant, data, luci::fixtures::Defect::none, heads,
                                    std::move(changes));
        check_.that(static_cast<bool>(model.write(path_)));
        Result<Backend> backend = device_ == Device::gpu ? Backend::gpu() : Backend::cpu();
        if (!backend) {
            return backend.error();
        }
        const CacheSettings settings(512, KvType::q8_0, Fit::off, 2048);
        return Engine::load(std::move(*backend), path_, settings);
    }

    // The CPU cannot compute the fused kernels, so nothing is computed here.
    void matches(Engine & engine, const std::string & name, const Step & step) {
        const auto scenario = luci::fixtures::Scenario::read(fixtures_, name);
        check_.that(static_cast<bool>(scenario));
        if (!scenario) {
            std::cerr << scenario.error().message() << '\n';
            return;
        }
        report(engine.with_target_graph(step.key(), [&](StepGraph & graph) -> Result<void> {
            std::cout << "compares " << name << '\n';
            compares(engine, graph, step, *scenario);
            return {};
        }));
    }

    void compares(Engine & engine, StepGraph & graph, const Step & step,
                  const luci::fixtures::Scenario & scenario) {
        const StepValues inputs(step.ids(), step.position());
        const auto feeds = inputs.feeds(graph);
        luci::Recorder recorder;
        const auto recording = graph.record(feeds, recorder);
        check_.that(static_cast<bool>(recording));
        if (recording) {
            report(scenario.matches_graph(0, recording->graph()));
            report(scenario.matches_uploads(0, recording->uploads()));
        }
        if (step.extra() == Extra::top_candidates) {
            matches_candidates(engine, graph, scenario, recorder);
        }
    }

    void matches_candidates(Engine & engine, const StepGraph & step,
                            const luci::fixtures::Scenario & scenario,
                            luci::Recorder & recorder) {
        report(engine.with_top_candidates_graph(
            step, temperature, [&](StepGraph & graph) -> Result<void> {
                const auto recording = graph.record({}, recorder);
                if (!recording) {
                    return recording.error();
                }
                report(scenario.matches_graph(1, recording->graph()));
                return {};
            }));
    }

    // Builds the graph of `key`, or finds it, and does nothing with it.
    static bool built(Engine & engine, const TargetKey & key) {
        return static_cast<bool>(engine.with_target_graph(
            key, [](StepGraph &) -> Result<void> { return {}; }));
    }

    void report(const Result<void> & result) {
        if (!result) {
            std::cerr << result.error().message() << '\n';
        }
        check_.that(static_cast<bool>(result));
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
            const auto values = graph.compute(feeds);
            check_.that(values && values->size() == 3 && finite(*values));
            if (!values) {
                std::cerr << values.error().message() << '\n';
                return;
            }
            first = run == 0 ? hash(*values) : first;
            check_.that(hash(*values) == first);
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
        const auto values = engine.with_top_candidates_graph(
            step, temperature, [](StepGraph & graph) { return graph.compute({}); });
        check_.that(static_cast<bool>(values));
        if (!values) {
            std::cerr << values.error().message() << '\n';
            return;
        }
        const auto * words = std::get_if<std::vector<std::int32_t>>(&values->front());
        // A count of at least one comes first.
        check_.that(words && words->size() == candidate_words && words->front() > 0);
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
    luci::testing::Check check_;
};

}  // namespace

// Arguments: a directory for the model, the fixtures and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv,
                 luci::testing::Takes::folder_and_fixtures, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const bool gpu = arguments.device() == luci::DeviceKind::gpu;
        // The exit code that CTest reads as a skip.
        constexpr int skipped = 77;
        if (gpu && !Backend::gpu()) {
            return skipped;
        }
        const Step decode("decode_t1", 1, 512, Extra::none);
        const Step start("prefill_t512_pos0", 512, 0, Extra::none);
        const Step later("prefill_t512_pos11", 512, 11, Extra::none);
        const std::vector<Step> fused{
            decode,
            Step("decode_t1_top_cands", 1, 512, Extra::top_candidates),
            start,
            later,
            Step("prefill_t4", 4, 512, Extra::none),
            Step("prefill_t12", 12, 512, Extra::none),
            Step("prefill_t24", 24, 512, Extra::none)};
        const std::vector<Step> mixed{decode, start, later};
        TargetGraphTest test(arguments.device(), arguments.folder(),
                             arguments.fixtures());
        // The recorded model is too narrow for the GPU kernels, only a CPU loads it.
        if (!gpu) {
            test.matches(Variant::fused, fused);
            test.matches(Variant::mixed, mixed);
            test.builds_the_longest_schedule();
            test.builds_a_core_without_blocks();
        }
        test.builds_once();
        if (gpu) {
            // Steps that compute write and read the cache from position 0. The
            // decode comes first, on the cache of zeros that its hash is of.
            const std::vector<Step> computed{
                decode,
                Step("decode_t1_top_cands", 1, 512, Extra::top_candidates),
                start,
                Step("prefill_t4", 4, 0, Extra::none),
                Step("prefill_t12", 12, 0, Extra::none),
                Step("prefill_t24", 24, 0, Extra::none)};
            test.computes(Variant::fused, computed);
            test.computes(Variant::mixed, {decode, start});
        }
        return test.exit_code();
    });
}
