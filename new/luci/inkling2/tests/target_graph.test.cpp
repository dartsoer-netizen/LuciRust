#include <luci/inkling2/engine.h>
#include <luci/testing/check.h>
#include <tests/inkling2_graphs/scenario.h>
#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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
using luci::inkling2::Outputs;
using luci::inkling2::StepGraph;
using luci::inkling2::StreamTokens;
using luci::inkling2::TapPoints;
using luci::inkling2::TargetKey;

enum class Device { cpu, gpu };

// The target graph of the scenario decode_t1: token 42 at position 512.
class DecodeOneToken {
public:
    DecodeOneToken(Device device, const std::filesystem::path & directory,
                   const std::filesystem::path & fixtures)
        : device_(device), path_(directory / "target_graph.gguf"), fixtures_(fixtures) {}

    void run() {
        using luci::fixtures::FileData;
        using luci::fixtures::Heads;
        Result<Engine> engine = load(FileData::zeros, Heads::recorded);
        const auto scenario = luci::fixtures::Scenario::read(fixtures_, "fused/decode_t1");
        check_.that(engine && scenario);
        if (!engine || !scenario) {
            return;
        }
        // The inputs of visits 5, 23 and 41 (spec section 6.1).
        const TargetKey key(StreamTokens(1), Outputs::last_token, TapPoints(5, 23, 41));
        const auto graph = engine->target_graph(key);
        if (!graph) {
            std::fprintf(stderr, "%s\n", graph.error().message().c_str());
            check_.that(false);
            return;
        }
        matches(graph->get(), *scenario);
        builds_once(*engine, key);
    }

    // The recorded model is too narrow for the kernels, so another one with its
    // layers is computed.
    void computes() {
        Result<Engine> engine =
            load(luci::fixtures::FileData::finite, luci::fixtures::Heads::computable);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const TargetKey key(StreamTokens(1), Outputs::last_token, TapPoints(5, 23, 41));
        const auto graph = engine->target_graph(key);
        check_.that(static_cast<bool>(graph));
        if (graph) {
            stays(*engine, graph->get());
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    Result<Engine> load(luci::fixtures::FileData data, luci::fixtures::Heads heads) {
        luci::fixtures::Model model(luci::fixtures::Variant::fused, data,
                                    luci::fixtures::Defect::none, heads);
        check_.that(static_cast<bool>(model.write(path_)));
        Result<Backend> backend = device_ == Device::gpu ? Backend::gpu() : Backend::cpu();
        if (!backend) {
            return backend.error();
        }
        const CacheSettings settings(512, KvType::q8_0, Fit::off, 2048);
        return Engine::load(std::move(*backend), path_, settings);
    }

    // The inputs of the scenario.
    class Inputs {
    public:
        std::array<luci::Feed, 3> feeds(const StepGraph & graph) const {
            return {luci::Feed(graph.input(0), token_), luci::Feed(graph.input(1), position_),
                    luci::Feed(graph.input(2), meta_)};
        }

    private:
        std::array<std::int32_t, 1> token_{42};
        std::array<std::int32_t, 1> position_{512};
        std::array<std::int32_t, 4> meta_{512, 513, 0, 513};
    };

    // The CPU cannot compute the fused kernels, so nothing is computed here.
    void matches(StepGraph & graph, const luci::fixtures::Scenario & scenario) {
        const Inputs inputs;
        const auto feeds = inputs.feeds(graph);
        luci::Recorder recorder;
        const auto recording = graph.record(feeds, recorder);
        check_.that(static_cast<bool>(recording));
        if (recording) {
            report(scenario.matches_graph(0, recording->graph()));
            report(scenario.matches_uploads(0, recording->uploads()));
        }
    }

    void report(const Result<void> & result) {
        if (!result) {
            std::fprintf(stderr, "%s\n", result.error().message().c_str());
        }
        check_.that(static_cast<bool>(result));
    }

    // Three runs of one step, each as of a new conversation, give the same
    // finite results. HIP captures a graph on its second run. The hash is to
    // compare runs of the test.
    void stays(Engine & engine, StepGraph & graph) {
        const Inputs inputs;
        const auto feeds = inputs.feeds(graph);
        std::uint64_t first = 0;
        for (int run = 0; run < 3; ++run) {
            engine.reset();
            const auto values = graph.compute(feeds);
            check_.that(values && values->size() == 3 && finite(*values));
            if (!values) {
                std::fprintf(stderr, "%s\n", values.error().message().c_str());
                return;
            }
            first = run == 0 ? hash(*values) : first;
            check_.that(hash(*values) == first);
        }
        std::printf("hash of logits, greedy token and taps: %016llx\n",
                    static_cast<unsigned long long>(first));
    }

    static bool finite(const std::vector<luci::Values> & all) {
        return std::ranges::all_of(all, [](const luci::Values & values) {
            const auto * reals = std::get_if<std::vector<float>>(&values);
            return !reals ||
                   std::ranges::all_of(*reals, [](float x) { return std::isfinite(x); });
        });
    }

    static std::uint64_t hash(const std::vector<luci::Values> & all) {
        std::uint64_t value = 1469598103934665603ULL;
        for (const luci::Values & values : all) {
            std::visit(
                [&](const auto & numbers) {
                    for (const std::byte byte : std::as_bytes(std::span(numbers))) {
                        value = (value ^ std::to_integer<std::uint64_t>(byte)) * 1099511628211ULL;
                    }
                },
                values);
        }
        return value;
    }

    void builds_once(Engine & engine, const TargetKey & key) {
        check_.that(engine.target_graph(key) && engine.graph_builds() == 1);
        const TargetKey untapped(StreamTokens(1), Outputs::last_token, NoTaps());
        check_.that(engine.target_graph(untapped) && engine.graph_builds() == 2);
        const TargetKey moved(StreamTokens(1), Outputs::last_token, TapPoints(5, 23, 40));
        check_.that(engine.target_graph(moved) && engine.graph_builds() == 3);
        // What is not built yet is an error, and nothing is kept for it.
        const TargetKey prefill(StreamTokens(4), Outputs::last_token, NoTaps());
        const TargetKey verify(StreamTokens(1), Outputs::every_token, NoTaps());
        check_.that(!engine.target_graph(prefill) && !engine.target_graph(verify));
        check_.that(engine.graph_builds() == 3);
    }

    Device device_;
    std::filesystem::path path_;
    std::filesystem::path fixtures_;
    luci::testing::Check check_;
};

}  // namespace

// Arguments: a directory for the model, the fixtures and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    if (argc < 3) {
        return 2;
    }
    const bool gpu = argc > 3 && std::string_view(argv[3]) == "gpu";
    if (gpu && !Backend::gpu()) {
        return 77;
    }
    DecodeOneToken test(gpu ? Device::gpu : Device::cpu, argv[1], argv[2]);
    test.run();
    if (gpu) {
        test.computes();
    }
    return test.exit_code();
}
