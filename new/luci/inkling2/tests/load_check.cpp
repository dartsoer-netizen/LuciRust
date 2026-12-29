// By hand: makes an Engine of a real file on the GPU, reports time and memory,
// compares the weights that are stored as in the file with it, and destroys it.
// With token ids on standard input it then prints the scores (logits) of a saved
// greedy run: a line of prompt ids, then a line of the ids generated after them.
// With the line of prompt ids alone it times chunks of them instead.

#include <luci/inkling2/engine.h>
#include <luci/inkling2/step_values.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

using luci::testing::Check;

namespace {

constexpr std::size_t chunk = std::size_t{32} * 1024 * 1024;

class LoadCheck {
public:
    explicit LoadCheck(luci::WeightFile & file) : file_(file) {}

    void compare(const luci::StoredTensor & tensor) {
        auto source = file_.tensor(tensor.name());
        if (!source) {
            return;  // derived
        }
        ++compared_;
        for (std::size_t done = 0; done < tensor.bytes(); done += chunk) {
            const std::size_t count = std::min(chunk, tensor.bytes() - done);
            auto expected = file_.read(*source, done, count);
            if (!expected ||
                !std::ranges::equal(std::as_bytes(std::span(*expected)), tensor.read(done, count))) {
                std::cout << "differs: " << tensor.name() << '\n';
                ++different_;
                return;
            }
        }
    }

    // Prints the counts. Whether every compared tensor is that of the file.
    bool report() const {
        std::cout << "compared " << compared_ << " tensors with the file, " << different_
                  << " differ\n";
        return different_ == 0 && compared_ > 0;
    }

private:
    luci::WeightFile & file_;  // owned by main
    int compared_ = 0;
    int different_ = 0;
};

class DeviceMemory {
public:
    static double gib(std::size_t bytes) {
        // A binary unit is 1024 of the one below: bytes, KiB, MiB, GiB.
        constexpr double unit = 1024.0;
        constexpr double bytes_per_gib = unit * unit * unit;
        return static_cast<double>(bytes) / bytes_per_gib;
    }
    // What a newly opened GPU reports.
    static std::string free() {
        auto backend = luci::Backend::gpu();
        if (!backend) {
            return "unknown";
        }
        return std::to_string(gib(backend->free_memory())) + " GiB";
    }
};

class HostMemory {
public:
    // The peak resident size of this process.
    static std::string peak() {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.starts_with("VmHWM:")) {
                return line;
            }
        }
        return "unknown";
    }
};

// The logits of one position and the token the graph chose from them.
class Scores {
public:
    Scores(std::vector<float> logits, std::int32_t greedy)
        : logits_(std::move(logits)), greedy_(greedy) {}

    // Runs `tokens` at `position` as the step of the engine does.
    static Scores after(luci::inkling2::Engine & engine, std::span<const std::int32_t> tokens,
                        std::int32_t position) {
        using namespace luci::inkling2;
        const StepValues values(tokens, position);
        const TargetKey key(StreamTokens(static_cast<std::int64_t>(tokens.size())),
                            Outputs::last_token, NoTaps());
        const auto run = [&](StepGraph & step) { return step.compute(values.feeds(step)); };
        const auto results = Check::value(engine.with_target_graph(key, run));
        const auto * logits = std::get_if<std::vector<float>>(&results.front());
        const auto * greedy = std::get_if<std::vector<std::int32_t>>(&results.back());
        Check::that(logits != nullptr && greedy != nullptr && greedy->size() == 1);
        return {*logits, greedy->front()};
    }

    std::int32_t greedy() const { return greedy_; }

    // The best score among the first `vocabulary` ids minus the second best.
    float gap(std::int64_t vocabulary) const {
        std::vector<float> scores(logits_.begin(),
                                  logits_.begin() + static_cast<std::ptrdiff_t>(vocabulary));
        const auto second = scores.begin() + 1;
        std::ranges::nth_element(scores, second, std::ranges::greater());
        return scores.front() - *second;
    }

    // Its score and its place, 1 for the best, among the first `vocabulary` ids.
    std::string describe(std::int32_t id, std::int64_t vocabulary) const {
        const float score = of(id);
        const auto better = std::ranges::count_if(
            std::span(logits_).first(static_cast<std::size_t>(vocabulary)),
            [score](float other) { return other > score; });
        return std::format("token {} score {:.6f} rank {}", id, score, better + 1);
    }

    float of(std::int32_t id) const { return logits_.at(static_cast<std::size_t>(id)); }

private:
    std::vector<float> logits_;
    std::int32_t greedy_;
};

// What the positions of a followed run add up to.
class Tally {
public:
    // `gap` is that of Scores::gap at the position.
    void position(float gap) {
        ++compared_;
        for (std::size_t bound = 0; bound < gap_bounds.size(); ++bound) {
            if (gap < gap_bounds.at(bound)) {
                ++below_.at(bound);
            }
        }
    }

    // A position whose greedy token is not the saved one. `behind` is its score
    // minus that of the saved one.
    void difference(float behind) {
        ++differ_;
        largest_ = std::max(largest_, behind);
    }

    void print() const {
        std::cout << std::format("compared {} indexes, {} differ, largest difference {:.6f}\n",
                                 compared_, differ_, largest_);
        for (std::size_t bound = 0; bound < gap_bounds.size(); ++bound) {
            std::cout << std::format("first minus second below {}: {}\n", gap_bounds.at(bound),
                                     below_.at(bound));
        }
    }

private:
    // Score gaps under which positions are counted, to tell how common near ties are.
    static constexpr std::array gap_bounds{0.1F, 0.2F, 0.5F, 1.0F};

    std::array<std::size_t, gap_bounds.size()> below_{};
    std::size_t compared_ = 0;
    std::size_t differ_ = 0;
    float largest_ = 0.0F;
};

// Follows a saved greedy run to its end, always with the saved token, and prints
// the scores wherever the greedy token differs from it, then the Tally.
class SavedRun {
public:
    SavedRun(std::vector<std::int32_t> prompt, std::vector<std::int32_t> generated)
        : prompt_(std::move(prompt)), generated_(std::move(generated)) {}

    static std::vector<std::int32_t> line(std::istream & input) {
        std::string text;
        std::getline(input, text);
        std::istringstream words(text);
        std::vector<std::int32_t> ids;
        for (std::int32_t id = 0; words >> id;) {
            ids.push_back(id);
        }
        return ids;
    }

    void print(luci::inkling2::Engine & engine) const {
        const std::int64_t vocabulary =
            engine.model().config().size(luci::inkling2::Size::vocabulary_unpadded);
        engine.reset();
        std::span<const std::int32_t> tokens(prompt_);
        std::int32_t position = 0;
        Tally tally;
        for (std::size_t index = 0; index < generated_.size(); ++index) {
            const Scores scores = Scores::after(engine, tokens, position);
            position += static_cast<std::int32_t>(tokens.size());
            const std::int32_t saved = generated_.at(index);
            tally.position(scores.gap(vocabulary));
            if (scores.greedy() != saved) {
                const float behind = scores.of(scores.greedy()) - scores.of(saved);
                tally.difference(behind);
                std::cout << std::format("index {}: saved {}, greedy {}, difference {:.6f}\n",
                                         index, scores.describe(saved, vocabulary),
                                         scores.describe(scores.greedy(), vocabulary), behind);
            }
            tokens = std::span(generated_).subspan(index, 1);
        }
        tally.print();
    }

private:
    std::vector<std::int32_t> prompt_;
    std::vector<std::int32_t> generated_;
};

// Whether the computings of one measurement share a graph or each has its own.
// The engine keeps the graphs of one token and of a full chunk, so for those
// lengths a call of its own finds the graph again.
enum class Calls { one_for_all, one_each };

// Times chunks of a prompt, each computed several times at position 0: the
// computing, which takes the feeds too, apart from the rest of the calls, which
// is building, allocating and freeing the graphs that the engine does not keep.
class ChunkTimes {
public:
    explicit ChunkTimes(std::vector<std::int32_t> prompt) : prompt_(std::move(prompt)) {}

    void print(luci::inkling2::Engine & engine) const {
        // One decode step, small chunks, two partial chunks of the program's
        // speed runs, a full chunk.
        constexpr std::array<std::size_t, 5> lengths{1, 64, 69, 502, 1024};
        for (const std::size_t length : lengths) {
            Check::that(length <= prompt_.size());
            const auto tokens = std::span(prompt_).first(length);
            print(engine, tokens, Calls::one_for_all);
            print(engine, tokens, Calls::one_each);
        }
    }

private:
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    static constexpr std::size_t computes = 5;

    static void print(luci::inkling2::Engine & engine, std::span<const std::int32_t> tokens,
                      Calls calls) {
        using namespace luci::inkling2;
        const StepValues values(tokens, 0);
        const TargetKey key(StreamTokens(static_cast<std::int64_t>(tokens.size())),
                            Outputs::last_token, NoTaps());
        const std::size_t per_call = calls == Calls::one_for_all ? computes : 1;
        std::vector<Milliseconds> times;
        const auto compute = [&](StepGraph & step) {
            for (std::size_t index = 0; index + 1 < per_call; ++index) {
                times.push_back(timed(step, values));
            }
            const auto start = Clock::now();
            auto results = step.compute(values.feeds(step));
            times.emplace_back(Clock::now() - start);
            return results;
        };
        const std::size_t builds = engine.graph_builds();
        const auto start = Clock::now();
        while (times.size() < computes) {
            engine.reset();
            Check::value(engine.with_target_graph(key, compute));
        }
        Milliseconds rest = Clock::now() - start;
        std::cout << std::format("chunk of {}, {}: compute ms", tokens.size(),
                                 calls == Calls::one_for_all ? "one call" : "a call each");
        for (const Milliseconds time : times) {
            rest -= time;
            std::cout << std::format(" {:.1f}", time.count());
        }
        std::cout << std::format(", rest {:.1f}, kept graphs built {}\n", rest.count(),
                                 engine.graph_builds() - builds);
    }

    static Milliseconds timed(luci::inkling2::StepGraph & step,
                              const luci::inkling2::StepValues & values) {
        const auto start = Clock::now();
        Check::value(step.compute(values.feeds(step)));
        return Clock::now() - start;
    }

    std::vector<std::int32_t> prompt_;
};

// Loads the engine as a server would, reports it and destroys it.
class Loading {
public:
    explicit Loading(std::string model_file) : model_file_(std::move(model_file)) {}

    void loads() const {
        std::cout << "free device memory before: " << DeviceMemory::free() << '\n';
        bool same = false;
        {
            luci::Backend backend = Check::value(luci::Backend::gpu());
            using namespace luci::inkling2;
            const CacheSettings settings(512, KvType::q8_0, Fit::to_memory);
            std::cout << "before loading: " << HostMemory::peak() << '\n';
            const auto start = std::chrono::steady_clock::now();
            auto loaded = Engine::load(std::move(backend), model_file_, settings);
            const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
            const Engine engine = Check::value(std::move(loaded));
            const Inkling2Model & model = engine.model();
            std::cout << std::format("loaded {} tensors in {:.1f} s, "
                                     "device memory of the weights {:.3f} GiB\n",
                                     model.tensors().size(), seconds.count(),
                                     DeviceMemory::gib(model.memory()));
            std::cout << std::format("max_ctx {}, {} states, device memory of the KV {:.3f} GiB\n",
                                     engine.kv().size().max_ctx(), engine.kv().states(),
                                     DeviceMemory::gib(engine.kv().memory()));
            std::cout << "free device memory loaded: " << DeviceMemory::free() << '\n';
            std::cout << "after loading: " << HostMemory::peak() << '\n';
            auto file = Check::value(luci::WeightFile::open(model_file_));
            LoadCheck check(file);
            for (const luci::StoredTensor & tensor : model.tensors()) {
                check.compare(tensor);
            }
            same = check.report();
        }
        std::cout << "free device memory after: " << DeviceMemory::free() << '\n';
        Check::that(same);
    }

    // Nothing to do without token ids on standard input. The settings are those
    // of the program luci in new/scripts/real_model.py.
    void scores() const {
        if (isatty(STDIN_FILENO) != 0) {
            return;
        }
        auto prompt = SavedRun::line(std::cin);
        auto generated = SavedRun::line(std::cin);
        if (prompt.empty()) {
            return;
        }
        constexpr std::int64_t max_chunk = 1024;  // the chunk of the saved runs
        constexpr std::int64_t max_ctx = 16384;   // the context of the saved runs
        using namespace luci::inkling2;
        const CacheSettings settings(max_chunk, KvType::q8_0, Fit::off, max_ctx);
        Engine engine = Check::value(
            Engine::load(Check::value(luci::Backend::gpu()), model_file_, settings));
        if (generated.empty()) {
            ChunkTimes(std::move(prompt)).print(engine);
        } else {
            SavedRun(std::move(prompt), std::move(generated)).print(engine);
        }
    }

private:
    std::string model_file_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::model_file, luci::testing::GpuWord::refused);
    return start.run([](const Start & arguments) { return Loading(arguments.model_file()); },
                     {{"loads", &Loading::loads}, {"scores", &Loading::scores}});
}
