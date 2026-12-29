#include <luci/inkling2/engine.h>
#include <luci/inkling2/linear_decoder.h>
#include <luci/inkling2/step_values.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

namespace {

using luci::Backend;
using luci::Result;
using luci::inkling2::CacheSettings;
using luci::inkling2::Engine;
using luci::inkling2::Fit;
using luci::inkling2::KvType;
using luci::inkling2::LinearDecoder;
using luci::inkling2::NoTaps;
using luci::inkling2::Outputs;
using luci::inkling2::Prefill;
using luci::inkling2::StepGraph;
using luci::inkling2::StepValues;
using luci::inkling2::StreamTokens;
using luci::inkling2::TargetKey;

using Device = luci::DeviceKind;

// The vocabulary of the synthetic model.
constexpr std::int32_t vocabulary = 1024;
constexpr std::int64_t chunk = 512;
constexpr std::int64_t short_context = 2048;
// Holds more than the ring of a sliding window layer, which is 1024 + 1536 + 8.
constexpr std::int64_t long_context = 4096;
constexpr std::size_t past_ring = 2700;
// Two chunks and a remainder.
constexpr std::size_t long_prompt = 1100;
constexpr int decoded = 6;

class Prompt {
public:
    // `count` token ids, other ones for another `seed`.
    static std::vector<std::int32_t> of(std::size_t count, std::int32_t seed) {
        // Arbitrary, so that the ids vary along a prompt and between seeds.
        constexpr std::int32_t stride_offset = 37;
        constexpr std::int32_t square_period = 11;
        std::vector<std::int32_t> ids;
        ids.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto step = static_cast<std::int32_t>(i);
            ids.push_back((step * (seed * 2 + stride_offset) + seed + step * step % square_period) %
                          vocabulary);
        }
        return ids;
    }
};

class LinearDecoderTest {
public:
    LinearDecoderTest(Device device, const std::filesystem::path & directory)
        : device_(device),
          // The CPU and the GPU test run at the same time, each writes its own file.
          path_(directory / (device == Device::gpu ? "linear_decoder_gpu.gguf"
                                                   : "linear_decoder.gguf")) {}

    // Nothing is computed: every call is refused before.
    void refuses() {
        Result<Engine> engine = load(chunk, short_context);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        LinearDecoder decoder = LinearDecoder::start(*engine);
        check_.that(!decoder.prefill({}));
        check_.that(!decoder.decode(-1));
        check_.that(!decoder.decode(vocabulary));
        std::vector<std::int32_t> ids = Prompt::of(long_prompt, 1);
        ids.back() = vocabulary;
        check_.that(!decoder.prefill(ids));
        check_.that(!decoder.prefill(Prompt::of(short_context + 1, 1)));
        check_.that(decoder.position() == 0 && engine->graph_builds() == 0);

        const LinearDecoder next = LinearDecoder::start(*engine);
        const auto refused = decoder.decode(1);
        check_.that(!refused && refused.error().message() ==
                                    "another conversation was started on this engine");
        check_.that(next.position() == 0 && engine->graph_builds() == 0);
    }

    void splits() {
        const std::vector<std::int32_t> ids = Prompt::of(long_prompt, 1);
        constexpr std::size_t two_chunks = 1024;
        constexpr std::size_t remainder = 76;
        splits(ids, chunk, {chunk, chunk, remainder});
        splits(std::span(ids).first(two_chunks), chunk, {chunk, chunk});
        splits(std::span(ids).first(1), chunk, {1});
        check_.that(!Prefill::chunks(ids, 0));
        chunk_of(chunk, short_context, chunk);
        // No more than a step can take.
        chunk_of(long_context, short_context, short_context);

        Result<Engine> engine = load(0, short_context);
        check_.that(engine && !LinearDecoder::start(*engine).decode(1));
    }

    void feeds_positions() {
        Result<Engine> engine = load(chunk, short_context);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const Result<void> fed = engine->with_target_graph(
            TargetKey(StreamTokens(3), Outputs::last_token, NoTaps()),
            [&](StepGraph & graph) -> Result<void> {
                const std::vector<std::int32_t> ids{5, 6, 7};
                constexpr std::int32_t first_position = 11;
                // The position of the first token and the KV length after the last.
                constexpr std::int32_t kv_length = 14;
                const std::vector<std::int32_t> positions{first_position, 12, 13};
                const StepValues values(ids, first_position);
                const auto feeds = values.feeds(graph);
                check_.that(holds(feeds.at(0), ids));
                check_.that(holds(feeds.at(1), positions));
                check_.that(holds(feeds.at(2), {first_position, kv_length, 0, kv_length}));
                return {};
            });
        check_.that(static_cast<bool>(fed));
    }

    // Two conversations with the same tokens, and one graph per kept key: a
    // full chunk and one token. The graph of the remainder is not kept.
    void converses_twice() {
        Result<Engine> engine = load(chunk, short_context);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const std::vector<std::int32_t> ids = Prompt::of(long_prompt, 1);
        const std::vector<std::int32_t> first = converse(*engine, ids);
        check_.that(engine->graph_builds() == 2);
        const std::vector<std::int32_t> second = converse(*engine, ids);
        check_.that(engine->graph_builds() == 2);
        // A partial chunk adds nothing, also as the whole prompt.
        check_.that(static_cast<bool>(LinearDecoder::start(*engine).prefill(
            std::span(ids).first(chunk / 2))));
        check_.that(engine->graph_builds() == 2);
        check_.that(first.size() == decoded + 1 && first == second);
        print("two chunks and a remainder, decoded", first);
    }

    void continues() {
        Result<Engine> engine = load(chunk, short_context);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        const std::vector<std::int32_t> ids = Prompt::of(long_prompt, 2);
        // A second turn from the end of a chunk computes what one turn does.
        const std::span<const std::int32_t> two_turns = std::span(ids).first(chunk + 100);
        const std::vector<std::int32_t> whole = turns(*engine, {two_turns});
        const std::vector<std::int32_t> split =
            turns(*engine, {two_turns.first(chunk), two_turns.subspan(chunk)});
        check_.that(whole.size() == 1 && split.size() == 2 && whole.back() == split.back());
        print("one turn", whole);
        print("two turns", split);

        // Within the sliding window, other boundaries of chunks that run the same
        // kernels give the same token.
        const std::span<const std::int32_t> inside = std::span(ids).first(1000);
        const std::vector<std::int32_t> aligned = turns(*engine, {inside});
        const std::vector<std::int32_t> moved =
            turns(*engine, {inside.first(300), inside.subspan(300)});
        check_.that(aligned.size() == 1 && moved.size() == 2 && aligned.back() == moved.back());
        print("1000 tokens in one turn", aligned);
        print("1000 tokens cut at 300", moved);

        // Past the window the boundaries change the token; reported only.
        const std::vector<std::int32_t> once = turns(*engine, {ids});
        const std::vector<std::int32_t> cut =
            turns(*engine, {std::span(ids).first(300), std::span(ids).subspan(300)});
        print("1100 tokens, chunks 512, 512, 76", once);
        print("1100 tokens, chunks 300 | 512, 288", cut);
    }

    // What a conversation gives does not depend on the one before it.
    void isolates() {
        const std::vector<std::int32_t> ids = Prompt::of(long_prompt, 3);
        Result<Engine> fresh = load(chunk, short_context);
        check_.that(static_cast<bool>(fresh));
        if (!fresh) {
            return;
        }
        const std::vector<std::int32_t> alone = converse(*fresh, ids);
        Result<Engine> used = load(chunk, short_context);
        check_.that(static_cast<bool>(used));
        if (!used) {
            return;
        }
        const std::vector<std::int32_t> other = converse(*used, Prompt::of(long_prompt + 200, 4));
        const std::vector<std::int32_t> after = converse(*used, ids);
        check_.that(alone == after && alone != other);
        print("alone", alone);
        print("after another", after);
    }

    void wraps_the_ring() {
        Result<Engine> engine = load(chunk, long_context);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return;
        }
        check_.that(engine->kv().size().sliding() < static_cast<std::int64_t>(past_ring));
        const std::vector<std::int32_t> ids = Prompt::of(past_ring, 5);
        const std::vector<std::int32_t> first = converse(*engine, ids);
        const std::vector<std::int32_t> second = converse(*engine, ids);
        check_.that(first.size() == decoded + 1 && first == second);
        print("past the ring", first);
    }

    int exit_code() const { return check_.exit_code(); }

private:
    Result<Engine> load(std::int64_t max_chunk, std::int64_t max_ctx) {
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                          luci::fixtures::FileData::finite,
                                          luci::fixtures::Defect::none,
                                          luci::fixtures::Heads::computable);
        check_.that(static_cast<bool>(model.write(path_)));
        Result<Backend> backend = device_ == Device::gpu ? Backend::gpu() : Backend::cpu();
        if (!backend) {
            return backend.error();
        }
        const CacheSettings settings(max_chunk, KvType::q8_0, Fit::off, max_ctx);
        return Engine::load(std::move(*backend), path_, settings);
    }

    void splits(std::span<const std::int32_t> ids, std::int64_t largest,
                const std::vector<std::size_t> & sizes) {
        const auto pieces = Prefill::chunks(ids, largest);
        check_.that(pieces && pieces->size() == sizes.size());
        if (!pieces || pieces->size() != sizes.size()) {
            return;
        }
        std::size_t start = 0;
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            const auto piece = pieces->at(i);
            check_.that(piece.data() == ids.subspan(start).data() && piece.size() == sizes.at(i));
            start += sizes.at(i);
        }
        check_.that(start == ids.size());
    }

    void chunk_of(std::int64_t max_chunk, std::int64_t max_ctx, std::int64_t expected) {
        Result<Engine> engine = load(max_chunk, max_ctx);
        check_.that(engine && Prefill(*engine).chunk() == expected);
    }

    static bool holds(const luci::Feed & feed, const std::vector<std::int32_t> & expected) {
        const auto bytes = std::as_bytes(std::span(expected));
        return std::ranges::equal(feed.bytes(), bytes);
    }

    // A prefill and `decoded` tokens, each fed back. Returns the greedy tokens.
    std::vector<std::int32_t> converse(Engine & engine, std::span<const std::int32_t> ids) {
        LinearDecoder decoder = LinearDecoder::start(engine);
        std::vector<std::int32_t> tokens;
        Result<std::int32_t> next = decoder.prefill(ids);
        for (int i = 0; next && i < decoded; ++i) {
            tokens.push_back(*next);
            next = decoder.decode(*next);
        }
        check_.that(static_cast<bool>(next));
        if (!next) {
            std::cerr << next.error().message() << '\n';
            return tokens;
        }
        tokens.push_back(*next);
        check_.that(decoder.position() == static_cast<std::int64_t>(ids.size()) + decoded);
        return tokens;
    }

    // The greedy token after each turn of one conversation.
    std::vector<std::int32_t> turns(Engine & engine,
                                    const std::vector<std::span<const std::int32_t>> & parts) {
        LinearDecoder decoder = LinearDecoder::start(engine);
        std::vector<std::int32_t> tokens;
        std::int64_t taken = 0;
        for (const auto part : parts) {
            const Result<std::int32_t> next = decoder.prefill(part);
            check_.that(static_cast<bool>(next));
            if (!next) {
                std::cerr << next.error().message() << '\n';
                return tokens;
            }
            tokens.push_back(*next);
            taken += static_cast<std::int64_t>(part.size());
            check_.that(decoder.position() == taken);
        }
        return tokens;
    }

    static void print(std::string_view what, const std::vector<std::int32_t> & tokens) {
        std::cout << what << ':';
        for (const std::int32_t token : tokens) {
            std::cout << ' ' << token;
        }
        std::cout << '\n';
    }

    Device device_;
    std::filesystem::path path_;
    luci::testing::Check check_;
};

}  // namespace

// Arguments: a directory for the model and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const bool gpu = arguments.device() == luci::DeviceKind::gpu;
        // The exit code that CTest reads as a skip.
        constexpr int skipped = 77;
        if (gpu && !Backend::gpu()) {
            return skipped;
        }
        LinearDecoderTest test(arguments.device(), arguments.folder());
        test.refuses();
        test.splits();
        test.feeds_positions();
        if (gpu) {
            test.converses_twice();
            test.continues();
            test.isolates();
            test.wraps_the_ring();
        }
        return test.exit_code();
    });
}
