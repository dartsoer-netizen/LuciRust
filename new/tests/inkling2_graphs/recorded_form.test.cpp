// The recorder against real fixture lines: graph 1 of fused/decode_t1, which
// writes the context KV of the three DSpark layers. It is built here with
// standard ggml operations. Each layer starts with an Inkling2 operation that
// does not exist yet; a view stands in for it, so those three lines differ.

#include <luci/graph/backend.h>
#include <luci/graph/graph.h>
#include <luci/graph/recorder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_graphs/scenario.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using luci::Axis;
using luci::ElementType;
using luci::Shape;

enum class Change { none, extra_node, parameter, shape, name };

class ContextWrite {
public:
    ContextWrite(luci::Backend & backend, Change change)
        : backend_(backend), change_(change) {}

    // The uploads are those of the fixture: zeros in a tensor that is not in the
    // graph and in the first input, and the position 512.
    luci::Recording record() {
        for (int layer = 0; layer < 3; ++layer) {
            add_layer(layer);
        }
        const std::array<float, 512> zeros{};
        const std::array<std::int32_t, 1> position{512};
        const auto taps = graph_.input(Shape(512)).named("cache.last_taps");
        luci::Recorder recorder(1, 3);
        recorder.upload(taps, 0, std::as_bytes(std::span(zeros)));
        recorder.upload(tokens_, 0, std::as_bytes(std::span(zeros)));
        recorder.upload(position_, 0, std::as_bytes(std::span(position)));
        return recorder.record(graph_);
    }

private:
    // The leafs are expanded first, to give them the recorded order.
    void add_layer(int layer) {
        const std::string block = "dspark.blk." + std::to_string(layer) + ".";
        const std::string index = std::to_string(layer);
        const auto weight = graph_.input(Shape(128, 128), ElementType::q8_0)
                                .named(block + "wkv_ctx");
        graph_.expand(weight);
        if (layer == 0) {
            graph_.expand(tokens_);
        }
        graph_.expand(graph_.input(Shape(4)).named("dspark.fuse_alpha." + index));
        graph_.expand(graph_.input(Shape(128)).named(block + "dflare_norm"));
        const auto norm = graph_.input(Shape(32)).named(block + "k_norm_ctx");

        const auto stand_in = tokens_.slice(Axis::y, 0, 1);
        const auto projected = weight.mul_mat(stand_in);
        write_keys(projected, norm, index);
        write_values(projected, index);
    }

    void write_keys(const luci::Tensor & projected, const luci::Tensor & norm,
                    const std::string & index) {
        const float epsilon = change_ == Change::parameter ? 1e-5f : 1e-6f;
        auto keys = half(projected, 0).rms_norm(epsilon).mul(norm);
        keys = keys.rope_neox(position_, 32, 1e6f);
        if (change_ == Change::extra_node) {
            keys = keys.cont();
        }
        write(keys, "cache.dspark_k." + index);
    }

    void write_values(const luci::Tensor & projected, const std::string & index) {
        const std::string prefix =
            change_ == Change::name ? "cache.dspark_x." : "cache.dspark_v.";
        write(half(projected, 64), prefix + index);
    }

    luci::Tensor half(const luci::Tensor & projected, std::int64_t offset) {
        return projected.slice(Axis::x, offset, 64).cont().reshape(Shape(32, 2));
    }

    void write(const luci::Tensor & rows, const std::string & name) {
        const std::int64_t length = change_ == Change::shape ? 2048 : 2072;
        auto cache = backend_.persistent(Shape(cache_width, length, 2), ElementType::f16, name);
        if (!cache) {
            return;  // the recording then misses nodes, and the comparison fails
        }
        graph_.expand(rows.permute(Axis::x, Axis::z, Axis::y, Axis::w)
                          .set_rows_of(graph_.use(*cache), position_));
        caches_.push_back(std::move(*cache));
    }

    static constexpr std::int64_t cache_width = 32;

    luci::Backend & backend_;  // owned by main
    Change change_;
    std::vector<luci::PersistentTensor> caches_;  // the graph borrows them
    luci::Graph graph_{128};
    luci::Tensor tokens_ = graph_.input(Shape(128, 4));
    luci::Tensor position_ = graph_.input(Shape(1), ElementType::i32);
};

class RecordedFormTest {
public:
    RecordedFormTest(luci::Backend & backend, luci::fixtures::Scenario & fixture)
        : backend_(backend), fixture_(fixture) {}

    void equals_the_fixture_except_the_stand_ins() {
        const auto recording = ContextWrite(backend_, Change::none).record();

        const auto differs = fixture_.matches_graph(1, recording.graph());
        check_.that(!differs && differs.error().message() ==
                    "fused/decode_t1: graph 1 at N0\n"
                    "  expected: N0 INKLING2_OP p=0000000d.358637bd f32 ne=128,1,1,1 "
                    "nb=4,512,512,512 offs=0 vs=- src=L1,L2,L3\n"
                    "  actual:   N0" + std::string(stand_in));
        check_.that(with_stand_ins(fixture_.graph(1)) == recording.graph());
        const bool same_uploads = !!fixture_.matches_uploads(1, recording.uploads());
        check_.that(same_uploads);
    }

    void rejects_a_changed_graph() {
        luci::fixtures::Scenario expected("stand-ins", with_stand_ins(fixture_.graph(1)), "");
        check_.that(static_cast<bool>(
            expected.matches_graph(1, ContextWrite(backend_, Change::none).record().graph())));
        rejects(expected, Change::extra_node, "at N8");
        rejects(expected, Change::parameter, "at N5");
        rejects(expected, Change::shape, "at L6");
        rejects(expected, Change::name, "at L7");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    // A view of one row of the first input, as it is recorded.
    static constexpr std::string_view stand_in =
        " VIEW p=- f32 ne=128,1,1,1 nb=4,512,2048,2048 offs=0 vs=L1 src=L1";

    // The fixture text with the three Inkling2 operations replaced.
    std::string with_stand_ins(std::string text) {
        for (const std::string_view node : {"N0", "N15", "N30"}) {
            const auto start = text.find("\n" + std::string(node) + " INKLING2_OP ");
            check_.that(start != std::string::npos);
            if (start == std::string::npos) {
                return text;
            }
            const auto end = text.find('\n', start + 1);
            text.replace(start + 1, end - start - 1,
                         std::string(node) + std::string(stand_in));
        }
        return text;
    }

    void rejects(luci::fixtures::Scenario & expected, Change change, std::string_view where) {
        const auto recording = ContextWrite(backend_, change).record();
        const auto matched = expected.matches_graph(1, recording.graph());
        check_.that(!matched);
        const std::string message = matched ? std::string() : matched.error().message();
        std::printf("%s\n", message.c_str());
        check_.that(message.find(where) != std::string::npos);
    }

    luci::Backend & backend_;              // owned by main
    luci::fixtures::Scenario & fixture_;
    luci::testing::Check check_;
};

}  // namespace

// The argument is the fixture directory.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        auto fixture = luci::fixtures::Scenario::read(arguments.folder(), "fused/decode_t1");
        if (!fixture) {
            std::fprintf(stderr, "%s\n", fixture.error().message().c_str());
            return 1;
        }
        auto backend = luci::Backend::cpu();
        if (!backend) {
            std::fputs(backend.error().message().c_str(), stderr);
            return 1;
        }
        RecordedFormTest test(*backend, *fixture);
        test.equals_the_fixture_except_the_stand_ins();
        test.rejects_a_changed_graph();
        return test.exit_code();
    });
}
