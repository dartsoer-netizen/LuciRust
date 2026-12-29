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
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using luci::testing::Check;

namespace {

using luci::Axis;
using luci::ElementType;
using luci::Shape;

enum class Change { none, extra_node, parameter, shape, name };

// Of the fixture's model.
constexpr int width = 128;
constexpr int head_width = 32;
constexpr int heads = 2;
// The keys, or the values, of all heads.
constexpr int kv_width = heads * head_width;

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
        const auto weight = graph_.input(Shape(width, width), ElementType::q8_0)
                                .named(block + "wkv_ctx");
        graph_.expand(weight);
        if (layer == 0) {
            graph_.expand(tokens_);
        }
        graph_.expand(graph_.input(Shape(4)).named("dspark.fuse_alpha." + index));
        graph_.expand(graph_.input(Shape(width)).named(block + "dflare_norm"));
        const auto norm = graph_.input(Shape(head_width)).named(block + "k_norm_ctx");

        const auto stand_in = tokens_.slice(Axis::y, 0, 1);
        const auto projected = weight.mul_mat(stand_in);
        write_keys(projected, norm, index);
        write_values(projected, index);
    }

    void write_keys(const luci::Tensor & projected, const luci::Tensor & norm,
                    const std::string & index) {
        const float epsilon = change_ == Change::parameter ? 1e-5f : 1e-6f;
        constexpr float rope_base = 1e6f;
        auto keys = half(projected, 0).rms_norm(epsilon).mul(norm);
        keys = keys.rope_neox(position_, head_width, rope_base);
        if (change_ == Change::extra_node) {
            keys = keys.cont();
        }
        write(keys, "cache.dspark_k." + index);
    }

    void write_values(const luci::Tensor & projected, const std::string & index) {
        const std::string prefix =
            change_ == Change::name ? "cache.dspark_x." : "cache.dspark_v.";
        write(half(projected, kv_width), prefix + index);
    }

    luci::Tensor half(const luci::Tensor & projected, std::int64_t offset) {
        return projected.slice(Axis::x, offset, kv_width).cont().reshape(Shape(head_width, heads));
    }

    void write(const luci::Tensor & rows, const std::string & name) {
        const std::int64_t length = change_ == Change::shape ? 2048 : 2072;
        auto cache = Check::value(backend_.persistent(Shape(cache_width, length, 2), ElementType::f16, name));
        graph_.expand(rows.permute(Axis::x, Axis::z, Axis::y, Axis::w)
                          .set_rows_of(graph_.use(cache), position_));
        caches_.push_back(std::move(cache));
    }

    static constexpr std::int64_t cache_width = head_width;

    luci::Backend & backend_;  // owned by main
    Change change_;
    std::vector<luci::PersistentTensor> caches_;  // the graph borrows them
    static constexpr std::size_t capacity = 128;  // nodes of the graph
    luci::Graph graph_{capacity};
    luci::Tensor tokens_ = graph_.input(Shape(width, 4));
    luci::Tensor position_ = graph_.input(Shape(1), ElementType::i32);
};

class RecordedFormTest {
public:
    explicit RecordedFormTest(const std::filesystem::path & fixtures)
        : fixture_(Check::value(luci::fixtures::Scenario::read(fixtures, "fused/decode_t1"))) {}

    void equals_the_fixture_except_the_stand_ins() {
        const auto recording = ContextWrite(backend_, Change::none).record();

        const auto differs = fixture_.matches_graph(1, recording.graph());
        Check::fails(differs, "fused/decode_t1: graph 1 at N0\n"
                    "  expected: N0 INKLING2_OP p=0000000d.358637bd f32 ne=128,1,1,1 "
                    "nb=4,512,512,512 offs=0 vs=- src=L1,L2,L3\n"
                    "  actual:   N0" + std::string(stand_in));
        Check::that(with_stand_ins(fixture_.graph(1)) == recording.graph());
        Check::succeeds(fixture_.matches_uploads(1, recording.uploads()));
    }

    void rejects_a_changed_graph() {
        luci::fixtures::Scenario expected("stand-ins", with_stand_ins(fixture_.graph(1)), "");
        Check::succeeds(
            expected.matches_graph(1, ContextWrite(backend_, Change::none).record().graph()));
        rejects(expected, Change::extra_node,
                "stand-ins: graph 1 at N8\n"
                "  expected: N8 PERMUTE p=00000000.00000002.00000001.00000003 f32 ne=32,1,2,1 "
                "nb=4,256,128,256 offs=0 vs=N7 src=N7\n"
                "  actual:   N8 CONT p=- f32 ne=32,2,1,1 nb=4,128,256,256 offs=0 vs=- src=N7");
        rejects(expected, Change::parameter,
                "stand-ins: graph 1 at N5\n"
                "  expected: N5 RMS_NORM p=358637bd f32 ne=32,2,1,1 nb=4,128,256,256 offs=0 vs=- src=N4\n"
                "  actual:   N5 RMS_NORM p=3727c5ac f32 ne=32,2,1,1 nb=4,128,256,256 offs=0 vs=- src=N4");
        rejects(expected, Change::shape,
                "stand-ins: graph 1 at L6\n"
                "  expected: L6 cache.dspark_k.0 f16 32,2072,2,1\n"
                "  actual:   L6 cache.dspark_k.0 f16 32,2048,2,1");
        rejects(expected, Change::name,
                "stand-ins: graph 1 at L7\n"
                "  expected: L7 cache.dspark_v.0 f16 32,2072,2,1\n"
                "  actual:   L7 cache.dspark_x.0 f16 32,2072,2,1");
    }

private:
    // A view of one row of the first input, as it is recorded.
    static constexpr std::string_view stand_in =
        " VIEW p=- f32 ne=128,1,1,1 nb=4,512,2048,2048 offs=0 vs=L1 src=L1";

    // The fixture text with the three Inkling2 operations replaced.
    std::string with_stand_ins(std::string text) {
        for (const std::string_view node : {"N0", "N15", "N30"}) {
            const auto start = text.find("\n" + std::string(node) + " INKLING2_OP ");
            Check::that(start != std::string::npos);
            const auto end = text.find('\n', start + 1);
            text.replace(start + 1, end - start - 1,
                         std::string(node) + std::string(stand_in));
        }
        return text;
    }

    void rejects(luci::fixtures::Scenario & expected, Change change, std::string_view message) {
        const auto recording = ContextWrite(backend_, change).record();
        const auto matched = expected.matches_graph(1, recording.graph());
        Check::fails(matched, message);
        std::cout << matched.error().message() << '\n';
    }

    luci::Backend backend_ = Check::value(luci::Backend::cpu());
    luci::fixtures::Scenario fixture_;
};

}  // namespace

// The argument is the fixture directory.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) { return RecordedFormTest(arguments.folder()); },
        {
            {"equals_the_fixture_except_the_stand_ins", &RecordedFormTest::equals_the_fixture_except_the_stand_ins},
            {"rejects_a_changed_graph", &RecordedFormTest::rejects_a_changed_graph},
        });
}
