#include <luci/graph/graph.h>
#include <luci/graph/recorder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

using luci::testing::Check;

namespace {

class RecorderTest {
public:
    // Names, the number of an unnamed leaf, a view, and the leaf order.
    void writes_leafs_and_nodes() {
        luci::Graph graph(capacity);
        const auto weight = graph.input(luci::Shape(32, 2), luci::ElementType::q8_0)
                                .named("a weight (0)%");
        const auto input = graph.input(luci::Shape(32));
        graph.expand(weight.mul_mat(input).slice(luci::Axis::x, 1, 1));

        luci::Recorder recorder;
        const auto recording = recorder.record(graph);

        Check::that(recording.graph() ==
                    "graph 0 leafs 2 nodes 2\n"
                    "L0 a%20weight%20%280%29%25 q8_0 32,2,1,1\n"
                    "L1 leaf_1 f32 32,1,1,1\n"
                    "N0 MUL_MAT p=- f32 ne=2,1,1,1 nb=4,8,8,8 offs=0 vs=- src=L0,L1\n"
                    "N1 VIEW p=00000004 f32 ne=1,1,1,1 nb=4,8,8,8 offs=4 vs=N0 src=N0\n");
        Check::that(recording.uploads().empty());
    }

    void numbers_graphs_and_uploads_across_calls() {
        luci::Graph graph(capacity);
        const auto input = graph.input(luci::Shape(1));
        const auto outside = graph.input(luci::Shape(1)).named("outside");
        graph.expand(input.mul(input));

        const std::array<std::int32_t, 1> token{42};
        const auto bytes = std::as_bytes(std::span(token));
        luci::Recorder recorder;
        recorder.upload(input, 0, bytes);
        const auto first = recorder.record(graph);
        recorder.upload(outside, 4, bytes);
        const auto second = recorder.record(graph);
        const auto third = recorder.record(graph);

        Check::that(first.uploads() ==
                    "uploads 1 graph 0\nU0 L0 leaf_0 off=0 size=4 fnv=f089cfdd529c2eb9\n");
        Check::that(second.uploads() ==
                    "uploads 1 graph 1\nU1 - outside off=4 size=4 fnv=f089cfdd529c2eb9\n");
        Check::that(third.uploads().empty());
        Check::that(third.graph().starts_with("graph 2 "));
    }

private:
    static constexpr std::size_t capacity = 16;  // nodes of one graph

};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return RecorderTest(); },
        {
            {"writes_leafs_and_nodes", &RecorderTest::writes_leafs_and_nodes},
            {"numbers_graphs_and_uploads_across_calls", &RecorderTest::numbers_graphs_and_uploads_across_calls},
        });
}
