#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_graphs/scenario.h>

#include <string>
#include <string_view>

using luci::testing::Check;

namespace {

constexpr std::string_view graphs =
    "# a header\n"
    "graph 0 leafs 1 nodes 1\n"
    "L0 a f32 1,1,1,1\n"
    "N0 CONT\n"
    "graph 1 leafs 1 nodes 0\n"
    "L0 b f32 1,1,1,1\n";
constexpr std::string_view uploads =
    "# a header\n"
    "uploads 1 graph 1\n"
    "U0 L0 b off=0 size=4 fnv=00\n";

class ScenarioTest {
public:
    void splits_by_graph() {
        Check::that(scenario_.graph(0) ==
                    "graph 0 leafs 1 nodes 1\nL0 a f32 1,1,1,1\nN0 CONT\n");
        Check::that(scenario_.graph(1) == "graph 1 leafs 1 nodes 0\nL0 b f32 1,1,1,1\n");
        Check::that(scenario_.graph(2).empty());
        Check::that(scenario_.uploads(0).empty());
        Check::succeeds(scenario_.matches_graph(0, scenario_.graph(0)));
        Check::succeeds(scenario_.matches_uploads(0, ""));
    }

    void names_the_first_differing_line() {
        Check::fails(
            scenario_.matches_graph(
                0, "graph 0 leafs 1 nodes 2\nL0 a f32 1,1,1,1\nN0 VIEW\nN1 CONT\n"),
            "test/case: graph 0 at N0\n  expected: N0 CONT\n  actual:   N0 VIEW");
    }

    void reports_missing_lines_and_counts() {
        Check::fails(scenario_.matches_graph(1, "graph 1 leafs 1 nodes 0\n"),
                     "test/case: graph 1 at L0\n"
                     "  expected: L0 b f32 1,1,1,1\n"
                     "  actual:   <no line>");
        Check::fails(scenario_.matches_graph(1, "graph 1 leafs 2 nodes 0\nL0 b f32 1,1,1,1\n"),
                     "test/case: graph 1 at the first line\n"
                     "  expected: graph 1 leafs 1 nodes 0\n"
                     "  actual:   graph 1 leafs 2 nodes 0");
        Check::fails(scenario_.matches_graph(1, "graph 1 leafs 1 nodes 0\nL0 b f32 1,1,1,1"),
                     "test/case: graph 1 differ in line endings only");
        Check::fails(scenario_.matches_graph(2, ""), "test/case: the fixture has no graph 2");
    }

    void compares_uploads() {
        Check::fails(scenario_.matches_uploads(1, ""),
                     "test/case: uploads of graph 1 at U0\n"
                     "  expected: U0 L0 b off=0 size=4 fnv=00\n"
                     "  actual:   <no line>");
        Check::fails(
            scenario_.matches_uploads(1, "uploads 1 graph 1\nU0 L0 b off=0 size=4 fnv=01\n"),
            "test/case: uploads of graph 1 at U0\n"
            "  expected: U0 L0 b off=0 size=4 fnv=00\n"
            "  actual:   U0 L0 b off=0 size=4 fnv=01");
    }

private:
    luci::fixtures::Scenario scenario_{"test/case", std::string(graphs), std::string(uploads)};
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return ScenarioTest(); },
        {
            {"splits_by_graph", &ScenarioTest::splits_by_graph},
            {"names_the_first_differing_line", &ScenarioTest::names_the_first_differing_line},
            {"reports_missing_lines_and_counts", &ScenarioTest::reports_missing_lines_and_counts},
            {"compares_uploads", &ScenarioTest::compares_uploads},
        });
}
