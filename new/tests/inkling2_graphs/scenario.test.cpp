#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_graphs/scenario.h>

#include <string>
#include <string_view>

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
        check_.that(scenario_.graph(0) ==
                    "graph 0 leafs 1 nodes 1\nL0 a f32 1,1,1,1\nN0 CONT\n");
        check_.that(scenario_.graph(1) == "graph 1 leafs 1 nodes 0\nL0 b f32 1,1,1,1\n");
        check_.that(scenario_.graph(2).empty());
        check_.that(scenario_.uploads(0).empty());
        check_.that(static_cast<bool>(scenario_.matches_graph(0, scenario_.graph(0))));
        check_.that(static_cast<bool>(scenario_.matches_uploads(0, "")));
    }

    void names_the_first_differing_line() {
        fails(scenario_.matches_graph(
            0, "graph 0 leafs 1 nodes 2\nL0 a f32 1,1,1,1\nN0 VIEW\nN1 CONT\n"));
        check_.that(message_ ==
                    "test/case: graph 0 at N0\n  expected: N0 CONT\n  actual:   N0 VIEW");
    }

    void reports_missing_lines_and_counts() {
        fails(scenario_.matches_graph(1, "graph 1 leafs 1 nodes 0\n"));
        check_.that(message_has("at L0") && message_has("actual:   <no line>"));
        fails(scenario_.matches_graph(1, "graph 1 leafs 2 nodes 0\nL0 b f32 1,1,1,1\n"));
        check_.that(message_has("at the first line"));
        fails(scenario_.matches_graph(1, "graph 1 leafs 1 nodes 0\nL0 b f32 1,1,1,1"));
        check_.that(message_has("line endings"));
        fails(scenario_.matches_graph(2, ""));
        check_.that(message_has("no graph 2"));
    }

    void compares_uploads() {
        fails(scenario_.matches_uploads(1, ""));
        check_.that(message_has("uploads of graph 1 at U0") && message_has("actual:   <no line>"));
        fails(scenario_.matches_uploads(
            1, "uploads 1 graph 1\nU0 L0 b off=0 size=4 fnv=01\n"));
        check_.that(message_has("at U0"));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    // Keeps the message of the failure that is expected.
    void fails(const luci::Result<void> & result) {
        check_.that(!result);
        message_ = result ? std::string() : result.error().message();
    }

    bool message_has(std::string_view part) const {
        return message_.find(part) != std::string::npos;
    }

    std::string message_;

    luci::fixtures::Scenario scenario_{"test/case", std::string(graphs), std::string(uploads)};
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        ScenarioTest test;
        test.splits_by_graph();
        test.names_the_first_differing_line();
        test.reports_missing_lines_and_counts();
        test.compares_uploads();
        return test.exit_code();
    });
}
