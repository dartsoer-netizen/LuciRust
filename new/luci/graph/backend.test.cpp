#include <luci/graph/backend.h>
#include <luci/graph/graph.h>
#include <luci/testing/check.h>

#include <array>
#include <utility>

namespace {

// What Backend::compute refuses.
class BackendTest {
public:
    explicit BackendTest(luci::Backend & backend) : backend_(backend) {}

    void refuses_a_result_that_was_not_expanded() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        const std::array feeds{luci::Feed(x, values_)};
        check_.that(!backend_.compute(std::move(graph), feeds, doubled));
        check_.that(!backend_.error().message().empty());
    }

    void refuses_the_wrong_number_of_values() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(3));
        const luci::Tensor doubled = x.add(x);
        graph.expand(doubled);
        const std::array feeds{luci::Feed(x, values_)};
        check_.that(!backend_.compute(std::move(graph), feeds, doubled));
    }

    void refuses_a_feed_of_another_graph() {
        luci::Graph graph(8);
        luci::Graph other(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor foreign = other.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.expand(doubled);
        const std::array feeds{luci::Feed(foreign, values_)};
        check_.that(!backend_.compute(std::move(graph), feeds, doubled));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    luci::Backend & backend_;  // owned by main
    std::array<float, 2> values_{1, 2};
    luci::testing::Check check_;
};

}  // namespace

int main() {
    luci::Devices devices;
    auto backend = devices.cpu();
    if (!backend) {
        return 1;
    }
    BackendTest test(*backend);
    test.refuses_a_result_that_was_not_expanded();
    test.refuses_the_wrong_number_of_values();
    test.refuses_a_feed_of_another_graph();
    return test.exit_code();
}
