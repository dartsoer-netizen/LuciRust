#include <luci/graph/backend.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>

#include <array>
#include <cstdint>
#include <utility>

namespace {

// What Backend::compile and CompiledGraph::compute refuse.
class BackendTest {
public:
    explicit BackendTest(luci::Backend & backend) : backend_(backend) {}

    void refuses_a_graph_without_nodes() {
        luci::Graph graph(8);
        graph.input(luci::Shape(2));
        const auto compiled = backend_.compile(std::move(graph));
        check_.that(!compiled && compiled.error().message() ==
                                     "the graph has no nodes: nothing was expanded");
    }

    void refuses_an_input_that_is_not_in_the_graph() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        graph.input(luci::Shape(2));
        graph.expand(x.add(x));
        const auto compiled = backend_.compile(std::move(graph));
        check_.that(!compiled && compiled.error().message() ==
                                     "an input is not in the graph: nothing uses it");
    }

    void refuses_an_expanded_result_that_was_not_declared() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.expand(doubled);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, doubled);
    }

    void refuses_a_result_that_was_not_expanded() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        graph.result(x.add(x));
        const luci::Tensor other = x.add(x);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, other);
    }

    void refuses_a_missing_feed() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor y = graph.input(luci::Shape(2));
        const luci::Tensor sum = x.add(y);
        graph.result(sum);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, sum);
    }

    void refuses_two_feeds_of_one_input() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor y = graph.input(luci::Shape(2));
        const luci::Tensor sum = x.add(y);
        graph.result(sum);
        const std::array feeds{luci::Feed(x, values_), luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, sum);
    }

    void refuses_the_wrong_number_of_values() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(3));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, doubled);
    }

    void refuses_values_of_the_wrong_type() {
        luci::Graph graph(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array<std::int32_t, 2> integers{1, 2};
        const std::array feeds{luci::Feed(x, integers)};
        refuses(std::move(graph), feeds, doubled);
    }

    void refuses_a_feed_of_another_graph() {
        luci::Graph graph(8);
        luci::Graph other(8);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor foreign = other.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array feeds{luci::Feed(foreign, values_)};
        refuses(std::move(graph), feeds, doubled);
    }

    // floats() and integers() of tensors that have memory.
    void refuses_to_read_the_wrong_type_or_a_view_with_gaps() {
        const std::array specs{luci::TensorSpec("f", luci::Shape(2, 3), luci::ElementType::f32),
                               luci::TensorSpec("i", luci::Shape(2), luci::ElementType::i32)};
        auto set = backend_.zeros(specs);
        check_.that(static_cast<bool>(set));
        if (!set) {
            return;
        }
        luci::Graph graph(8);
        const luci::Tensor f = graph.use(set->tensors().front()).tensor();
        const luci::Tensor i = graph.use(luci::testing::Element::at(set->tensors(), 1)).tensor();
        check_.that(f.floats() && i.integers());
        const auto integers = f.integers();
        const auto floats = i.floats();
        check_.that(!integers && !floats &&
                    floats.error().message() == "the tensor has another type than the one read");
        const auto swapped = f.permute(luci::Axis::y, luci::Axis::x, luci::Axis::z,
                                       luci::Axis::w);
        const auto gaps = swapped.floats();
        check_.that(!gaps && gaps.error().message() == "the tensor is not contiguous");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void refuses(luci::Graph graph, std::span<const luci::Feed> feeds,
                 const luci::Tensor & result) {
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (compiled) {
            const auto values = compiled->compute(feeds, std::array{result});
            check_.that(!values && !values.error().message().empty());
        }
    }

    luci::Backend & backend_;  // owned by main
    std::array<float, 2> values_{1, 2};
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        auto backend = luci::Backend::cpu();
        if (!backend) {
            return 1;
        }
        BackendTest test(*backend);
        test.refuses_a_graph_without_nodes();
        test.refuses_an_input_that_is_not_in_the_graph();
        test.refuses_an_expanded_result_that_was_not_declared();
        test.refuses_a_result_that_was_not_expanded();
        test.refuses_a_missing_feed();
        test.refuses_two_feeds_of_one_input();
        test.refuses_the_wrong_number_of_values();
        test.refuses_values_of_the_wrong_type();
        test.refuses_a_feed_of_another_graph();
        test.refuses_to_read_the_wrong_type_or_a_view_with_gaps();
        return test.exit_code();
    });
}
