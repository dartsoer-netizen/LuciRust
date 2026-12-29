#include <luci/graph/backend.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

using luci::testing::Check;

namespace {

// What Backend::compile and CompiledGraph::compute refuse.
class BackendTest {
public:

    void refuses_a_graph_without_nodes() {
        luci::Graph graph(capacity);
        graph.input(luci::Shape(2));
        const auto compiled = backend_.compile(std::move(graph));
        Check::fails(compiled, "the graph has no nodes: nothing was expanded");
    }

    void refuses_an_input_that_is_not_in_the_graph() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        graph.input(luci::Shape(2));
        graph.expand(x.add(x));
        const auto compiled = backend_.compile(std::move(graph));
        Check::fails(compiled, "an input is not in the graph: nothing uses it");
    }

    void refuses_an_expanded_result_that_was_not_declared() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.expand(doubled);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, doubled, undeclared);
    }

    void refuses_a_result_that_was_not_expanded() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        graph.result(x.add(x));
        const luci::Tensor other = x.add(x);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, other, undeclared);
    }

    void refuses_a_missing_feed() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor y = graph.input(luci::Shape(2));
        const luci::Tensor sum = x.add(y);
        graph.result(sum);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, sum, one_feed_each);
    }

    void refuses_two_feeds_of_one_input() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor y = graph.input(luci::Shape(2));
        const luci::Tensor sum = x.add(y);
        graph.result(sum);
        const std::array feeds{luci::Feed(x, values_), luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, sum, one_feed_each);
    }

    void refuses_the_wrong_number_of_values() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(3));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array feeds{luci::Feed(x, values_)};
        refuses(std::move(graph), feeds, doubled, wrong_feed);
    }

    void refuses_values_of_the_wrong_type() {
        luci::Graph graph(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array<std::int32_t, 2> integers{1, 2};
        const std::array feeds{luci::Feed(x, integers)};
        refuses(std::move(graph), feeds, doubled, wrong_feed);
    }

    void refuses_a_feed_of_another_graph() {
        luci::Graph graph(capacity);
        luci::Graph other(capacity);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor foreign = other.input(luci::Shape(2));
        const luci::Tensor doubled = x.add(x);
        graph.result(doubled);
        const std::array feeds{luci::Feed(foreign, values_)};
        refuses(std::move(graph), feeds, doubled, wrong_feed);
    }

    // floats() and integers() of tensors that have memory.
    void refuses_to_read_the_wrong_type_or_a_view_with_gaps() {
        const std::array specs{luci::TensorSpec("f", luci::Shape(2, 3), luci::ElementType::f32),
                               luci::TensorSpec("i", luci::Shape(2), luci::ElementType::i32)};
        auto set = Check::value(backend_.zeros(specs));
        luci::Graph graph(capacity);
        const luci::Tensor f = graph.use(set.tensors().front()).tensor();
        const luci::Tensor i = graph.use(luci::testing::Element::at(set.tensors(), 1)).tensor();
        Check::that(f.floats() && i.integers());
        const auto integers = f.integers();
        const auto floats = i.floats();
        Check::fails(integers, "the tensor has another type than the one read");
        Check::fails(floats, "the tensor has another type than the one read");
        const auto swapped = f.permute(luci::Axis::y, luci::Axis::x, luci::Axis::z,
                                       luci::Axis::w);
        const auto gaps = swapped.floats();
        Check::fails(gaps, "the tensor is not contiguous");
    }

private:
    void refuses(luci::Graph graph, std::span<const luci::Feed> feeds,
                 const luci::Tensor & result, std::string_view why) {
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const auto values = compiled.compute(feeds, std::array{result});
        Check::fails(values, why);
    }

    // What compute() says about a result or a feed it cannot take.
    static constexpr std::string_view undeclared =
        "a result is not declared, not contiguous, or neither f32 nor i32";
    static constexpr std::string_view wrong_feed =
        "a feed is not for an input of this graph, or has the wrong type or number of values";
    static constexpr std::string_view one_feed_each = "every input needs exactly one feed";

    static constexpr std::size_t capacity = 8;  // nodes of one graph

    luci::Backend backend_ = Check::value(luci::Backend::cpu());
    std::array<float, 2> values_{1, 2};
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return BackendTest(); },
        {
            {"refuses_a_graph_without_nodes", &BackendTest::refuses_a_graph_without_nodes},
            {"refuses_an_input_that_is_not_in_the_graph", &BackendTest::refuses_an_input_that_is_not_in_the_graph},
            {"refuses_an_expanded_result_that_was_not_declared", &BackendTest::refuses_an_expanded_result_that_was_not_declared},
            {"refuses_a_result_that_was_not_expanded", &BackendTest::refuses_a_result_that_was_not_expanded},
            {"refuses_a_missing_feed", &BackendTest::refuses_a_missing_feed},
            {"refuses_two_feeds_of_one_input", &BackendTest::refuses_two_feeds_of_one_input},
            {"refuses_the_wrong_number_of_values", &BackendTest::refuses_the_wrong_number_of_values},
            {"refuses_values_of_the_wrong_type", &BackendTest::refuses_values_of_the_wrong_type},
            {"refuses_a_feed_of_another_graph", &BackendTest::refuses_a_feed_of_another_graph},
            {"refuses_to_read_the_wrong_type_or_a_view_with_gaps", &BackendTest::refuses_to_read_the_wrong_type_or_a_view_with_gaps},
        });
}
