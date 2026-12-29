#include <luci/graph/backend.h>
#include <luci/graph/graph.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using luci::testing::Check;

namespace {

class GraphTest {
public:
    // (a x b) + bias, then flattened.
    void computes_product_sum_and_reshape(luci::Backend & backend) {
        constexpr std::size_t capacity = 16;  // nodes of the graph
        constexpr std::int64_t flattened = std::int64_t{3} * 2;  // the elements of the 3x2 sum
        luci::Graph graph(capacity);
        const luci::Tensor a = graph.input(luci::Shape(2, 3));
        const luci::Tensor b = graph.input(luci::Shape(2, 2));
        const luci::Tensor bias = graph.input(luci::Shape(3));
        const luci::Tensor sum = a.mul_mat(b).add(bias);
        const luci::Tensor flat = sum.reshape(luci::Shape(flattened));
        Check::that(sum.shape() == luci::Shape(3, 2));
        Check::that(flat.shape() == luci::Shape(flattened));
        graph.result(flat);

        const std::array<float, 6> a_values{1, 2, 3, 4, 5, 6};
        const std::array<float, 4> b_values{1, 0, 1, 1};
        const std::array<float, 3> bias_values{10, 20, 30};
        const std::array feeds{luci::Feed(a, a_values), luci::Feed(b, b_values),
                               luci::Feed(bias, bias_values)};
        auto compiled = Check::value(backend.compile(std::move(graph)));
        auto result = Check::value(compiled.compute(feeds, std::array{flat}));

        const std::vector<float> expected{11, 23, 35, 13, 27, 41};
        Check::that(result == std::vector<luci::Values>{expected});
    }
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return GraphTest(); },
        {
            {"computes_product_sum_and_reshape",
             [](GraphTest & test) {
                 luci::Backend backend = Check::value(luci::Backend::cpu());
                 test.computes_product_sum_and_reshape(backend);
             }},
        });
}
