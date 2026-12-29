#include <luci/graph/backend.h>
#include <luci/graph/graph.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <array>
#include <utility>
#include <vector>

namespace {

class GraphTest {
public:
    // (a x b) + bias, then flattened.
    void computes_product_sum_and_reshape(luci::Backend & backend) {
        luci::Graph graph(16);
        const luci::Tensor a = graph.input(luci::Shape(2, 3));
        const luci::Tensor b = graph.input(luci::Shape(2, 2));
        const luci::Tensor bias = graph.input(luci::Shape(3));
        const luci::Tensor sum = a.mul_mat(b).add(bias);
        const luci::Tensor flat = sum.reshape(luci::Shape(6));
        check_.that(sum.shape() == luci::Shape(3, 2));
        check_.that(flat.shape() == luci::Shape(6));
        graph.result(flat);

        const std::array<float, 6> a_values{1, 2, 3, 4, 5, 6};
        const std::array<float, 4> b_values{1, 0, 1, 1};
        const std::array<float, 3> bias_values{10, 20, 30};
        const std::array feeds{luci::Feed(a, a_values), luci::Feed(b, b_values),
                               luci::Feed(bias, bias_values)};
        auto compiled = backend.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        auto result = compiled->compute(feeds, std::array{flat});

        const std::vector<float> expected{11, 23, 35, 13, 27, 41};
        check_.that(result && *result == std::vector<luci::Values>{expected});
    }

    int exit_code() const { return check_.exit_code(); }

private:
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
        GraphTest test;
        test.computes_product_sum_and_reshape(*backend);
        return test.exit_code();
    });
}
