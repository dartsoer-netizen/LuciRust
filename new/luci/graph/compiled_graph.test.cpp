#include <luci/graph/backend.h>
#include <luci/testing/check.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// Runs on the CPU, or with the argument "gpu" on the GPU. The values are small
// integers, so every device and mode must give exactly the same numbers.
class CompiledGraphTest {
public:
    explicit CompiledGraphTest(luci::Backend & backend) : backend_(backend) {}

    // ggml captures a HIP graph on its second run and replays it afterwards, so
    // there are several runs, each with other values.
    void computes_again_in_the_same_memory() {
        luci::Graph graph(16);
        const luci::Tensor a = graph.input(luci::Shape(2, 2));
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor y = a.mul_mat(x).add(x);
        graph.expand(y);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(compiled.has_value());
        if (!compiled) {
            return;
        }
        const std::array addresses{a.address(), x.address(), y.address()};
        check_.that(y.address() != 0);
        const std::array<float, 4> a_values{1, 2, 3, 4};
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 2> x_values{r, 1};
            const std::array feeds{luci::Feed(a, a_values), luci::Feed(x, x_values)};
            const auto result = compiled->compute(feeds, y);
            check_.that(result == std::vector<float>{2 * r + 2, 3 * r + 5});
            check_.that(addresses == std::array{a.address(), x.address(), y.address()});
        }
    }

    // One graph writes into a persistent tensor, another one reads it.
    void shares_a_persistent_tensor() {
        const auto state = backend_.persistent(luci::Shape(3));
        check_.that(state.has_value());
        if (!state) {
            return;
        }
        luci::Graph writing(8);
        const luci::Tensor in = writing.input(luci::Shape(3));
        const luci::Tensor written = in.add(in).copy_to(writing.use(*state));
        writing.expand(written);
        luci::Graph reading(8);
        const luci::Tensor bias = reading.input(luci::Shape(3));
        const luci::Tensor stored = reading.use(*state);
        const luci::Tensor sum = stored.add(bias);
        reading.expand(sum);
        auto writer = backend_.compile(std::move(writing));
        auto reader = backend_.compile(std::move(reading));
        check_.that(writer.has_value() && reader.has_value());
        if (writer && reader) {
            write_and_read(*writer, in, written, *reader, bias, sum);
        }
    }

    void looks_up_rows_by_integer_inputs() {
        luci::Graph graph(8);
        const luci::Tensor table = graph.input(luci::Shape(2, 3));
        const luci::Tensor ids = graph.input(luci::Shape(2), luci::ElementType::i32);
        const luci::Tensor picked = table.rows(ids);
        graph.expand(picked);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(compiled.has_value());
        if (!compiled) {
            return;
        }
        const std::array<float, 6> rows{1, 2, 3, 4, 5, 6};
        for (std::int32_t run = 0; run < kRuns; ++run) {
            const std::array<std::int32_t, 2> picks{run % 3, 0};
            const std::array feeds{luci::Feed(table, rows), luci::Feed(ids, picks)};
            const float first = static_cast<float>(2 * (run % 3));
            check_.that(compiled->compute(feeds, picked) ==
                        std::vector<float>{first + 1, first + 2, 1, 2});
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void write_and_read(luci::CompiledGraph & writer, const luci::Tensor & in,
                        const luci::Tensor & written, luci::CompiledGraph & reader,
                        const luci::Tensor & bias, const luci::Tensor & sum) {
        const std::array<float, 3> bias_values{100, 200, 300};
        const std::array read_feeds{luci::Feed(bias, bias_values)};
        // A persistent tensor starts as zeros.
        check_.that(reader.compute(read_feeds, sum) == std::vector<float>{100, 200, 300});
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 3> in_values{r, r + 1, r + 2};
            const std::array write_feeds{luci::Feed(in, in_values)};
            check_.that(writer.compute(write_feeds, written).has_value());
            check_.that(reader.compute(read_feeds, sum) ==
                        std::vector<float>{100 + 2 * r, 202 + 2 * r, 304 + 2 * r});
        }
    }

    static constexpr int kRuns = 8;

    luci::Backend & backend_;  // owned by main
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    const bool on_gpu = argc > 1 && std::string_view(argv[1]) == "gpu";
    luci::Devices devices;
    auto backend = on_gpu ? devices.gpu() : devices.cpu();
    if (!backend) {
        std::fprintf(stderr, "%s\n", devices.error().message().c_str());
        return on_gpu ? 77 : 1;  // 77: skipped
    }
    CompiledGraphTest test(*backend);
    test.computes_again_in_the_same_memory();
    test.shares_a_persistent_tensor();
    test.looks_up_rows_by_integer_inputs();
    return test.exit_code();
}
