#include <luci/graph/backend.h>
#include <luci/graph/custom_node.h>
#include <luci/graph/recorder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using luci::testing::Check;

namespace {

// Runs on the CPU, or with the argument "gpu" on the GPU. The values are small
// integers, so every device and mode must give exactly the same numbers.
class CompiledGraphTest {
public:
    explicit CompiledGraphTest(luci::DeviceKind device)
        : backend_(Check::value(device == luci::DeviceKind::gpu ? luci::Backend::gpu()
                                                               : luci::Backend::cpu())) {}

    // ggml captures a HIP graph on its second run and replays it afterwards, so
    // there are several runs, each with other values.
    void computes_again_in_the_same_memory() {
        constexpr std::size_t capacity = 16;  // nodes of the graph
        luci::Graph graph(capacity);
        const luci::Tensor a = graph.input(luci::Shape(2, 2));
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::Tensor product = a.mul_mat(x);
        const luci::Tensor y = product.add(x);
        graph.result(y);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array addresses{a.address(), x.address(), product.address(), y.address()};
        Check::that(y.address() != 0);
        const std::array<float, 4> a_values{1, 2, 3, 4};
        constexpr float second_at_zero = 5;  // the second value for r = 0: 4 * 1 + 1
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 2> x_values{r, 1};
            const std::array feeds{luci::Feed(a, a_values), luci::Feed(x, x_values)};
            Check::that(Check::value(compiled.compute(feeds, std::array{y})) ==
                    floats({2 * r + 2, 3 * r + second_at_zero}));
            Check::that(addresses == std::array{a.address(), x.address(), product.address(),
                                                y.address()});
        }
    }

    // One graph writes into a persistent tensor, another one reads it.
    void shares_a_persistent_tensor() {
        const auto state = Check::value(backend_.persistent(luci::Shape(3)));
        luci::Graph writing(kCapacity);
        const luci::Tensor in = writing.input(luci::Shape(3));
        const luci::Tensor written = in.add(in).copy_to(writing.use(state));
        writing.result(written);
        luci::Graph reading(kCapacity);
        const luci::Tensor bias = reading.input(luci::Shape(3));
        const luci::Tensor stored = reading.use(state).tensor();
        const luci::Tensor sum = stored.add(bias);
        reading.result(sum);
        auto writer = Check::value(backend_.compile(std::move(writing)));
        auto reader = Check::value(backend_.compile(std::move(reading)));
        write_and_read(writer, in, written, reader, bias, sum);
    }

    // The compiled graph borrows the device, which a moved Backend keeps.
    void survives_a_moved_backend(luci::Backend first) {
        luci::Graph graph(4);
        const luci::Tensor in = graph.input(luci::Shape(2));
        const luci::Tensor sum = in.add(in);
        graph.result(sum);
        auto compiled = Check::value(first.compile(std::move(graph)));
        const luci::Backend second = std::move(first);
        const std::array<float, 2> values{1, 2};
        Check::that(Check::value(compiled.compute(std::array{luci::Feed(in, values)}, std::array{sum})) ==
                    floats({2, 4}));
    }

    void looks_up_rows_by_integer_inputs() {
        luci::Graph graph(kCapacity);
        const luci::Tensor table = graph.input(luci::Shape(2, 3));
        const luci::Tensor ids = graph.input(luci::Shape(2), luci::ElementType::i32);
        const luci::Tensor picked = table.rows(ids);
        graph.result(picked);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 6> rows{1, 2, 3, 4, 5, 6};
        for (std::int32_t run = 0; run < kRuns; ++run) {
            const std::array<std::int32_t, 2> picks{run % 3, 0};
            const std::array feeds{luci::Feed(table, rows), luci::Feed(ids, picks)};
            const float first = static_cast<float>(2 * (run % 3));
            Check::that(Check::value(compiled.compute(feeds, std::array{picked})) ==
                    floats({first + 1, first + 2, 1, 2}));
        }
    }

    void does_not_grow_with_the_length_of_a_chain() {
        const std::size_t short_chain = memory_of_chain(4);
        Check::that(short_chain != 0);
        constexpr int long_chain = 64;  // products
        Check::that(memory_of_chain(long_chain) == short_chain);
    }

    // `early` is a view of an intermediate node and is read by a later node, and
    // `late` is read last: neither may be overwritten.
    void keeps_inputs_and_results_until_they_are_read() {
        constexpr std::size_t capacity = 32;  // nodes of the graph
        luci::Graph graph(capacity);
        const luci::Tensor a = graph.input(luci::Shape(2));
        const luci::Tensor late = graph.input(luci::Shape(2));
        const luci::Tensor ids = graph.input(luci::Shape(2), luci::ElementType::i32);
        const luci::Tensor early = a.add(a).reshape(luci::Shape(1, 2));
        graph.result(early);
        const luci::Tensor sum = early.reshape(luci::Shape(2)).add(a).add(a).add(a).add(late);
        graph.result(sum);
        const luci::Tensor copied = ids.cont();
        graph.result(copied);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 2> a_values{1, 2};
        const std::array<float, 2> late_values{100, 200};
        const std::array<std::int32_t, 2> id_values{7, -3};
        const std::array feeds{luci::Feed(a, a_values), luci::Feed(late, late_values),
                               luci::Feed(ids, id_values)};
        const std::vector<luci::Values> expected{std::vector<float>{105, 210},
                                                 std::vector<float>{2, 4},
                                                 std::vector<std::int32_t>{7, -3}};
        for (int run = 0; run < kRuns; ++run) {
            Check::that(Check::value(compiled.compute(feeds, std::array{sum, early, copied})) ==
                    expected);
        }
    }

    // Graphs that need no memory of their own: views, and a copy from one
    // persistent tensor to another.
    void computes_graphs_without_own_memory() {
        const auto from = Check::value(backend_.persistent(luci::Shape(2)));
        const auto to = Check::value(backend_.persistent(luci::Shape(2)));
        luci::Graph filling(kCapacity);
        const luci::Tensor in = filling.input(luci::Shape(2));
        filling.expand(in.copy_to(filling.use(from)));
        luci::Graph copying(kCapacity);
        copying.expand(copying.use(from).tensor().copy_to(copying.use(to)));
        luci::Graph viewing(kCapacity);
        const luci::Tensor view = viewing.use(to).tensor().reshape(luci::Shape(1, 2));
        viewing.result(view);
        auto filler = Check::value(backend_.compile(std::move(filling)));
        auto copier = Check::value(backend_.compile(std::move(copying)));
        auto viewer = Check::value(backend_.compile(std::move(viewing)));
        Check::that(copier.memory() == 0 && viewer.memory() == 0);
        for (int run = 0; run < kRuns; ++run) {
            constexpr float second = 5;
            const std::array<float, 2> values{static_cast<float>(run), second};
            const std::array feeds{luci::Feed(in, values)};
            Check::succeeds(filler.compute(feeds, {}));
            Check::succeeds(copier.compute({}, {}));
            Check::that(Check::value(viewer.compute({}, std::array{view})) ==
                    floats({static_cast<float>(run), second}));
        }
    }

    // The uploads come in the order of the feeds, and compiling changes nothing
    // that is recorded.
    void records_what_runs() {
        const auto cache = Check::value(backend_.persistent(luci::Shape(2), luci::ElementType::f32,
                                               "cache.k.0"));
        constexpr std::size_t capacity = 16;  // nodes of the graph
        luci::Graph graph(capacity);
        const luci::Tensor a = graph.input(luci::Shape(2));
        const luci::Tensor b = graph.input(luci::Shape(2)).named("b");
        const luci::Tensor sum = a.add(b).add(graph.use(cache).tensor());
        graph.result(sum);
        luci::Recorder before;
        const std::string described = before.record(graph).graph();
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 2> values{1, 2};
        const std::array feeds{luci::Feed(b, values), luci::Feed(a, values)};
        luci::Recorder recorder;
        auto run = Check::value(compiled.compute(feeds, std::array{sum}, recorder));
        Check::that(run.values() == floats({2, 4}));
        const luci::Recording & recording = run.recording();
        Check::that(recording.graph() == described);
        Check::that(described.find(" cache.k.0 f32 2,1,1,1\n") != std::string::npos);
        Check::that(recording.uploads().starts_with("uploads 2 graph 0\nU0 L1 b "));
        Check::that(recording.uploads().find("\nU1 L0 leaf_0 ") != std::string::npos);
    }

    // Two experts of width 4 for each of two tokens.
    void sums_rows_by_their_weights() {
        luci::Graph graph(kCapacity);
        const luci::Tensor rows = graph.input(luci::Shape(4, 2, 2));
        const luci::Tensor weights = graph.input(luci::Shape(2, 2));
        const luci::Tensor sum = rows.weighted_sum(weights);
        graph.result(sum);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 16> row_values{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
        const std::array<float, 4> weight_values{1, 10, 100, 1000};
        const std::array feeds{luci::Feed(rows, row_values), luci::Feed(weights, weight_values)};
        // 1 * 1 + 2 * 10, then 3 * 100 + 4 * 1000.
        constexpr float first = 21;
        constexpr float second = 4300;
        for (int run = 0; run < kRuns; ++run) {
            Check::that(Check::value(compiled.compute(feeds, std::array{sum})) ==
                    floats({first, first, first, first, second, second, second, second}));
        }
    }

    // On the CPU only: a gpu_only graph with a custom node compiles and records, but is
    // not computed. The other tests compute graphs without one.
    void refuses_to_compute_a_custom_node() {
        // Any operation of the library will do, as the node is never computed.
        constexpr std::int32_t operation = 1;
        luci::Graph graph(kCapacity, luci::KernelsOn::gpu_only);
        const luci::Tensor x = graph.input(luci::Shape(2));
        const luci::CustomNode node(operation, 0, luci::ElementType::f32, luci::Shape(2));
        const luci::Tensor made = x.custom(node, {});
        graph.result(made);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 2> x_values{1, 2};
        const std::array feeds{luci::Feed(x, x_values)};
        luci::Recorder recorder;
        Check::succeeds(compiled.record(feeds, recorder));
        const auto values = compiled.compute(feeds, std::array{made});
        constexpr std::string_view refusal =
            "the CPU cannot compute this graph: it has operations that exist only as GPU kernels";
        Check::fails(values, refusal);
        const auto run = compiled.compute(feeds, std::array{made}, recorder);
        Check::fails(run, refusal);
    }

    // A second graph reads a result of the first where it is.
    void borrows_a_result_of_another_graph() {
        luci::Graph first(kCapacity);
        const luci::Tensor in = first.input(luci::Shape(2));
        const luci::Tensor doubled = in.add(in);
        const luci::Tensor unkept = in.add(doubled);
        first.result(doubled);
        first.expand(unkept);
        luci::Graph second(kCapacity);
        Check::fails(second.borrow(doubled), "a tensor without memory cannot be borrowed");
        auto writer = Check::value(backend_.compile(std::move(first)));
        Check::fails(second.borrow(unkept), "only a contiguous result can be borrowed");
        const auto borrowed = Check::value(second.borrow(doubled));
        const luci::Tensor quadrupled = borrowed.add(borrowed);
        second.result(quadrupled);
        auto reader = Check::value(backend_.compile(std::move(second)));
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 2> values{r, 1};
            const std::array feeds{luci::Feed(in, values)};
            Check::succeeds(writer.compute(feeds, {}));
            Check::that(Check::value(reader.compute({}, std::array{quadrupled})) ==
                    floats({4 * r, 4}));
        }
    }

private:
    static std::vector<luci::Values> floats(std::vector<float> values) {
        return {luci::Values(std::move(values))};
    }

    // The memory of a chain of `length` products with an identity matrix.
    std::size_t memory_of_chain(int length) {
        constexpr std::size_t capacity = 256;  // nodes of the graph
        luci::Graph graph(capacity);
        const luci::Tensor identity = graph.input(luci::Shape(2, 2));
        const luci::Tensor x = graph.input(luci::Shape(2));
        luci::Tensor y = x;
        for (int i = 0; i < length; ++i) {
            y = identity.mul_mat(y);
        }
        graph.result(y);
        auto compiled = Check::value(backend_.compile(std::move(graph)));
        const std::array<float, 4> identity_values{1, 0, 0, 1};
        const std::array<float, 2> x_values{3, 4};
        const std::array feeds{luci::Feed(identity, identity_values), luci::Feed(x, x_values)};
        Check::that(Check::value(compiled.compute(feeds, std::array{y})) ==
                    floats({3, 4}));
        return compiled.memory();
    }

    void write_and_read(luci::CompiledGraph & writer, const luci::Tensor & in,
                        const luci::Tensor & written, luci::CompiledGraph & reader,
                        const luci::Tensor & bias, const luci::Tensor & sum) {
        constexpr float bias_x = 100;
        constexpr float bias_y = 200;
        constexpr float bias_z = 300;
        const std::array<float, 3> bias_values{bias_x, bias_y, bias_z};
        const std::array read_feeds{luci::Feed(bias, bias_values)};
        // A persistent tensor starts as zeros.
        Check::that(Check::value(reader.compute(read_feeds, std::array{sum})) ==
                    floats({bias_x, bias_y, bias_z}));
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 3> in_values{r, r + 1, r + 2};
            const std::array write_feeds{luci::Feed(in, in_values)};
            Check::succeeds(writer.compute(write_feeds, std::array{written}));
            Check::that(Check::value(reader.compute(read_feeds, std::array{sum})) ==
                    floats({bias_x + 2 * r, bias_y + 2 * (r + 1), bias_z + 2 * (r + 2)}));
        }
    }

    static constexpr int kRuns = 8;
    static constexpr std::size_t kCapacity = 8;

    luci::Backend backend_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::allowed);
    std::vector<luci::testing::Case<CompiledGraphTest>> cases{
        {"computes_again_in_the_same_memory", &CompiledGraphTest::computes_again_in_the_same_memory},
        {"shares_a_persistent_tensor", &CompiledGraphTest::shares_a_persistent_tensor},
        {"looks_up_rows_by_integer_inputs", &CompiledGraphTest::looks_up_rows_by_integer_inputs},
        {"does_not_grow_with_the_length_of_a_chain", &CompiledGraphTest::does_not_grow_with_the_length_of_a_chain},
        {"keeps_inputs_and_results_until_they_are_read", &CompiledGraphTest::keeps_inputs_and_results_until_they_are_read},
        {"computes_graphs_without_own_memory", &CompiledGraphTest::computes_graphs_without_own_memory},
        {"records_what_runs", &CompiledGraphTest::records_what_runs},
        {"sums_rows_by_their_weights", &CompiledGraphTest::sums_rows_by_their_weights},
        {"borrows_a_result_of_another_graph", &CompiledGraphTest::borrows_a_result_of_another_graph},
    };
    if (start.device() != luci::DeviceKind::gpu) {
        cases.emplace_back("refuses_to_compute_a_custom_node",
                           &CompiledGraphTest::refuses_to_compute_a_custom_node);
    }
    return start.run(
        [](const Start & arguments) { return CompiledGraphTest(arguments.device()); },
        std::move(cases));
}
