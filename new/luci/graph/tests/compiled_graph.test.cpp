#include <luci/graph/backend.h>
#include <luci/graph/custom_node.h>
#include <luci/graph/recorder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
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
        const luci::Tensor product = a.mul_mat(x);
        const luci::Tensor y = product.add(x);
        graph.result(y);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array addresses{a.address(), x.address(), product.address(), y.address()};
        check_.that(y.address() != 0);
        const std::array<float, 4> a_values{1, 2, 3, 4};
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 2> x_values{r, 1};
            const std::array feeds{luci::Feed(a, a_values), luci::Feed(x, x_values)};
            check_.that(gives(compiled->compute(feeds, std::array{y}),
                floats({2 * r + 2, 3 * r + 5})));
            check_.that(addresses == std::array{a.address(), x.address(), product.address(),
                                                y.address()});
        }
    }

    // One graph writes into a persistent tensor, another one reads it.
    void shares_a_persistent_tensor() {
        const auto state = backend_.persistent(luci::Shape(3));
        check_.that(static_cast<bool>(state));
        if (!state) {
            return;
        }
        luci::Graph writing(8);
        const luci::Tensor in = writing.input(luci::Shape(3));
        const luci::Tensor written = in.add(in).copy_to(writing.use(*state));
        writing.result(written);
        luci::Graph reading(8);
        const luci::Tensor bias = reading.input(luci::Shape(3));
        const luci::Tensor stored = reading.use(*state).tensor();
        const luci::Tensor sum = stored.add(bias);
        reading.result(sum);
        auto writer = backend_.compile(std::move(writing));
        auto reader = backend_.compile(std::move(reading));
        check_.that(writer && reader);
        if (writer && reader) {
            write_and_read(*writer, in, written, *reader, bias, sum);
        }
    }

    // The compiled graph borrows the device, which a moved Backend keeps.
    void survives_a_moved_backend(luci::Backend first) {
        luci::Graph graph(4);
        const luci::Tensor in = graph.input(luci::Shape(2));
        const luci::Tensor sum = in.add(in);
        graph.result(sum);
        auto compiled = first.compile(std::move(graph));
        const luci::Backend second = std::move(first);
        const std::array<float, 2> values{1, 2};
        check_.that(compiled &&
                    gives(compiled->compute(std::array{luci::Feed(in, values)}, std::array{sum}),
                        floats({2, 4})));
    }

    void looks_up_rows_by_integer_inputs() {
        luci::Graph graph(8);
        const luci::Tensor table = graph.input(luci::Shape(2, 3));
        const luci::Tensor ids = graph.input(luci::Shape(2), luci::ElementType::i32);
        const luci::Tensor picked = table.rows(ids);
        graph.result(picked);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array<float, 6> rows{1, 2, 3, 4, 5, 6};
        for (std::int32_t run = 0; run < kRuns; ++run) {
            const std::array<std::int32_t, 2> picks{run % 3, 0};
            const std::array feeds{luci::Feed(table, rows), luci::Feed(ids, picks)};
            const float first = static_cast<float>(2 * (run % 3));
            check_.that(gives(compiled->compute(feeds, std::array{picked}),
                floats({first + 1, first + 2, 1, 2})));
        }
    }

    void does_not_grow_with_the_length_of_a_chain() {
        const std::size_t short_chain = memory_of_chain(4);
        check_.that(short_chain != 0);
        check_.that(memory_of_chain(64) == short_chain);
    }

    // `early` is a view of an intermediate node and is read by a later node, and
    // `late` is read last: neither may be overwritten.
    void keeps_inputs_and_results_until_they_are_read() {
        luci::Graph graph(32);
        const luci::Tensor a = graph.input(luci::Shape(2));
        const luci::Tensor late = graph.input(luci::Shape(2));
        const luci::Tensor ids = graph.input(luci::Shape(2), luci::ElementType::i32);
        const luci::Tensor early = a.add(a).reshape(luci::Shape(1, 2));
        graph.result(early);
        const luci::Tensor sum = early.reshape(luci::Shape(2)).add(a).add(a).add(a).add(late);
        graph.result(sum);
        const luci::Tensor copied = ids.cont();
        graph.result(copied);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array<float, 2> a_values{1, 2};
        const std::array<float, 2> late_values{100, 200};
        const std::array<std::int32_t, 2> id_values{7, -3};
        const std::array feeds{luci::Feed(a, a_values), luci::Feed(late, late_values),
                               luci::Feed(ids, id_values)};
        const std::vector<luci::Values> expected{std::vector<float>{105, 210},
                                                 std::vector<float>{2, 4},
                                                 std::vector<std::int32_t>{7, -3}};
        for (int run = 0; run < kRuns; ++run) {
            check_.that(gives(compiled->compute(feeds, std::array{sum, early, copied}), expected));
        }
    }

    // Graphs that need no memory of their own: views, and a copy from one
    // persistent tensor to another.
    void computes_graphs_without_own_memory() {
        const auto from = backend_.persistent(luci::Shape(2));
        const auto to = backend_.persistent(luci::Shape(2));
        check_.that(from && to);
        if (!from || !to) {
            return;
        }
        luci::Graph filling(8);
        const luci::Tensor in = filling.input(luci::Shape(2));
        filling.expand(in.copy_to(filling.use(*from)));
        luci::Graph copying(8);
        copying.expand(copying.use(*from).tensor().copy_to(copying.use(*to)));
        luci::Graph viewing(8);
        const luci::Tensor view = viewing.use(*to).tensor().reshape(luci::Shape(1, 2));
        viewing.result(view);
        auto filler = backend_.compile(std::move(filling));
        auto copier = backend_.compile(std::move(copying));
        auto viewer = backend_.compile(std::move(viewing));
        check_.that(filler && copier && viewer);
        if (!filler || !copier || !viewer) {
            return;
        }
        check_.that(copier->memory() == 0 && viewer->memory() == 0);
        for (int run = 0; run < kRuns; ++run) {
            const std::array<float, 2> values{static_cast<float>(run), 5};
            const std::array feeds{luci::Feed(in, values)};
            check_.that(static_cast<bool>(filler->compute(feeds, {})));
            check_.that(static_cast<bool>(copier->compute({}, {})));
            check_.that(gives(viewer->compute({}, std::array{view}),
                floats({static_cast<float>(run), 5})));
        }
    }

    // The uploads come in the order of the feeds, and compiling changes nothing
    // that is recorded.
    void records_what_runs() {
        const auto cache = backend_.persistent(luci::Shape(2), luci::ElementType::f32,
                                               "cache.k.0");
        check_.that(static_cast<bool>(cache));
        if (!cache) {
            return;
        }
        luci::Graph graph(16);
        const luci::Tensor a = graph.input(luci::Shape(2));
        const luci::Tensor b = graph.input(luci::Shape(2)).named("b");
        const luci::Tensor sum = a.add(b).add(graph.use(*cache).tensor());
        graph.result(sum);
        luci::Recorder before;
        const std::string described = before.record(graph).graph();
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array<float, 2> values{1, 2};
        const std::array feeds{luci::Feed(b, values), luci::Feed(a, values)};
        luci::Recorder recorder;
        auto run = compiled->compute(feeds, std::array{sum}, recorder);
        check_.that(static_cast<bool>(run));
        if (!run) {
            return;
        }
        check_.that(run->values() == floats({2, 4}));
        const luci::Recording & recording = run->recording();
        check_.that(recording.graph() == described);
        check_.that(described.find(" cache.k.0 f32 2,1,1,1\n") != std::string::npos);
        check_.that(recording.uploads().starts_with("uploads 2 graph 0\nU0 L1 b "));
        check_.that(recording.uploads().find("\nU1 L0 leaf_0 ") != std::string::npos);
    }

    // Two experts of width 4 for each of two tokens.
    void sums_rows_by_their_weights() {
        luci::Graph graph(kCapacity);
        const luci::Tensor rows = graph.input(luci::Shape(4, 2, 2));
        const luci::Tensor weights = graph.input(luci::Shape(2, 2));
        const luci::Tensor sum = rows.weighted_sum(weights);
        graph.result(sum);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array<float, 16> row_values{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
        const std::array<float, 4> weight_values{1, 10, 100, 1000};
        const std::array feeds{luci::Feed(rows, row_values), luci::Feed(weights, weight_values)};
        // 1 * 1 + 2 * 10, then 3 * 100 + 4 * 1000.
        constexpr float first = 21;
        constexpr float second = 4300;
        for (int run = 0; run < kRuns; ++run) {
            check_.that(gives(compiled->compute(feeds, std::array{sum}),
                floats({first, first, first, first, second, second, second, second})));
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
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return;
        }
        const std::array<float, 2> x_values{1, 2};
        const std::array feeds{luci::Feed(x, x_values)};
        luci::Recorder recorder;
        check_.that(static_cast<bool>(compiled->record(feeds, recorder)));
        const auto values = compiled->compute(feeds, std::array{made});
        check_.that(!values && refusal(values.error()));
        const auto run = compiled->compute(feeds, std::array{made}, recorder);
        check_.that(!run && refusal(run.error()));
    }

    static bool refusal(const luci::Error & error) {
        return error.message().find("only as GPU kernels") != std::string::npos;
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
        check_.that(!second.borrow(doubled));  // no memory yet
        auto writer = backend_.compile(std::move(first));
        check_.that(static_cast<bool>(writer));
        if (!writer) {
            return;
        }
        check_.that(!second.borrow(unkept));
        const auto borrowed = second.borrow(doubled);
        check_.that(static_cast<bool>(borrowed));
        if (!borrowed) {
            return;
        }
        const luci::Tensor quadrupled = borrowed->add(*borrowed);
        second.result(quadrupled);
        auto reader = backend_.compile(std::move(second));
        check_.that(static_cast<bool>(reader));
        if (!reader) {
            return;
        }
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 2> values{r, 1};
            const std::array feeds{luci::Feed(in, values)};
            check_.that(static_cast<bool>(writer->compute(feeds, {})));
            check_.that(gives(reader->compute({}, std::array{quadrupled}),
                floats({4 * r, 4})));
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    static bool gives(luci::Result<std::vector<luci::Values>> result,
                      const std::vector<luci::Values> & expected) {
        return result && *result == expected;
    }

    static std::vector<luci::Values> floats(std::vector<float> values) {
        return {luci::Values(std::move(values))};
    }

    // The memory of a chain of `length` products with an identity matrix.
    std::size_t memory_of_chain(int length) {
        luci::Graph graph(256);
        const luci::Tensor identity = graph.input(luci::Shape(2, 2));
        const luci::Tensor x = graph.input(luci::Shape(2));
        luci::Tensor y = x;
        for (int i = 0; i < length; ++i) {
            y = identity.mul_mat(y);
        }
        graph.result(y);
        auto compiled = backend_.compile(std::move(graph));
        check_.that(static_cast<bool>(compiled));
        if (!compiled) {
            return 0;
        }
        const std::array<float, 4> identity_values{1, 0, 0, 1};
        const std::array<float, 2> x_values{3, 4};
        const std::array feeds{luci::Feed(identity, identity_values), luci::Feed(x, x_values)};
        check_.that(gives(compiled->compute(feeds, std::array{y}), floats({3, 4})));
        return compiled->memory();
    }

    void write_and_read(luci::CompiledGraph & writer, const luci::Tensor & in,
                        const luci::Tensor & written, luci::CompiledGraph & reader,
                        const luci::Tensor & bias, const luci::Tensor & sum) {
        const std::array<float, 3> bias_values{100, 200, 300};
        const std::array read_feeds{luci::Feed(bias, bias_values)};
        // A persistent tensor starts as zeros.
        check_.that(gives(reader.compute(read_feeds, std::array{sum}), floats({100, 200, 300})));
        for (int run = 0; run < kRuns; ++run) {
            const float r = static_cast<float>(run);
            const std::array<float, 3> in_values{r, r + 1, r + 2};
            const std::array write_feeds{luci::Feed(in, in_values)};
            check_.that(static_cast<bool>(writer.compute(write_feeds, std::array{written})));
            check_.that(gives(reader.compute(read_feeds, std::array{sum}),
                floats({100 + 2 * r, 202 + 2 * r, 304 + 2 * r})));
        }
    }

    static constexpr int kRuns = 8;
    static constexpr std::size_t kCapacity = 8;

    luci::Backend & backend_;  // owned by main
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const bool on_gpu = arguments.device() == luci::DeviceKind::gpu;
        auto backend = on_gpu ? luci::Backend::gpu() : luci::Backend::cpu();
        if (!backend) {
            std::fprintf(stderr, "%s\n", backend.error().message().c_str());
            return on_gpu ? 77 : 1;  // 77: skipped
        }
        CompiledGraphTest test(*backend);
        test.computes_again_in_the_same_memory();
        test.shares_a_persistent_tensor();
        test.looks_up_rows_by_integer_inputs();
        test.does_not_grow_with_the_length_of_a_chain();
        test.keeps_inputs_and_results_until_they_are_read();
        test.computes_graphs_without_own_memory();
        test.records_what_runs();
        test.sums_rows_by_their_weights();
        test.borrows_a_result_of_another_graph();
        if (!on_gpu) {
            test.refuses_to_compute_a_custom_node();
        }
        return test.exit_code();
    });
}
