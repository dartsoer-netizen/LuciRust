#include <luci/graph/backend.h>
#include <luci/graph/weight_file.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using luci::testing::Check;

namespace {

using luci::Shape;
using luci::fixtures::FileType;

class WeightFileTest {
public:
    explicit WeightFileTest(const std::filesystem::path & directory)
        : path_(directory / "weights.gguf") {
        luci::fixtures::GgufFile file(luci::fixtures::FileData::pattern);
        file.number("number", stored_number);
        file.real("real", stored_real);
        file.tensor("a", FileType::f32, Shape(row_length, a_rows));
        file.tensor("b", FileType::f32, Shape(row_length));
        file.tensor("half", FileType::f16, Shape(row_length));
        Check::succeeds(file.write(path_));
    }

    void reads_typed_metadata() {
        auto file = Check::value(luci::WeightFile::open(path_));
        const auto number = Check::value(file.u32("number"));
        Check::that(number == stored_number);
        const auto wrong = file.u32("real");
        Check::fails(wrong, "the key real has a wrong type");
        const auto missing = file.f32("nothing");
        Check::fails(missing, "the key nothing is missing");
        const auto absent = file.tensor("c");
        Check::fails(absent, "the tensor c is missing");
    }

    // Two sources in one tensor, and a graph that reads it.
    void loads_a_set_that_graphs_use() {
        auto file = Check::value(luci::WeightFile::open(path_));
        auto backend = Check::value(luci::Backend::cpu());
        auto a = Check::value(file.tensor("a"));
        auto b = Check::value(file.tensor("b"));
        const std::array recipes{luci::TensorRecipe("joined", luci::ElementType::f32,
                                                    Shape(row_length, a_rows + b_rows), {a, b},
                                                    luci::Encoding::copy)};
        auto set = Check::value(backend.load(file, recipes));
        computes_with(backend, Check::value(set.find("joined")));
    }

    void refuses_a_recipe_that_is_not_filled() {
        auto file = Check::value(luci::WeightFile::open(path_));
        auto backend = Check::value(luci::Backend::cpu());
        auto b = Check::value(file.tensor("b"));
        const std::array recipes{luci::TensorRecipe("short", luci::ElementType::f32,
                                                    Shape(row_length, a_rows + b_rows), {b},
                                                    luci::Encoding::copy)};
        const auto set = backend.load(file, recipes);
        Check::fails(set, "the sources of short do not fill it");
    }

    // The first source fills the tensor, the second is left over.
    void refuses_sources_that_are_left_over() {
        refuses("long", luci::ElementType::f32, Shape(row_length), {"b", "b"}, luci::Encoding::copy,
                "the sources of long are more than it holds");
    }

    void refuses_to_quantize_a_source_that_is_not_f32() {
        refuses("small", luci::ElementType::q8_0, Shape(row_length), {"half"}, luci::Encoding::q8_0,
                "the source half of q8_0 is not f32");
    }

    void refuses_a_truncated_file() {
        constexpr std::uintmax_t cut = 64;  // bytes cut off the end
        std::filesystem::resize_file(path_, std::filesystem::file_size(path_) - cut);
        const auto file = luci::WeightFile::open(path_);
        Check::fails(file, "the file is truncated: half is not complete");
    }

private:
    void refuses(const std::string & name, luci::ElementType type, const Shape & shape,
                 const std::vector<std::string> & names, luci::Encoding encoding,
                 const std::string & message) {
        auto file = Check::value(luci::WeightFile::open(path_));
        auto backend = Check::value(luci::Backend::cpu());
        std::vector<luci::FileTensor> sources;
        sources.reserve(names.size());
        for (const std::string & source : names) {
            sources.push_back(Check::value(file.tensor(source)));
        }
        const std::array recipes{luci::TensorRecipe(name, type, shape, sources, encoding)};
        const auto set = backend.load(file, recipes);
        Check::fails(set, message);
    }

    void computes_with(luci::Backend & backend, const luci::StoredTensor & stored) {
        constexpr std::size_t capacity = 8;  // nodes of the graph
        luci::Graph graph(capacity);
        const luci::Tensor zero = graph.input(Shape(row_length));
        const luci::Tensor sum = graph.use(stored).add(zero);
        graph.result(sum);
        auto compiled = backend.compile(std::move(graph));
        const std::vector<float> zeros(row_length, 0.0f);
        auto values = Check::value(compiled->compute(std::array{luci::Feed(zero, zeros)}, std::array{sum}));
        const std::vector<std::byte> bytes = stored.read(0, stored.bytes());
        std::vector<float> expected(std::size_t{row_length} * (a_rows + b_rows));
        std::memcpy(expected.data(), bytes.data(), bytes.size());
        Check::that(std::get<std::vector<float>>(values.front()) == expected);
        // The second source follows the first one.
        Check::that(expected.at(std::size_t{row_length} * a_rows) != 0.0f);
    }

    static constexpr std::uint32_t row_length = 32;  // values of one q8_0 block
    static constexpr std::uint32_t a_rows = 2;
    static constexpr std::uint32_t b_rows = 1;
    static constexpr std::uint32_t stored_number = 7;
    static constexpr float stored_real = 0.5f;

    std::filesystem::path path_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) { return WeightFileTest(arguments.folder()); },
        {
            {"reads_typed_metadata", &WeightFileTest::reads_typed_metadata},
            {"loads_a_set_that_graphs_use", &WeightFileTest::loads_a_set_that_graphs_use},
            {"refuses_a_recipe_that_is_not_filled", &WeightFileTest::refuses_a_recipe_that_is_not_filled},
            {"refuses_sources_that_are_left_over", &WeightFileTest::refuses_sources_that_are_left_over},
            {"refuses_to_quantize_a_source_that_is_not_f32", &WeightFileTest::refuses_to_quantize_a_source_that_is_not_f32},
            {"refuses_a_truncated_file", &WeightFileTest::refuses_a_truncated_file},
        });
}
