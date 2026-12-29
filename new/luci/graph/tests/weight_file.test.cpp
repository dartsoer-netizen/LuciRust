#include <luci/graph/backend.h>
#include <luci/graph/weight_file.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using luci::Shape;
using luci::fixtures::FileType;

class WeightFileTest {
public:
    explicit WeightFileTest(const std::filesystem::path & directory)
        : path_(directory / "weights.gguf") {
        luci::fixtures::GgufFile file(luci::fixtures::FileData::pattern);
        file.number("number", 7);
        file.real("real", 0.5f);
        file.tensor("a", FileType::f32, Shape(32, 2));
        file.tensor("b", FileType::f32, Shape(32));
        file.tensor("half", FileType::f16, Shape(32));
        check_.that(static_cast<bool>(file.write(path_)));
    }

    void reads_typed_metadata() {
        auto file = luci::WeightFile::open(path_);
        check_.that(static_cast<bool>(file));
        if (!file) {
            return;
        }
        const auto number = file->u32("number");
        check_.that(number && *number == 7);
        const auto wrong = file->u32("real");
        check_.that(!wrong && wrong.error().message() == "the key real has a wrong type");
        const auto missing = file->f32("nothing");
        check_.that(!missing && missing.error().message() == "the key nothing is missing");
        const auto absent = file->tensor("c");
        check_.that(!absent && absent.error().message() == "the tensor c is missing");
    }

    // Two sources in one tensor, and a graph that reads it.
    void loads_a_set_that_graphs_use() {
        auto file = luci::WeightFile::open(path_);
        auto backend = luci::Backend::cpu();
        check_.that(file && backend);
        if (!file || !backend) {
            return;
        }
        auto a = file->tensor("a");
        auto b = file->tensor("b");
        check_.that(a && b);
        if (!a || !b) {
            return;
        }
        const std::array recipes{luci::TensorRecipe("joined", luci::ElementType::f32,
                                                    Shape(32, 3), {*a, *b}, luci::Encoding::copy)};
        auto set = backend->load(*file, recipes);
        check_.that(static_cast<bool>(set));
        if (!set) {
            return;
        }
        const auto joined = set->find("joined");
        check_.that(joined.has_value());
        if (joined) {
            computes_with(*backend, *joined);
        }
    }

    void refuses_a_recipe_that_is_not_filled() {
        auto file = luci::WeightFile::open(path_);
        auto backend = luci::Backend::cpu();
        if (!file || !backend) {
            return check_.that(false);
        }
        auto b = file->tensor("b");
        const std::array recipes{luci::TensorRecipe("short", luci::ElementType::f32,
                                                    Shape(32, 3), {*b}, luci::Encoding::copy)};
        const auto set = backend->load(*file, recipes);
        check_.that(!set && set.error().message() == "the sources of short do not fill it");
    }

    // The first source fills the tensor, the second is left over.
    void refuses_sources_that_are_left_over() {
        refuses("long", luci::ElementType::f32, Shape(32), {"b", "b"}, luci::Encoding::copy,
                "the sources of long are more than it holds");
    }

    void refuses_to_quantize_a_source_that_is_not_f32() {
        refuses("small", luci::ElementType::q8_0, Shape(32), {"half"}, luci::Encoding::q8_0,
                "the source half of q8_0 is not f32");
    }

    void refuses_a_truncated_file() {
        std::filesystem::resize_file(path_, std::filesystem::file_size(path_) - 64);
        const auto file = luci::WeightFile::open(path_);
        check_.that(!file && file.error().message().starts_with("the file is truncated"));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void refuses(const std::string & name, luci::ElementType type, const Shape & shape,
                 const std::vector<std::string> & names, luci::Encoding encoding,
                 const std::string & message) {
        auto file = luci::WeightFile::open(path_);
        auto backend = luci::Backend::cpu();
        if (!file || !backend) {
            return check_.that(false);
        }
        std::vector<luci::FileTensor> sources;
        for (const std::string & source : names) {
            auto tensor = file->tensor(source);
            if (!tensor) {
                return check_.that(false);
            }
            sources.push_back(*tensor);
        }
        const std::array recipes{luci::TensorRecipe(name, type, shape, sources, encoding)};
        const auto set = backend->load(*file, recipes);
        check_.that(!set && set.error().message() == message);
    }

    void computes_with(luci::Backend & backend, const luci::StoredTensor & stored) {
        luci::Graph graph(8);
        const luci::Tensor zero = graph.input(Shape(32));
        const luci::Tensor sum = graph.use(stored).add(zero);
        graph.result(sum);
        auto compiled = backend.compile(std::move(graph));
        const std::vector<float> zeros(32, 0.0f);
        auto values = compiled->compute(std::array{luci::Feed(zero, zeros)}, std::array{sum});
        const std::vector<std::byte> bytes = stored.read(0, stored.bytes());
        std::vector<float> expected(96);
        std::memcpy(expected.data(), bytes.data(), bytes.size());
        check_.that(values && std::get<std::vector<float>>(values->front()) == expected);
        // The second source follows the first one.
        check_.that(expected.at(64) != 0.0f);
    }

    std::filesystem::path path_;
    luci::testing::Check check_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        WeightFileTest test(arguments.folder());
        test.reads_typed_metadata();
        test.loads_a_set_that_graphs_use();
        test.refuses_a_recipe_that_is_not_filled();
        test.refuses_sources_that_are_left_over();
        test.refuses_to_quantize_a_source_that_is_not_f32();
        test.refuses_a_truncated_file();
        return test.exit_code();
    });
}
