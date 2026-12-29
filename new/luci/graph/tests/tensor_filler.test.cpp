// The recipes that TensorFiller refuses.
#include <luci/graph/backend.h>
#include <luci/graph/weight_file.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <array>
#include <cstdint>
#include <filesystem>

using luci::testing::Check;

namespace {

using luci::Shape;

// The source holds `source_rows` rows of `source_row` values.
constexpr std::int64_t source_row = 64;
constexpr std::int64_t source_rows = 4;
// One block of q8_0: shorter than a source row.
constexpr std::int64_t target_row = 32;

class TensorFillerTest {
public:
    explicit TensorFillerTest(const std::filesystem::path & directory)
        : path_(directory / "rows.gguf") {
        luci::fixtures::GgufFile file(luci::fixtures::FileData::pattern);
        file.tensor("rows", luci::fixtures::FileType::f32, Shape(source_row, source_rows));
        Check::succeeds(file.write(path_));
    }

    void refuses_a_q8_0_target_smaller_than_a_source_row() { refuses(Shape(target_row)); }

    // It holds as many elements as the source, in rows of another length.
    void refuses_a_q8_0_target_with_another_row_length() {
        refuses(Shape(target_row, source_row / target_row * source_rows));
    }

private:
    void refuses(const Shape & shape) {
        auto file = Check::value(luci::WeightFile::open(path_));
        auto backend = Check::value(luci::Backend::cpu());
        const auto rows = Check::value(file.tensor("rows"));
        const std::array recipes{luci::TensorRecipe("target", luci::ElementType::q8_0, shape,
                                                    {rows}, luci::Encoding::q8_0)};
        const auto set = backend.load(file, recipes);
        Check::fails(set, "the rows of rows are not as long as those of target");
    }

    std::filesystem::path path_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) { return TensorFillerTest(arguments.folder()); },
        {
            {"refuses_a_q8_0_target_smaller_than_a_source_row", &TensorFillerTest::refuses_a_q8_0_target_smaller_than_a_source_row},
            {"refuses_a_q8_0_target_with_another_row_length", &TensorFillerTest::refuses_a_q8_0_target_with_another_row_length},
        });
}
