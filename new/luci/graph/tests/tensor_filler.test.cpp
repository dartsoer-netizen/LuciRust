// The recipes that TensorFiller refuses.
#include <luci/graph/backend.h>
#include <luci/graph/weight_file.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <array>
#include <cstdint>
#include <filesystem>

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
        check_.that(static_cast<bool>(file.write(path_)));
    }

    void refuses_a_q8_0_target_smaller_than_a_source_row() { refuses(Shape(target_row)); }

    // It holds as many elements as the source, in rows of another length.
    void refuses_a_q8_0_target_with_another_row_length() {
        refuses(Shape(target_row, source_row / target_row * source_rows));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void refuses(const Shape & shape) {
        auto file = luci::WeightFile::open(path_);
        auto backend = luci::Backend::cpu();
        if (!file || !backend) {
            return check_.that(false);
        }
        const auto rows = file->tensor("rows");
        if (!rows) {
            return check_.that(false);
        }
        const std::array recipes{luci::TensorRecipe("target", luci::ElementType::q8_0, shape,
                                                    {*rows}, luci::Encoding::q8_0)};
        const auto set = backend->load(*file, recipes);
        check_.that(!set && set.error().message() ==
                                "the rows of rows are not as long as those of target");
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
        TensorFillerTest test(arguments.folder());
        test.refuses_a_q8_0_target_smaller_than_a_source_row();
        test.refuses_a_q8_0_target_with_another_row_length();
        return test.exit_code();
    });
}
