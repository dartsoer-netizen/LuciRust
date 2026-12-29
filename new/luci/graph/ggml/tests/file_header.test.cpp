#include <luci/graph/ggml/file_header.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <filesystem>
#include <vector>

using luci::testing::Check;

namespace {

class FileHeaderTest {
public:
    explicit FileHeaderTest(const std::filesystem::path & directory)
        : path_(directory / "header.gguf") {
        luci::fixtures::GgufFile file;
        file.integers("positive", {3, 0});
        file.integers("negative", {3, -1});
        Check::succeeds(file.write(path_));
    }

    void refuses_a_negative_integer() {
        const auto header = Check::value(luci::ggml::FileHeader::open(path_));
        const auto positive = Check::value(header.u32s("positive"));
        Check::that(positive == std::vector<std::uint32_t>{3, 0});
        const auto negative = header.u32s("negative");
        Check::fails(negative, "the key negative holds a negative integer");
    }

private:
    std::filesystem::path path_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) { return FileHeaderTest(arguments.folder()); },
        {
            {"refuses_a_negative_integer", &FileHeaderTest::refuses_a_negative_integer},
        });
}
