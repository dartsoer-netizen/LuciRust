#include <luci/graph/ggml/file_header.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/gguf_writer/file_writer.h>

#include <filesystem>
#include <vector>

namespace {

class FileHeaderTest {
public:
    explicit FileHeaderTest(const std::filesystem::path & directory)
        : path_(directory / "header.gguf") {
        luci::fixtures::GgufFile file;
        file.integers("positive", {3, 0});
        file.integers("negative", {3, -1});
        check_.that(static_cast<bool>(file.write(path_)));
    }

    void refuses_a_negative_integer() {
        const auto header = luci::ggml::FileHeader::open(path_);
        check_.that(static_cast<bool>(header));
        if (!header) {
            return;
        }
        const auto positive = header->u32s("positive");
        check_.that(positive && *positive == std::vector<std::uint32_t>{3, 0});
        const auto negative = header->u32s("negative");
        check_.that(!negative && negative.error().message() ==
                                     "the key negative holds a negative integer");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    std::filesystem::path path_;
    luci::testing::Check check_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        FileHeaderTest test(arguments.folder());
        test.refuses_a_negative_integer();
        return test.exit_code();
    });
}
