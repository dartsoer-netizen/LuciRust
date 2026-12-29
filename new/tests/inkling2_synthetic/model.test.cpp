#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

class ModelTest {
public:
    explicit ModelTest(const std::filesystem::path & directory) : directory_(directory) {}

    // `hash` is of the file that the writer of the old engine's graph test
    // makes: the same metadata, tensor list and data, byte for byte.
    void writes(luci::fixtures::Variant variant, const std::string & name, std::size_t size,
                std::uint64_t hash) {
        const auto path = directory_ / name;
        luci::fixtures::Model model(variant);
        const bool written = !!model.write(path);
        check_.that(written);
        std::ifstream stream(path, std::ios::binary);
        const std::string bytes(std::istreambuf_iterator<char>(stream), {});
        std::printf("%s: %zu bytes, fnv %016llx\n", name.c_str(), bytes.size(),
                    static_cast<unsigned long long>(fnv(bytes)));
        check_.that(bytes.size() == size);
        check_.that(fnv(bytes) == hash);
    }

    void reports_an_unwritable_path() {
        luci::fixtures::Model model(luci::fixtures::Variant::fused);
        const auto written = model.write(directory_ / "missing" / "model.gguf");
        check_.that(!written && !written.error().message().empty());
    }

    int exit_code() const { return check_.exit_code(); }

private:
    static std::uint64_t fnv(const std::string & bytes) {
        std::uint64_t value = 14695981039346656037ULL;
        for (const char byte : bytes) {
            value = (value ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
        }
        return value;
    }

    std::filesystem::path directory_;
    luci::testing::Check check_;
};

}  // namespace

// The argument is a directory for the written files.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        ModelTest test(arguments.folder());
        test.writes(luci::fixtures::Variant::fused, "inkling2-fused.gguf", 13111744,
                    0x5e6bff67656ac41bULL);
        test.writes(luci::fixtures::Variant::mixed, "inkling2-mixed.gguf", 13143232,
                    0x3f636ab43415e19cULL);
        test.reports_an_unwritable_path();
        return test.exit_code();
    });
}
