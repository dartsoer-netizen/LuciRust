#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

using luci::testing::Check;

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
        Check::that(written);
        std::ifstream stream(path, std::ios::binary);
        const std::string bytes(std::istreambuf_iterator<char>(stream), {});
        std::cout << std::format("{}: {} bytes, fnv {:016x}\n", name, bytes.size(), fnv(bytes));
        Check::that(bytes.size() == size);
        Check::that(fnv(bytes) == hash);
    }

    void reports_an_unwritable_path() {
        luci::fixtures::Model model(luci::fixtures::Variant::fused);
        const auto written = model.write(directory_ / "missing" / "model.gguf");
        Check::fails(written,
                     "cannot write " + (directory_ / "missing" / "model.gguf").string());
    }

private:
    static std::uint64_t fnv(const std::string & bytes) {
        // FNV-1a of 64 bits.
        constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
        constexpr std::uint64_t prime = 1099511628211ULL;
        std::uint64_t value = offset_basis;
        for (const char byte : bytes) {
            value = (value ^ static_cast<unsigned char>(byte)) * prime;
        }
        return value;
    }

    std::filesystem::path directory_;
};

}  // namespace

// The argument is a directory for the written files.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start & arguments) { return ModelTest(arguments.folder()); },
        {
            {"writes_the_fused_file",
             [](ModelTest & test) {
                 constexpr std::size_t bytes = 13111744;
                 constexpr std::uint64_t hash = 0x5e6bff67656ac41bULL;
                 test.writes(luci::fixtures::Variant::fused, "inkling2-fused.gguf", bytes, hash);
             }},
            {"writes_the_mixed_file",
             [](ModelTest & test) {
                 constexpr std::size_t bytes = 13143232;
                 constexpr std::uint64_t hash = 0x3f636ab43415e19cULL;
                 test.writes(luci::fixtures::Variant::mixed, "inkling2-mixed.gguf", bytes, hash);
             }},
            {"reports_an_unwritable_path", &ModelTest::reports_an_unwritable_path},
        });
}
