// Writes the files that the tests of app/ read: the synthetic model as
// model.gguf and, for the GPU, a prompt as prompt.txt and the greedy tokens of
// LinearDecoder for it as expected.txt. The settings are those of app/tests.
#include <luci/graph/backend.h>
#include <luci/inkling2/engine.h>
#include <luci/inkling2/linear_decoder.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using luci::Result;

class Reference {
public:
    explicit Reference(std::filesystem::path directory) : directory_(std::move(directory)) {}

    Result<void> model() const {
        std::filesystem::create_directories(directory_);
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                    luci::fixtures::FileData::finite,
                                    luci::fixtures::Defect::none,
                                    luci::fixtures::Heads::computable);
        return model.write(directory_ / "model.gguf");
    }

    Result<void> tokens() const {
        using namespace luci::inkling2;
        Result<luci::Backend> backend = luci::Backend::gpu();
        if (!backend) {
            return backend.error();
        }
        const CacheSettings settings(chunk, KvType::q8_0, Fit::off, context);
        Result<Engine> engine =
            Engine::load(std::move(*backend), directory_ / "model.gguf", settings);
        if (!engine) {
            return std::move(engine).error();
        }
        const std::vector<std::int32_t> ids = prompt();
        LinearDecoder decoder = LinearDecoder::start(*engine);
        std::vector<std::int32_t> greedy;
        Result<std::int32_t> next = decoder.prefill(ids);
        while (next && greedy.size() + 1 < generated) {
            greedy.push_back(*next);
            next = decoder.decode(*next);
        }
        if (!next) {
            return next.error();
        }
        greedy.push_back(*next);
        const Result<void> written = write("prompt.txt", ids);
        return written ? write("expected.txt", greedy) : written;
    }

private:
    static constexpr std::int32_t context = 2048;
    static constexpr std::int32_t chunk = 512;
    // The vocabulary of the synthetic model.
    static constexpr std::int32_t vocabulary = 1024;
    // Two chunks and a remainder.
    static constexpr std::size_t prompt_tokens = 1100;
    static constexpr std::size_t generated = 7;

    static std::vector<std::int32_t> prompt() {
        std::vector<std::int32_t> ids;
        ids.reserve(prompt_tokens);
        for (std::size_t i = 0; i < prompt_tokens; ++i) {
            const auto step = static_cast<std::int32_t>(i);
            ids.push_back((step * 39 + step * step % 11) % vocabulary);
        }
        return ids;
    }

    // The ids on one line, separated by commas.
    Result<void> write(const char * name, const std::vector<std::int32_t> & ids) const {
        std::ofstream file(directory_ / name);
        const char * separator = "";
        for (const std::int32_t id : ids) {
            file << separator << id;
            separator = ",";
        }
        file << '\n';
        file.close();
        if (!file) {
            return luci::Error(std::string("cannot write ") + name);
        }
        return {};
    }

    std::filesystem::path directory_;
};

}  // namespace

// Arguments: the directory and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const Reference reference(arguments.folder());
        Result<void> done = reference.model();
        if (done && arguments.device() == luci::DeviceKind::gpu) {
            done = reference.tokens();
        }
        if (!done) {
            std::cerr << done.error().message() << '\n';
            return 1;
        }
        return 0;
    });
}
