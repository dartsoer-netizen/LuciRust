// Writes the files that the tests of the C interface and of app/ read, so that
// they need no second copy of ggml: the synthetic model as
// model.gguf and, for the GPU, a prompt as prompt.txt and the greedy tokens of
// LinearDecoder for it as expected.txt. The settings are those of these tests.
#include <luci/c_api/tests/prompt.h>
#include <luci/graph/backend.h>
#include <luci/inkling2/engine.h>
#include <luci/inkling2/linear_decoder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <utility>
#include <vector>

namespace {

using luci::c_api_tests::Prompt;
using luci::testing::Check;

class Reference {
public:
    explicit Reference(std::filesystem::path directory) : directory_(std::move(directory)) {}

    void model() const {
        std::filesystem::create_directories(directory_);
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                    luci::fixtures::FileData::finite,
                                    luci::fixtures::Defect::none,
                                    luci::fixtures::Heads::computable);
        Check::succeeds(model.write(directory_ / "model.gguf"));
    }

    void tokens() const {
        using namespace luci::inkling2;
        luci::Backend backend = Check::value(luci::Backend::gpu());
        const CacheSettings settings(Prompt::chunk, KvType::q8_0, Fit::off, Prompt::context);
        Engine engine =
            Check::value(Engine::load(std::move(backend), directory_ / "model.gguf", settings));
        const std::vector<std::int32_t> ids = Prompt::ids();
        LinearDecoder decoder = LinearDecoder::start(engine);
        std::vector<std::int32_t> greedy{Check::value(decoder.prefill(ids))};
        while (greedy.size() < generated) {
            greedy.push_back(Check::value(decoder.decode(greedy.back())));
        }
        write("prompt.txt", ids);
        write("expected.txt", greedy);
    }

private:
    static constexpr std::size_t generated = 7;

    // The ids on one line, separated by commas.
    void write(const char * name, const std::vector<std::int32_t> & ids) const {
        std::ofstream file(directory_ / name);
        const char * separator = "";
        for (const std::int32_t id : ids) {
            file << separator << id;
            separator = ",";
        }
        file << '\n';
        file.close();
        if (!file) {
            Check::fail(std::format("cannot write {}", name));
        }
    }

    std::filesystem::path directory_;
};

}  // namespace

// Arguments: the directory and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::allowed);
    std::vector<luci::testing::Case<Reference>> cases{{"model", &Reference::model}};
    if (start.device() == luci::DeviceKind::gpu) {
        cases.emplace_back("tokens", &Reference::tokens);
    }
    return start.run([](const Start & arguments) { return Reference(arguments.folder()); },
                     std::move(cases));
}
