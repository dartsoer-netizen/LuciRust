#include <luci/graph/weight_file.h>
#include <luci/inkling2/config.h>
#include <luci/testing/check.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstdio>
#include <filesystem>
#include <utility>

namespace {

using luci::inkling2::Config;
using luci::inkling2::Constant;
using luci::inkling2::Size;

// A file without the optional keys gets the defaults of spec section 1.
class DefaultsTest {
public:
    explicit DefaultsTest(const std::filesystem::path & directory)
        : path_(directory / "defaults.gguf") {}

    void run() {
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                    luci::fixtures::FileData::zeros,
                                    luci::fixtures::Defect::no_optional_keys);
        check_.that(static_cast<bool>(model.write(path_)));
        const auto file = luci::WeightFile::open(path_);
        check_.that(static_cast<bool>(file));
        if (!file) {
            return;
        }
        const auto config = Config::read(*file);
        if (!config) {
            std::fprintf(stderr, "%s\n", config.error().message().c_str());
            check_.that(false);
            return;
        }
        sizes(*config);
        constants(*config);
        loop(*config);
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void sizes(const Config & config) {
        const std::pair<Size, std::int64_t> expected[] = {
            {Size::layers, 24},             {Size::embedding, 2304},
            {Size::heads, 24},              {Size::key_value_heads, 8},
            {Size::head_width, 128},        {Size::expert_width, 1152},
            {Size::experts, 128},           {Size::experts_used, 8},
            {Size::vocabulary, 201024},     {Size::vocabulary_unpadded, 201024},
            {Size::sliding_window, 1024},   {Size::relative_width, 16},
            {Size::relative_extent, 1024},  {Size::taps, 4},
            {Size::block_size, 6},          {Size::log_scale_floor, 8192},
            {Size::context_length, 262144}, {Size::eos_token, 200006},
            {Size::eot_token, 200006}};
        static_assert(std::size(expected) == static_cast<std::size_t>(Size::count));
        for (const auto & [size, value] : expected) {
            check_.that(config.size(size) == value);
        }
    }

    void constants(const Config & config) {
        const std::pair<Constant, float> expected[] = {
            {Constant::log_scale_alpha, 0.1f}, {Constant::rms_epsilon, 1e-6f},
            {Constant::qk_clip, 22.62741661f}, {Constant::relative_clip, 8.0f},
            {Constant::situ_beta, 4.0f},       {Constant::situ_linear_beta, 25.0f},
            {Constant::router_scale, 8.0f},    {Constant::logit_softcap, 30.0f}};
        static_assert(std::size(expected) == static_cast<std::size_t>(Constant::count));
        for (const auto & [constant, value] : expected) {
            check_.that(config.constant(constant) == value);
        }
    }

    void loop(const Config & config) {
        const auto & range = config.loop();
        check_.that(range && range->start() == 6 && range->end() == 18 &&
                    range->passes() == 3 && range->gate_rank() == 64);
    }

    std::filesystem::path path_;
    luci::testing::Check check_;
};

}  // namespace

// The argument is a directory for the written file.
int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    DefaultsTest test(argv[1]);
    test.run();
    return test.exit_code();
}
