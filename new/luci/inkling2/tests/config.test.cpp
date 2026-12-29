#include <luci/graph/weight_file.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/kernel_limits.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using luci::inkling2::Config;
using luci::inkling2::Constant;
using luci::inkling2::KernelLimits;
using luci::inkling2::Size;

using luci::fixtures::Change;

// Of the logits of the synthetic model.
constexpr std::uint32_t vocabulary_size = 1088;
// The head width that the GPU kernels take.
constexpr std::uint32_t gpu_head_width = 128;

// Reads the metadata of the synthetic model with some keys changed.
class ConfigTest {
public:
    explicit ConfigTest(const std::filesystem::path & directory)
        : path_(directory / "config.gguf") {}

    void reads_every_key() {
        const auto config = read({});
        if (!accepted(config)) {
            return;
        }
        const auto sizes = std::to_array<std::pair<Size, std::int64_t>>({
            {Size::layers, 24},             {Size::embedding, 128},
            {Size::heads, 4},               {Size::key_value_heads, 2},
            {Size::head_width, 32},         {Size::expert_width, 64},
            {Size::experts, 8},             {Size::experts_used, 2},
            {Size::vocabulary, vocabulary_size},       {Size::vocabulary_unpadded, 1024},
            {Size::sliding_window, 1024},   {Size::relative_width, 16},
            {Size::relative_extent, 1024},  {Size::taps, 4},
            {Size::block_size, 6},          {Size::log_scale_floor, 8192},
            {Size::context_length, 262144}, {Size::eos_token, 1022},
            {Size::eot_token, 1022}});
        static_assert(std::size(sizes) == static_cast<std::size_t>(Size::count));
        for (const auto & [size, value] : sizes) {
            check_.that(config->size(size) == value);
        }
        const auto constants = std::to_array<std::pair<Constant, float>>({
            {Constant::log_scale_alpha, 0.1f}, {Constant::rms_epsilon, 1e-6f},
            {Constant::qk_clip, 22.62741661f}, {Constant::relative_clip, 8.0f},
            {Constant::situ_beta, 4.0f},       {Constant::situ_linear_beta, 25.0f},
            {Constant::router_scale, 8.0f},    {Constant::logit_softcap, 30.0f}});
        static_assert(std::size(constants) == static_cast<std::size_t>(Constant::count));
        for (const auto & [constant, value] : constants) {
            check_.that(config->constant(constant) == value);
        }
        constexpr std::size_t loop_start = 6;
        constexpr std::size_t loop_end = 18;
        constexpr std::size_t loop_passes = 3;
        constexpr std::size_t loop_gate_rank = 64;
        const auto & loop = config->loop();
        check_.that(loop && loop->start() == loop_start && loop->end() == loop_end &&
                    loop->passes() == loop_passes && loop->gate_rank() == loop_gate_rank);
    }

    void refuses_missing_keys() {
        for (const std::string name :
             {"block_count", "embedding_length", "attention.head_count",
              "attention.head_count_kv", "attention.key_length", "expert_count",
              "expert_used_count", "vocab_size", "attention.sliding_window",
              "attention.relative_length", "attention.relative_extent", "shortconv.l_cache",
              "attn_res.block_size", "attention.log_scale_floor", "context_length",
              "attention.log_scale_alpha", "attention.layer_norm_rms_epsilon",
              "attention.qk_clip", "attention.relative_clip", "activation.situ_beta",
              "activation.situ_linear_beta", "expert_weights_scale", "final_logit_softcapping",
              "loop.start", "loop.end", "loop.count", "loop.gate_rank"}) {
            refuses({Change::omit(name)}, "the key inkling2_loop." + name + " is missing");
        }
        refuses({Change::omit("tokenizer.ggml.eos_token_id")},
                "the key tokenizer.ggml.eos_token_id is missing");
        refuses({Change::omit("expert_feed_forward_length")},
                "the key inkling2_loop.expert_feed_forward_length is missing");
    }

    void takes_neighbouring_keys() {
        const auto vocabulary = read({Change::omit("vocab_size_unpadded")});
        check_.that(accepted(vocabulary) &&
                    vocabulary->size(Size::vocabulary_unpadded) == vocabulary_size);
        constexpr std::uint32_t changed_eos_token = 7;
        const auto token =
            read({Change::omit("tokenizer.ggml.eot_token_id"),
                  Change::set("tokenizer.ggml.eos_token_id", changed_eos_token)});
        check_.that(accepted(token) && token->size(Size::eot_token) == changed_eos_token);
        constexpr std::uint32_t neighbour_width = 96;
        const auto width = read({Change::omit("expert_feed_forward_length"),
                                 Change::set("feed_forward_length", neighbour_width)});
        check_.that(accepted(width) && width->size(Size::expert_width) == neighbour_width);
    }

    void refuses_what_the_kernels_cannot_run() {
        constexpr std::uint32_t unsupported_taps = 5;
        constexpr std::uint32_t too_wide_relative = 17;
        constexpr std::uint32_t too_many_experts = 257;
        constexpr std::uint32_t allowed_experts = 32;
        constexpr std::uint32_t too_many_used = 17;
        constexpr std::uint32_t more_used_than_experts = 9;
        constexpr std::uint32_t vocabulary_beyond_logits = 1089;
        refuses_value("shortconv.l_cache", unsupported_taps, "the kernels take 4");
        refuses_value("attn_res.block_size", 3,
                      "24 layers make 8 blocks, the kernels mix at most 7");
        refuses_value("attention.relative_length", too_wide_relative,
                      "the kernels take at most 16");
        refuses_value("expert_count", too_many_experts, "the kernels take at most 256");
        refuses({Change::set("expert_count", allowed_experts),
                 Change::set("expert_used_count", too_many_used)},
                "the key inkling2_loop.expert_used_count is 17: the kernels take at most 16");
        refuses_value("expert_used_count", more_used_than_experts, "the model has only 8 experts");
        refuses_value("vocab_size_unpadded", vocabulary_beyond_logits, "the logits have only 1088");
        // 24 layers in blocks of 4 are 6, of 7 with a rest 4.
        for (const std::uint32_t size : {4U, 7U}) {
            check_.that(accepted(read({Change::set("attn_res.block_size", size)})));
        }
        constexpr std::uint32_t most_experts = 256;
        constexpr std::uint32_t most_experts_used = 16;
        check_.that(accepted(read({Change::set("expert_count", most_experts),
                                   Change::set("expert_used_count", most_experts_used)})));
    }

    // What loading onto a GPU asks for. Reading the metadata accepts both.
    void refuses_heads_the_gpu_cannot_run() {
        refuses_on_gpu({}, "the key inkling2_loop.attention.key_length is 32: the GPU kernels "
                           "take 128");
        refuses_on_gpu({Change::set("attention.key_length", gpu_head_width)},
                       "the key inkling2_loop.attention.head_count is 4: the GPU kernels take 3 "
                       "times head_count_kv, 6");
        constexpr std::uint32_t gpu_heads = 6;
        const auto config = read({Change::set("attention.key_length", gpu_head_width),
                                  Change::set("attention.head_count", gpu_heads)});
        check_.that(accepted(config) &&
                    static_cast<bool>(KernelLimits::check_on_gpu(*config)));
    }

    int exit_code() const { return check_.exit_code(); }

private:
    luci::Result<Config> read(std::vector<Change> changes) {
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                    luci::fixtures::FileData::zeros,
                                    luci::fixtures::Defect::none,
                                    luci::fixtures::Heads::recorded, std::move(changes));
        check_.that(static_cast<bool>(model.write(path_)));
        const auto file = luci::WeightFile::open(path_);
        if (!file) {
            return file.error();
        }
        return Config::read(*file);
    }

    bool accepted(const luci::Result<Config> & config) {
        if (!config) {
            std::cerr << config.error().message() << '\n';
            check_.that(false);
        }
        return static_cast<bool>(config);
    }

    void refuses_on_gpu(std::vector<Change> changes, const std::string & message) {
        const auto config = read(std::move(changes));
        if (!accepted(config)) {
            return;
        }
        const auto runs = KernelLimits::check_on_gpu(*config);
        check_.that(!runs && runs.error().message() == message);
    }

    void refuses(std::vector<Change> changes, const std::string & message) {
        const auto config = read(std::move(changes));
        const bool right = !config && config.error().message() == message;
        check_.that(right);
        if (!right) {
            std::cerr << "expected: " << message << "\ngot: "
                      << (config ? "a config" : config.error().message()) << '\n';
        }
    }

    void refuses_value(const std::string & name, std::uint32_t value,
                       const std::string & limit) {
        refuses({Change::set(name, value)}, "the key inkling2_loop." + name + " is " +
                                                std::to_string(value) + ": " + limit);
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
        ConfigTest test(arguments.folder());
        test.reads_every_key();
        test.refuses_missing_keys();
        test.takes_neighbouring_keys();
        test.refuses_what_the_kernels_cannot_run();
        test.refuses_heads_the_gpu_cannot_run();
        return test.exit_code();
    });
}
