#include <luci/inkling2/kernel_limits.h>

#include <string>

namespace luci::inkling2 {
namespace {

// The message about one key and its value.
class Refusal {
public:
    explicit Refusal(const Config & config) : config_(config) {}

    Error of(Size size, const std::string & limit) const {
        return Error("the key " + config_.key(size) + " is " +
                     std::to_string(config_.size(size)) + ": " + limit);
    }

private:
    const Config & config_;  // borrowed for the time of the check
};

}  // namespace

Result<void> KernelLimits::check(const Config & config) {
    const Refusal refusal(config);
    if (config.size(Size::taps) != taps) {
        return refusal.of(Size::taps, "the kernels take " + std::to_string(taps));
    }
    // A layer mixes the blocks of the layers before it, one for every started
    // block_size layers. A core pass starts again from the blocks before it.
    const std::int64_t layers = config.size(Size::layers);
    const std::int64_t block_size = config.size(Size::block_size);
    const std::int64_t blocks = layers / block_size + (layers % block_size == 0 ? 0 : 1);
    if (blocks > most_mixed_blocks) {
        return refusal.of(Size::block_size, std::to_string(layers) + " layers make " +
                                                std::to_string(blocks) +
                                                " blocks, the kernels mix at most " +
                                                std::to_string(most_mixed_blocks));
    }
    if (config.size(Size::relative_width) > most_relative_width) {
        return refusal.of(Size::relative_width, "the kernels take at most " +
                                                    std::to_string(most_relative_width));
    }
    if (config.size(Size::experts) > most_experts) {
        return refusal.of(Size::experts,
                          "the kernels take at most " + std::to_string(most_experts));
    }
    if (config.size(Size::experts_used) > most_experts_used) {
        return refusal.of(Size::experts_used,
                          "the kernels take at most " + std::to_string(most_experts_used));
    }
    // The top-k kernels give the id E, which no expert has, once all are chosen.
    if (config.size(Size::experts_used) > config.size(Size::experts)) {
        return refusal.of(Size::experts_used, "the model has only " +
                                                  std::to_string(config.size(Size::experts)) +
                                                  " experts");
    }
    // inkling2_softcap_slice_kernel reads this many logits from each row.
    if (config.size(Size::vocabulary_unpadded) > config.size(Size::vocabulary)) {
        return refusal.of(Size::vocabulary_unpadded,
                          "the logits have only " + std::to_string(config.size(Size::vocabulary)));
    }
    return {};
}

Result<void> KernelLimits::check_on_gpu(const Config & config) {
    const Refusal refusal(config);
    if (config.size(Size::head_width) != head_width) {
        return refusal.of(Size::head_width,
                          "the GPU kernels take " + std::to_string(head_width));
    }
    const std::int64_t queries = queries_per_key * config.size(Size::key_value_heads);
    if (config.size(Size::heads) != queries) {
        return refusal.of(Size::heads, "the GPU kernels take " +
                                           std::to_string(queries_per_key) +
                                           " times head_count_kv, " + std::to_string(queries));
    }
    return {};
}

}  // namespace luci::inkling2
