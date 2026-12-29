#include <luci/inkling2/cache_size.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <vector>

using luci::testing::Check;

namespace {

using luci::inkling2::CacheSettings;
using luci::inkling2::CacheSize;
using luci::inkling2::Config;
using luci::inkling2::Fit;
using luci::inkling2::KvType;
using luci::inkling2::LoopSchedule;
using luci::inkling2::Size;
using luci::inkling2::Window;

constexpr std::size_t reserve = std::size_t{9} << 29U;  // 4.5 GiB
// Two global states, Hk 2, D 32: a Q8_0 row of 32 values is 34 bytes, so one
// token takes 2 states * 2 (K, V) * 2 heads * 34 = 272 bytes.
constexpr std::size_t per_token = 272;

constexpr std::uint32_t head_width = 32;
constexpr std::uint32_t sliding_window = 1024;
constexpr std::uint32_t long_context_length = 262144;
constexpr std::int64_t chunk = 512;
// The most tokens taken from the context length without a configured value.
constexpr std::int64_t longest_default_ctx = 65536;
// The fewest tokens that a fit to the memory gives.
constexpr std::int64_t fitted_floor = 4096;
// The memory beside the reserve holds this many tokens.
constexpr std::size_t tokens_that_fit = 10000;

class CacheSizeTest {
public:
    void keeps_the_configured_value() {
        constexpr std::int64_t configured_ctx = 12345;
        const CacheSettings settings(chunk, KvType::q8_0, Fit::off, configured_ctx);
        Check::that(size(long_context_length, settings, 0).max_ctx() == configured_ctx);
    }

    void takes_the_context_length() {
        constexpr std::uint32_t short_context_length = 10000;
        constexpr std::int64_t ctx_without_length = 32768;
        const CacheSettings unset(chunk, KvType::q8_0, Fit::off);
        Check::that(size(long_context_length, unset, 0).max_ctx() == longest_default_ctx);
        Check::that(size(short_context_length, unset, 0).max_ctx() == short_context_length);
        Check::that(size(0, unset, 0).max_ctx() == ctx_without_length);
    }

    void fits_the_memory() {
        const CacheSettings fit(chunk, KvType::q8_0, Fit::to_memory);
        // 10000 tokens fit: 39 * 256 = 9984.
        constexpr std::int64_t fitted_ctx = 9984;
        const std::size_t memory = reserve + per_token * tokens_that_fit;
        Check::that(size(long_context_length, fit, memory).max_ctx() == fitted_ctx);
        // More fit than are wanted: 65536.
        constexpr std::size_t more_than_wanted = 70000;
        Check::that(size(long_context_length, fit, reserve + per_token * more_than_wanted)
                        .max_ctx() == longest_default_ctx);
        // F16 rows are 64 bytes, 512 per token: 5312 tokens, 20 * 256 = 5120.
        constexpr std::int64_t fitted_f16_ctx = 5120;
        const CacheSettings wide(chunk, KvType::f16, Fit::to_memory);
        Check::that(size(long_context_length, wide, memory).max_ctx() == fitted_f16_ctx);
    }

    void has_floors_and_rounds() {
        const CacheSettings fit(chunk, KvType::q8_0, Fit::to_memory);
        constexpr std::size_t too_few_tokens = 100;
        Check::that(size(long_context_length, fit, reserve + per_token * too_few_tokens)
                        .max_ctx() == fitted_floor);
        Check::that(size(long_context_length, fit, reserve - 1).max_ctx() == fitted_floor);
        // 6000 / 256 = 23, 23 * 256 = 5888.
        constexpr std::int64_t rounded_ctx = 5888;
        const std::size_t memory = reserve + per_token * tokens_that_fit;
        const CacheSettings small(chunk, KvType::q8_0, Fit::to_memory, 6000);
        Check::that(size(long_context_length, small, memory).max_ctx() == rounded_ctx);
        // The floor of the fit is above a small configured value, as in old.
        constexpr std::int64_t least_ctx = 2048;
        const CacheSettings tiny(chunk, KvType::q8_0, Fit::to_memory, 1000);
        Check::that(size(long_context_length, tiny, memory).max_ctx() == fitted_floor);
        const CacheSettings unfitted(chunk, KvType::q8_0, Fit::off, 1000);
        Check::that(size(long_context_length, unfitted, 0).max_ctx() == least_ctx);
    }

    void sizes_the_sliding_ring() {
        // 1024 + max(512, 1536) + 8 and 1024 + 2000 + 8.
        constexpr std::int64_t long_chunk = 2000;
        constexpr std::int64_t ring_of_least_chunk = 2568;
        constexpr std::int64_t ring_of_long_chunk = 3032;
        Check::that(size(0, {chunk, KvType::q8_0, Fit::off}, 0).sliding() == ring_of_least_chunk);
        Check::that(size(0, {long_chunk, KvType::q8_0, Fit::off}, 0).sliding() ==
                    ring_of_long_chunk);
    }

private:
    // Four layers, the last two global.
    static CacheSize size(std::uint32_t context_length, const CacheSettings & settings,
                          std::size_t free_memory) {
        Config::Sizes sizes{};
        sizes.at(static_cast<std::size_t>(Size::head_width)) = head_width;
        sizes.at(static_cast<std::size_t>(Size::key_value_heads)) = 2;
        sizes.at(static_cast<std::size_t>(Size::sliding_window)) = sliding_window;
        sizes.at(static_cast<std::size_t>(Size::context_length)) = context_length;
        const Config config(sizes, {},
                            {Window::sliding, Window::sliding, Window::global, Window::global});
        return CacheSize(config, LoopSchedule::single(4), settings, free_memory);
    }

};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return CacheSizeTest(); },
        {
            {"keeps_the_configured_value", &CacheSizeTest::keeps_the_configured_value},
            {"takes_the_context_length", &CacheSizeTest::takes_the_context_length},
            {"fits_the_memory", &CacheSizeTest::fits_the_memory},
            {"has_floors_and_rounds", &CacheSizeTest::has_floors_and_rounds},
            {"sizes_the_sliding_ring", &CacheSizeTest::sizes_the_sliding_ring},
        });
}
