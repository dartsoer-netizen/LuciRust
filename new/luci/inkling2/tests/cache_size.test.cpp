#include <luci/inkling2/cache_size.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <vector>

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

class CacheSizeTest {
public:
    void keeps_the_configured_value() {
        check_.that(size(262144, {512, KvType::q8_0, Fit::off, 12345}, 0).max_ctx() == 12345);
    }

    void takes_the_context_length() {
        const CacheSettings unset(512, KvType::q8_0, Fit::off);
        check_.that(size(262144, unset, 0).max_ctx() == 65536);
        check_.that(size(10000, unset, 0).max_ctx() == 10000);
        check_.that(size(0, unset, 0).max_ctx() == 32768);
    }

    void fits_the_memory() {
        const CacheSettings fit(512, KvType::q8_0, Fit::to_memory);
        // 10000 tokens fit: 39 * 256 = 9984.
        check_.that(size(262144, fit, reserve + per_token * 10000).max_ctx() == 9984);
        // More fit than are wanted: 65536.
        check_.that(size(262144, fit, reserve + per_token * 70000).max_ctx() == 65536);
        // F16 rows are 64 bytes, 512 per token: 5312 tokens, 20 * 256 = 5120.
        const CacheSettings wide(512, KvType::f16, Fit::to_memory);
        check_.that(size(262144, wide, reserve + per_token * 10000).max_ctx() == 5120);
    }

    void has_floors_and_rounds() {
        const CacheSettings fit(512, KvType::q8_0, Fit::to_memory);
        check_.that(size(262144, fit, reserve + per_token * 100).max_ctx() == 4096);
        check_.that(size(262144, fit, reserve - 1).max_ctx() == 4096);
        // 6000 / 256 = 23, 23 * 256 = 5888.
        const CacheSettings small(512, KvType::q8_0, Fit::to_memory, 6000);
        check_.that(size(262144, small, reserve + per_token * 10000).max_ctx() == 5888);
        // The floor of the fit is above a small configured value, as in old.
        const CacheSettings tiny(512, KvType::q8_0, Fit::to_memory, 1000);
        check_.that(size(262144, tiny, reserve + per_token * 10000).max_ctx() == 4096);
        const CacheSettings unfitted(512, KvType::q8_0, Fit::off, 1000);
        check_.that(size(262144, unfitted, 0).max_ctx() == 2048);
    }

    void sizes_the_sliding_ring() {
        // 1024 + max(512, 1536) + 8 and 1024 + 2000 + 8.
        check_.that(size(0, {512, KvType::q8_0, Fit::off}, 0).sliding() == 2568);
        check_.that(size(0, {2000, KvType::q8_0, Fit::off}, 0).sliding() == 3032);
    }

    int exit_code() const { return check_.exit_code(); }

private:
    // Four layers, the last two global.
    static CacheSize size(std::uint32_t context_length, const CacheSettings & settings,
                          std::size_t free_memory) {
        Config::Sizes sizes{};
        sizes.at(static_cast<std::size_t>(Size::head_width)) = 32;
        sizes.at(static_cast<std::size_t>(Size::key_value_heads)) = 2;
        sizes.at(static_cast<std::size_t>(Size::sliding_window)) = 1024;
        sizes.at(static_cast<std::size_t>(Size::context_length)) = context_length;
        const Config config(sizes, {},
                            {Window::sliding, Window::sliding, Window::global, Window::global});
        return CacheSize(config, LoopSchedule::single(4), settings, free_memory);
    }

    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        CacheSizeTest test;
        test.keeps_the_configured_value();
        test.takes_the_context_length();
        test.fits_the_memory();
        test.has_floors_and_rounds();
        test.sizes_the_sliding_ring();
        return test.exit_code();
    });
}
