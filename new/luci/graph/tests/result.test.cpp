#include <luci/graph/result.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

using luci::testing::Check;

namespace {

using luci::Error;
using luci::Result;

// A temporary Result gives no reference into itself.
static_assert(std::is_same_v<decltype(*std::declval<Result<int>>()), int>);
static_assert(std::is_same_v<decltype(std::declval<Result<int>>().error()), Error>);
static_assert(std::is_same_v<decltype(std::declval<Result<void>>().error()), Error>);

class ResultTest {
public:
    void holds_a_value() {
        constexpr std::size_t value_length = 5;  // of "value"
        Result<std::string> result = std::string("value");
        Check::succeeds(result);
        Check::that(*result == "value" && result->size() == value_length);
    }

    void holds_an_error() {
        const Result<int> result = Error("broken");
        Check::fails(result, "broken");
    }

    void reports_success_alone() {
        const Result<void> success;
        const Result<void> failure = Error("broken");
        Check::succeeds(success);
        Check::fails(failure, "broken");
    }

    void moves_a_value_that_cannot_be_copied() {
        constexpr int held = 7;
        Result<std::unique_ptr<int>> result = std::make_unique<int>(held);
        Result<std::unique_ptr<int>> moved = std::move(result);
        const std::unique_ptr<int> value = std::move(*moved);
        Check::that(value && *value == held);
    }
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return ResultTest(); },
        {
            {"holds_a_value", &ResultTest::holds_a_value},
            {"holds_an_error", &ResultTest::holds_an_error},
            {"reports_success_alone", &ResultTest::reports_success_alone},
            {"moves_a_value_that_cannot_be_copied", &ResultTest::moves_a_value_that_cannot_be_copied},
        });
}
