#include <luci/graph/result.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <memory>
#include <string>
#include <type_traits>
#include <utility>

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
        Result<std::string> result = std::string("value");
        check_.that(static_cast<bool>(result));
        check_.that(*result == "value" && result->size() == 5);
    }

    void holds_an_error() {
        const Result<int> result = Error("broken");
        check_.that(!result);
        check_.that(result.error().message() == "broken");
    }

    void reports_success_alone() {
        const Result<void> success;
        const Result<void> failure = Error("broken");
        check_.that(static_cast<bool>(success));
        check_.that(!failure && failure.error().message() == "broken");
    }

    void moves_a_value_that_cannot_be_copied() {
        Result<std::unique_ptr<int>> result = std::make_unique<int>(7);
        Result<std::unique_ptr<int>> moved = std::move(result);
        const std::unique_ptr<int> value = std::move(*moved);
        check_.that(value && *value == 7);
    }

    int exit_code() const { return check_.exit_code(); }

private:
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        ResultTest test;
        test.holds_a_value();
        test.holds_an_error();
        test.reports_success_alone();
        test.moves_a_value_that_cannot_be_copied();
        return test.exit_code();
    });
}
