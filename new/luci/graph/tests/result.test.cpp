#include <luci/graph/result.h>
#include <luci/testing/check.h>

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

// Neither copied nor moved: a Result that borrows it can only point at it.
class Pinned {
public:
    Pinned() = default;
    Pinned(const Pinned &) = delete;
    Pinned & operator=(const Pinned &) = delete;
    Pinned(Pinned &&) = delete;
    Pinned & operator=(Pinned &&) = delete;
    ~Pinned() = default;

    const std::string & text() const { return text_; }
    void write(const std::string & text) { text_ = text; }

private:
    std::string text_;
};

static_assert(std::is_same_v<decltype(*std::declval<Result<Pinned &>>()), Pinned &>);
static_assert(std::is_same_v<decltype(std::declval<Result<Pinned &>>().error()), Error>);
// A temporary cannot be borrowed.
static_assert(!std::is_constructible_v<Result<const std::string &>, std::string>);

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

    void borrows_an_object() {
        Pinned owned;
        const Result<Pinned &> result = owned;
        check_.that(static_cast<bool>(result));
        check_.that(&*result == &owned);
        result->write("written");
        check_.that(owned.text() == "written");
    }

    void holds_the_error_of_an_object() {
        const Result<Pinned &> result = Error("broken");
        check_.that(!result);
        check_.that(result.error().message() == "broken");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    luci::testing::Check check_;
};

}  // namespace

int main() {
    ResultTest test;
    test.holds_a_value();
    test.holds_an_error();
    test.reports_success_alone();
    test.moves_a_value_that_cannot_be_copied();
    test.borrows_an_object();
    test.holds_the_error_of_an_object();
    return test.exit_code();
}
