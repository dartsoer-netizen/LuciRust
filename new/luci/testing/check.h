#pragma once

#include <luci/graph/result.h>
#include <luci/testing/failure.h>

#include <atomic>
#include <cstddef>
#include <format>
#include <optional>
#include <source_location>
#include <string_view>
#include <utility>

namespace luci::testing {

// The expectations of a test program. The first one that does not hold throws a
// Failure with the file and line of the caller.
class Check {
    using Where = std::source_location;

public:
    // How many expectations the process has made, held or not.
    static std::size_t count() { return count_; }

    static void that(bool holds, Where where = Where::current()) {
        ++count_;
        if (!holds) {
            fail({}, where);
        }
    }

    [[noreturn]] static void fail(std::string_view detail, Where where = Where::current()) {
        throw Failure(detail, where);
    }

    // The value of a result that has to be one.
    template <class T>
    static T value(Result<T> result, Where where = Where::current()) {
        ++count_;
        if (!result) {
            fail(result.error().message(), where);
        }
        return *std::move(result);
    }

    // The object that a pointer has to point to. Its owner is the caller's.
    template <class T>
    static T & value(T * pointer, Where where = Where::current()) {
        ++count_;
        if (pointer == nullptr) {
            fail("the pointer is null", where);
        }
        return *pointer;
    }

    // The value of an optional that has to hold one.
    template <class T>
    static T value(std::optional<T> held, Where where = Where::current()) {
        ++count_;
        if (!held) {
            fail("there is no value", where);
        }
        return *std::move(held);
    }

    // For a result of which the test does not use the value.
    template <class T>
    static void succeeds(const Result<T> & result, Where where = Where::current()) {
        ++count_;
        if (!result) {
            fail(result.error().message(), where);
        }
    }

    // message is exactly expected, which is not empty.
    static void says(std::string_view message, std::string_view expected,
                     Where where = Where::current()) {
        ++count_;
        if (expected.empty()) {
            fail(std::format("no expected text, got: {}", message), where);
        }
        if (message != expected) {
            fail(std::format("expected: {}\ngot: {}", expected, message), where);
        }
    }

    // The result is an Error with exactly this text.
    template <class T>
    static void fails(const Result<T> & result, std::string_view expected,
                      Where where = Where::current()) {
        ++count_;
        if (result) {
            fail(std::format("succeeded, expected: {}", expected), where);
        }
        says(result.error().message(), expected, where);
    }

private:
    static inline std::atomic<std::size_t> count_ = 0;
};

}  // namespace luci::testing
