#pragma once

#include <luci/graph/error.h>

#include <cstdlib>
#include <optional>
#include <utility>
#include <variant>

namespace luci {

// The value of something that can fail, or why it failed. Reading the value of
// a failure, or the Error of a success, is a programming error: it aborts.
template <class T>
class [[nodiscard]] Result {
public:
    explicit(false) Result(T value) : held_(std::in_place_index<0>, std::move(value)) {}
    explicit(false) Result(Error error) : held_(std::in_place_index<1>, std::move(error)) {}

    explicit operator bool() const { return held_.index() == 0; }
    // A temporary Result gives its value and its Error by value, never a
    // reference into itself.
    T & operator*() & { return checked(std::get_if<0>(&held_)); }
    const T & operator*() const & { return checked(std::get_if<0>(&held_)); }
    T operator*() && { return std::move(checked(std::get_if<0>(&held_))); }
    T * operator->() & { return &**this; }
    const T * operator->() const & { return &**this; }
    T * operator->() && = delete;
    const Error & error() const & { return checked(std::get_if<1>(&held_)); }
    Error error() && { return std::move(checked(std::get_if<1>(&held_))); }

private:
    template <class Held>
    static Held & checked(Held * held) {
        if (held == nullptr) {
            std::abort();
        }
        return *held;
    }

    std::variant<T, Error> held_;
};

// Success alone.
template <>
class [[nodiscard]] Result<void> {
public:
    Result() = default;
    explicit(false) Result(Error error) : error_(std::move(error)) {}

    explicit operator bool() const { return !error_; }
    const Error & error() const & {
        if (!error_) {
            std::abort();
        }
        return *error_;
    }
    Error error() && { return error(); }

private:
    std::optional<Error> error_;
};

}  // namespace luci
