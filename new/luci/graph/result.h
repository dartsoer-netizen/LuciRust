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

// A borrowed object, or why there is none. It does not own the object: whoever
// returns the Result says who does, and that owner must outlive it. Like a
// reference, a const Result<T &> still gives a T &.
template <class T>
class [[nodiscard]] Result<T &> {
public:
    explicit(false) Result(T & object) : held_(std::in_place_index<0>, &object) {}
    // A temporary would be gone before the Result is read.
    Result(const T && object) = delete;
    explicit(false) Result(Error error) : held_(std::in_place_index<1>, std::move(error)) {}

    explicit operator bool() const { return held_.index() == 0; }
    T & operator*() const { return *checked(); }
    T * operator->() const { return checked(); }
    const Error & error() const & {
        const Error * failure = std::get_if<1>(&held_);
        if (failure == nullptr) {
            std::abort();
        }
        return *failure;
    }
    Error error() && { return error(); }

private:
    T * checked() const {
        T * const * object = std::get_if<0>(&held_);
        if (object == nullptr) {
            std::abort();
        }
        return *object;
    }

    std::variant<T *, Error> held_;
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
