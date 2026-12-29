#pragma once

#include <string>
#include <utility>

namespace luci {

// Why the last fallible call failed. A default Error has an empty message.
class Error {
public:
    Error() = default;
    explicit Error(std::string message) : message_(std::move(message)) {}

    const std::string & message() const { return message_; }

private:
    std::string message_;
};

}  // namespace luci
