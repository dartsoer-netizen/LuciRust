#pragma once

#include <format>
#include <mutex>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

namespace luci::testing {

// A failed expectation. It leaves the test as an exception, so that the
// destructors run and release what the test holds, and Start ends the program.
// Making one marks the process: catching it does not let the test pass.
class Failure : public std::runtime_error {
public:
    // detail may be empty.
    Failure(std::string_view detail, const std::source_location & where)
        : std::runtime_error(std::format("{}:{}: check failed{}{}", where.file_name(),
                                         where.line(), detail.empty() ? "" : ": ", detail)) {
        std::call_once(marked_, [this] { first_ = what(); });
    }

    // The text of the first Failure of the process, empty if there was none.
    static const std::string & first() { return first_; }

private:
    static inline std::once_flag marked_;
    static inline std::string first_;
};

}  // namespace luci::testing
