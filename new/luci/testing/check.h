#pragma once

#include <iostream>
#include <source_location>

namespace luci::testing {

// Counts failed expectations of one test program.
class Check {
public:
    void that(bool holds, std::source_location where = std::source_location::current()) {
        if (!holds) {
            std::cerr << where.file_name() << ':' << where.line() << ": check failed\n";
            ++failures_;
        }
    }
    int exit_code() const { return failures_ == 0 ? 0 : 1; }

private:
    int failures_ = 0;
};

}  // namespace luci::testing
