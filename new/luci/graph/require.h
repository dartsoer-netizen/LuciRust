#pragma once

#include <cstdlib>
#include <iostream>
#include <source_location>

namespace luci {

// What only an error in our own code can break: it names the place and aborts.
class Require {
public:
    static void that(bool holds, std::source_location where = std::source_location::current()) {
        if (!holds) {
            fail(where);
        }
    }
    [[noreturn]] static void fail(std::source_location where = std::source_location::current()) {
        std::cerr << where.file_name() << ':' << where.line() << ": a requirement of "
                  << where.function_name() << " failed\n";
        std::abort();
    }
};

}  // namespace luci
