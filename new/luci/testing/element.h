#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>

namespace luci::testing {

// The checked access that std::span lacks in C++20.
class Element {
public:
    // The element lives as long as the array the span views. Throws
    // std::out_of_range, which Start turns into a failing exit code.
    template <class T>
    static T & at(std::span<T> values, std::size_t index) {
        if (index >= values.size()) {
            throw std::out_of_range("no element of the span at this index");
        }
        return values.subspan(index).front();
    }
};

}  // namespace luci::testing
