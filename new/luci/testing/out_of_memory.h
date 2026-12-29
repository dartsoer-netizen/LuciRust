#pragma once

#include <atomic>
#include <cstddef>
#include <new>

namespace luci::testing {

// Makes one allocation of the program fail. A program that links
// out_of_memory.cpp has its operator new replaced, and so have the shared
// libraries it uses. Memory from malloc is not covered.
class OutOfMemory {
public:
    // The next allocation throws std::bad_alloc, later ones work again.
    static void fail_next() { next_fails_ = true; }

    // Whether the allocation chosen by fail_next() was asked for and threw.
    static bool thrown() { return thrown_; }

    // What operator new and operator delete do.
    static void * allocate(std::size_t size) {
        if (next_fails_.exchange(false)) {
            thrown_ = true;
            throw std::bad_alloc();
        }
        return ::operator new(size, alignment);
    }

    static void release(void * memory) noexcept { ::operator delete(memory, alignment); }

private:
    // Not replaced, so it gets the memory: what a plain new has to be aligned to.
    static constexpr std::align_val_t alignment{__STDCPP_DEFAULT_NEW_ALIGNMENT__};

    static inline std::atomic<bool> next_fails_ = false;
    static inline std::atomic<bool> thrown_ = false;
};

}  // namespace luci::testing
