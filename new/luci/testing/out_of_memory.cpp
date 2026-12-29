// The replaced operators of OutOfMemory. A replacement may not be inline, so
// they are not in the header. Link this file into one test program only.
#include <luci/testing/out_of_memory.h>

#include <cstddef>

void * operator new(std::size_t size) { return luci::testing::OutOfMemory::allocate(size); }
void operator delete(void * memory) noexcept { luci::testing::OutOfMemory::release(memory); }
void operator delete(void * memory, std::size_t /*size*/) noexcept {
    luci::testing::OutOfMemory::release(memory);
}
