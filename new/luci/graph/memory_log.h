#pragma once

#include <cstddef>
#include <vector>

namespace luci::testing {

// What happened to device memory.
enum class MemoryEvent {
    buffer_allocated,
    buffer_freed,
    graph_allocator_made,
    graph_allocator_freed,
    device_closed,
};

class MemoryRecord {
public:
    MemoryRecord(MemoryEvent event, std::size_t bytes) : event_(event), bytes_(bytes) {}

    MemoryEvent event() const { return event_; }
    // The size of the buffer, 0 for the other events.
    std::size_t bytes() const { return bytes_; }

private:
    MemoryEvent event_;
    std::size_t bytes_;
};

// For tests only. A program that links luci_memory_log has ggml's calls that
// make and free device memory wrapped by the linker, and sees them here in the
// order they happened.
class MemoryLog {
public:
    static std::vector<MemoryRecord> & records();
};

}  // namespace luci::testing
