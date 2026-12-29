#include <luci/graph/tests/memory_log.h>

// The wrapped functions of ggml, see the --wrap options in CMakeLists.txt.
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_backend_buffer_type;
struct ggml_gallocr;

namespace luci::testing {

std::vector<MemoryRecord> & MemoryLog::records() {
    static std::vector<MemoryRecord> records;
    return records;
}

}  // namespace luci::testing

using luci::testing::MemoryEvent;
using luci::testing::MemoryLog;

extern "C" {

std::size_t ggml_backend_buffer_get_size(ggml_backend_buffer * buffer);
// The linker's --wrap fixes the symbol names __real_* and __wrap_*, which are
// reserved in C++: only the asm labels spell them.
ggml_backend_buffer * real_buft_alloc_buffer(
    ggml_backend_buffer_type * type,
    std::size_t size) __asm__("__real_ggml_backend_buft_alloc_buffer");
void real_buffer_free(ggml_backend_buffer * buffer) __asm__("__real_ggml_backend_buffer_free");
ggml_gallocr * real_gallocr_new(ggml_backend_buffer_type * type) __asm__("__real_ggml_gallocr_new");
void real_gallocr_free(ggml_gallocr * allocator) __asm__("__real_ggml_gallocr_free");
void real_backend_free(ggml_backend * backend) __asm__("__real_ggml_backend_free");

ggml_backend_buffer * wrap_buft_alloc_buffer(
    ggml_backend_buffer_type * type,
    std::size_t size) __asm__("__wrap_ggml_backend_buft_alloc_buffer");
void wrap_buffer_free(ggml_backend_buffer * buffer) __asm__("__wrap_ggml_backend_buffer_free");
ggml_gallocr * wrap_gallocr_new(ggml_backend_buffer_type * type) __asm__("__wrap_ggml_gallocr_new");
void wrap_gallocr_free(ggml_gallocr * allocator) __asm__("__wrap_ggml_gallocr_free");
void wrap_backend_free(ggml_backend * backend) __asm__("__wrap_ggml_backend_free");

ggml_backend_buffer * wrap_buft_alloc_buffer(ggml_backend_buffer_type * type,
                                                            std::size_t size) {
    MemoryLog::records().emplace_back(MemoryEvent::buffer_allocated, size);
    return real_buft_alloc_buffer(type, size);
}

void wrap_buffer_free(ggml_backend_buffer * buffer) {
    if (buffer != nullptr) {
        MemoryLog::records().emplace_back(MemoryEvent::buffer_freed,
                                          ggml_backend_buffer_get_size(buffer));
    }
    real_buffer_free(buffer);
}

ggml_gallocr * wrap_gallocr_new(ggml_backend_buffer_type * type) {
    MemoryLog::records().emplace_back(MemoryEvent::graph_allocator_made, 0);
    return real_gallocr_new(type);
}

void wrap_gallocr_free(ggml_gallocr * allocator) {
    MemoryLog::records().emplace_back(MemoryEvent::graph_allocator_freed, 0);
    real_gallocr_free(allocator);
}

void wrap_backend_free(ggml_backend * backend) {
    MemoryLog::records().emplace_back(MemoryEvent::device_closed, 0);
    real_backend_free(backend);
}

}  // extern "C"
