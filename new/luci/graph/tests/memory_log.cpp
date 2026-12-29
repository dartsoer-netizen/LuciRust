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
ggml_backend_buffer * __real_ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type * type,
                                                            std::size_t size);
void __real_ggml_backend_buffer_free(ggml_backend_buffer * buffer);
ggml_gallocr * __real_ggml_gallocr_new(ggml_backend_buffer_type * type);
void __real_ggml_gallocr_free(ggml_gallocr * allocator);
void __real_ggml_backend_free(ggml_backend * backend);

ggml_backend_buffer * __wrap_ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type * type,
                                                            std::size_t size) {
    MemoryLog::records().emplace_back(MemoryEvent::buffer_allocated, size);
    return __real_ggml_backend_buft_alloc_buffer(type, size);
}

void __wrap_ggml_backend_buffer_free(ggml_backend_buffer * buffer) {
    if (buffer != nullptr) {
        MemoryLog::records().emplace_back(MemoryEvent::buffer_freed,
                                          ggml_backend_buffer_get_size(buffer));
    }
    __real_ggml_backend_buffer_free(buffer);
}

ggml_gallocr * __wrap_ggml_gallocr_new(ggml_backend_buffer_type * type) {
    MemoryLog::records().emplace_back(MemoryEvent::graph_allocator_made, 0);
    return __real_ggml_gallocr_new(type);
}

void __wrap_ggml_gallocr_free(ggml_gallocr * allocator) {
    MemoryLog::records().emplace_back(MemoryEvent::graph_allocator_freed, 0);
    __real_ggml_gallocr_free(allocator);
}

void __wrap_ggml_backend_free(ggml_backend * backend) {
    MemoryLog::records().emplace_back(MemoryEvent::device_closed, 0);
    __real_ggml_backend_free(backend);
}

}  // extern "C"
