add_library(luci_graph STATIC
    backend.cpp
    compiled_graph.cpp
    ggml/allocator.cpp
    ggml/buffer.cpp
    ggml/capture_pause.cpp
    ggml/compute_graph.cpp
    ggml/context.cpp
    ggml/device.cpp
    ggml/element_type.cpp
    ggml/file_header.cpp
    ggml/quantizer.cpp
    graph.cpp
    recorder.cpp
    tensor.cpp
    tensor_filler.cpp
    tensor_set.cpp
    tensor_spec.cpp
    weight_file.cpp)
# The root of includes such as <luci/graph/tensor.h>.
target_include_directories(luci_graph PUBLIC "${PROJECT_SOURCE_DIR}")
# PRIVATE: a target that links luci_graph gets no ggml include path.
target_link_libraries(luci_graph PRIVATE ggml)
# ComputeGraph reads the leafs of a graph, which only ggml-impl.h shows.
# SYSTEM: that header of the copied ggml has static functions that
# ggml/compute_graph.cpp does not call, which -Wunused-function reports.
target_include_directories(luci_graph SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/deps/llama.cpp/ggml/src")
target_compile_options(luci_graph PRIVATE -Wall -Wextra -Wpedantic)
# Only the hip backend of ggml has graph capture, see ggml/capture_pause.cpp.
if(LUCI_BACKEND STREQUAL "hip")
    target_compile_definitions(luci_graph PRIVATE LUCI_BACKEND_HIP)
endif()

if(LUCI_BUILD_TESTS)
    add_subdirectory(tests)
    add_subdirectory(ggml/tests)
endif()
