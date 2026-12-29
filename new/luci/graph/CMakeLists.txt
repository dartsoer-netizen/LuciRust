add_library(luci_graph STATIC
    backend.cpp
    compiled_graph.cpp
    ggml/allocator.cpp
    ggml/buffer.cpp
    ggml/compute_graph.cpp
    ggml/context.cpp
    ggml/device.cpp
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
target_include_directories(luci_graph PRIVATE "${PROJECT_SOURCE_DIR}/deps/llama.cpp/ggml/src")
target_compile_options(luci_graph PRIVATE -Wall -Wextra -Wpedantic)

# For tests of memory lifetimes, see memory_log.h.
add_library(luci_memory_log STATIC memory_log.cpp)
target_link_libraries(luci_memory_log PUBLIC luci_graph PRIVATE ggml)
target_compile_options(luci_memory_log PRIVATE -Wall -Wextra -Wpedantic)
foreach(wrapped IN ITEMS ggml_backend_buft_alloc_buffer ggml_backend_buffer_free
                         ggml_gallocr_new ggml_gallocr_free ggml_backend_free)
    target_link_options(luci_memory_log INTERFACE "LINKER:--wrap=${wrapped}")
endforeach()

foreach(name IN ITEMS backend compiled_graph graph recorder result)
    add_executable(luci_${name}_test ${name}.test.cpp)
    target_link_libraries(luci_${name}_test PRIVATE luci_graph)
    target_compile_options(luci_${name}_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${name} COMMAND luci_${name}_test)
endforeach()

# The test writes its file with the writer of tests/.
add_executable(luci_weight_file_test weight_file.test.cpp)
target_link_libraries(luci_weight_file_test PRIVATE luci_graph luci_synthetic)
target_compile_options(luci_weight_file_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME weight_file COMMAND luci_weight_file_test "${CMAKE_CURRENT_BINARY_DIR}")

# The same test on the GPU, with HIP graph capture as built and with it off.
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS compiled_graph_gpu compiled_graph_gpu_no_graphs)
        add_test(NAME ${name} COMMAND luci_compiled_graph_test gpu)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(compiled_graph_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()

# Two sources that link only luci_graph. The first must compile, so that the
# failure of the second is caused by the missing ggml include path alone.
foreach(probe IN ITEMS graph_header ggml_header)
    add_library(luci_probe_${probe} OBJECT EXCLUDE_FROM_ALL ../testing/${probe}.probe.cpp)
    target_link_libraries(luci_probe_${probe} PRIVATE luci_graph)
    add_test(NAME ${probe}_probe
        COMMAND "${CMAKE_COMMAND}" --build "${PROJECT_BINARY_DIR}"
                --config $<CONFIG> --target luci_probe_${probe})
    # One at a time: each runs the build tool in the same build directory.
    set_tests_properties(${probe}_probe PROPERTIES
        RESOURCE_LOCK build_directory
        ENVIRONMENT "LC_ALL=C")
endforeach()
# Passes only when the compiler reports that ggml.h is missing.
set_tests_properties(ggml_header_probe PROPERTIES
    PASS_REGULAR_EXPRESSION "ggml\\.h: No such file;'ggml\\.h' file not found")
