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

# The test writes its file with the writer of new/tests/.
add_executable(luci_weight_file_test weight_file.test.cpp)
target_link_libraries(luci_weight_file_test PRIVATE luci_graph luci_gguf_writer)
target_compile_options(luci_weight_file_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME weight_file COMMAND luci_weight_file_test "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(luci_tensor_filler_test tensor_filler.test.cpp)
target_link_libraries(luci_tensor_filler_test PRIVATE luci_graph luci_gguf_writer)
target_compile_options(luci_tensor_filler_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME tensor_filler COMMAND luci_tensor_filler_test "${CMAKE_CURRENT_BINARY_DIR}")

# The same test on the GPU, with HIP graph capture as built and with it off.
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS compiled_graph_gpu compiled_graph_gpu_no_graphs)
        add_test(NAME ${name} COMMAND luci_compiled_graph_test gpu)
        set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(compiled_graph_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()

# Two sources that link only luci_graph. The first must compile, so that the
# failure of the second is caused by the missing ggml include path alone.
foreach(probe IN ITEMS graph_header ggml_header)
    add_library(luci_probe_${probe} OBJECT EXCLUDE_FROM_ALL ${probe}.probe.cpp)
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

# A graph writes states only. The same source writes a state, which must
# compile, and in each other case writes a weight, which must not.
foreach(case IN ITEMS state copy_to_weight set_rows_of_weight weight_as_state)
    set(probe luci_probe_write_${case})
    add_library(${probe} OBJECT EXCLUDE_FROM_ALL weight_write.probe.cpp)
    target_link_libraries(${probe} PRIVATE luci_graph)
    string(TOUPPER "LUCI_PROBE_${case}" macro)
    target_compile_definitions(${probe} PRIVATE ${macro})
    add_test(NAME write_${case}_probe
        COMMAND "${CMAKE_COMMAND}" --build "${PROJECT_BINARY_DIR}"
                --config $<CONFIG> --target ${probe})
    set_tests_properties(write_${case}_probe PROPERTIES
        RESOURCE_LOCK build_directory
        ENVIRONMENT "LC_ALL=C")
endforeach()
# GCC and Clang word them differently.
set_tests_properties(write_copy_to_weight_probe write_set_rows_of_weight_probe PROPERTIES
    PASS_REGULAR_EXPRESSION
    "to 'const luci::WritableTensor&';no viable conversion from '(luci::)?Tensor'")
set_tests_properties(write_weight_as_state_probe PROPERTIES PASS_REGULAR_EXPRESSION
    "no matching function for call to [^\n]*WritableTensor;no matching [a-z ]+ for [^\n]*WritableTensor")

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
