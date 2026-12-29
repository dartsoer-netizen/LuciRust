add_library(luci_graph STATIC
    backend.cpp
    graph.cpp
    handles.cpp
    tensor.cpp)
# The root of includes such as <luci/graph/tensor.h>.
target_include_directories(luci_graph PUBLIC "${PROJECT_SOURCE_DIR}")
# PRIVATE: a target that links luci_graph gets no ggml include path.
target_link_libraries(luci_graph PRIVATE ggml)
target_compile_options(luci_graph PRIVATE -Wall -Wextra -Wpedantic)

foreach(name IN ITEMS backend graph)
    add_executable(luci_${name}_test ${name}.test.cpp)
    target_link_libraries(luci_${name}_test PRIVATE luci_graph)
    target_compile_options(luci_${name}_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${name} COMMAND luci_${name}_test)
endforeach()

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
