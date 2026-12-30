add_executable(luci_loop_schedule_test loop_schedule.test.cpp)
target_link_libraries(luci_loop_schedule_test PRIVATE luci_inkling2)
add_test(NAME loop_schedule COMMAND luci_loop_schedule_test)

add_executable(luci_model_test model.test.cpp)
target_link_libraries(luci_model_test PRIVATE luci_inkling2 luci_synthetic)
add_test(NAME inkling2_model COMMAND luci_model_test "${CMAKE_CURRENT_BINARY_DIR}"
         "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")

add_executable(luci_config_test config.test.cpp)
target_link_libraries(luci_config_test PRIVATE luci_inkling2 luci_synthetic)
add_test(NAME inkling2_config COMMAND luci_config_test "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(luci_kernel_numbers_test kernel_numbers.test.cpp)
# The one test of a model that sees ggml.
target_link_libraries(luci_kernel_numbers_test PRIVATE luci_inkling2_ops ggml)
add_test(NAME inkling2_kernel_numbers COMMAND luci_kernel_numbers_test)

add_executable(luci_cache_size_test cache_size.test.cpp)
target_link_libraries(luci_cache_size_test PRIVATE luci_inkling2)
add_test(NAME cache_size COMMAND luci_cache_size_test)

add_executable(luci_engine_test engine.test.cpp)
target_link_libraries(luci_engine_test PRIVATE luci_inkling2 luci_synthetic luci_memory_log)
set(engine_test luci_engine_test "${CMAKE_CURRENT_BINARY_DIR}"
    "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")
add_test(NAME inkling2_engine COMMAND ${engine_test})
# The same test on the GPU, with HIP graph capture as built and with it off.
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS inkling2_engine_gpu inkling2_engine_gpu_no_graphs)
        add_test(NAME ${name} COMMAND ${engine_test} gpu)
        set_tests_properties(${name} PROPERTIES RESOURCE_LOCK "gpu;engine_files")
    endforeach()
    set_tests_properties(inkling2_engine_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()
# The test writes the same files for the CPU and the GPU.
set_property(TEST inkling2_engine APPEND PROPERTY RESOURCE_LOCK engine_files)

add_executable(luci_target_graph_test target_graph.test.cpp)
target_link_libraries(luci_target_graph_test
    PRIVATE luci_inkling2 luci_synthetic luci_fixtures)
set(target_graph_test luci_target_graph_test "${CMAKE_CURRENT_BINARY_DIR}"
    "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")
add_test(NAME inkling2_target_graph COMMAND ${target_graph_test})
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS inkling2_target_graph_gpu inkling2_target_graph_gpu_no_graphs)
        add_test(NAME ${name} COMMAND ${target_graph_test} gpu)
        set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(inkling2_target_graph_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()

add_executable(luci_wavefront_graphs_test wavefront_graphs.test.cpp)
target_compile_options(luci_wavefront_graphs_test PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(luci_wavefront_graphs_test
    PRIVATE luci_inkling2 luci_synthetic luci_fixtures)
add_test(NAME inkling2_wavefront_graphs COMMAND luci_wavefront_graphs_test
    "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")

add_executable(luci_linear_decoder_test linear_decoder.test.cpp)
target_link_libraries(luci_linear_decoder_test PRIVATE luci_inkling2 luci_synthetic)
set(linear_decoder_test luci_linear_decoder_test "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME inkling2_linear_decoder COMMAND ${linear_decoder_test})
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS inkling2_linear_decoder_gpu inkling2_linear_decoder_gpu_no_graphs)
        add_test(NAME ${name} COMMAND ${linear_decoder_test} gpu)
        set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(inkling2_linear_decoder_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()

# By hand only: takes the path of a real file and loads it on the GPU.
add_executable(luci_load_check load_check.cpp)
target_link_libraries(luci_load_check PRIVATE luci_inkling2)

foreach(name IN ITEMS loop_schedule_test model_test config_test kernel_numbers_test cache_size_test engine_test load_check target_graph_test linear_decoder_test)
    target_compile_options(luci_${name} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
