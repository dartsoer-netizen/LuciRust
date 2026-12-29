# The test holds no code of the engine besides libluci, which has ggml: a second
# copy of ggml would enable the peer access of the GPUs a second time.
add_executable(luci_c_api_test luci.test.cpp)
target_link_libraries(luci_c_api_test PRIVATE luci_c_api)
target_compile_options(luci_c_api_test PRIVATE -Wall -Wextra -Wpedantic)

add_test(NAME c_api_one_ggml
    COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM} -DPROGRAM=$<TARGET_FILE:luci_c_api_test>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_no_ggml.cmake")
# The check above turns red on a program that holds ggml.
add_test(NAME c_api_one_ggml_sees_ggml
    COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM}
            -DPROGRAM=$<TARGET_FILE:luci_synthetic_reference>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_no_ggml.cmake")
set_tests_properties(c_api_one_ggml_sees_ggml PROPERTIES PASS_REGULAR_EXPRESSION "holds ggml")

# Writes the files of this test and of the tests of app/, see app/CMakeLists.txt.
add_executable(luci_synthetic_reference synthetic_reference.test.cpp)
target_link_libraries(luci_synthetic_reference PRIVATE luci_inkling2 luci_synthetic)
target_compile_options(luci_synthetic_reference PRIVATE -Wall -Wextra -Wpedantic)

# The CPU and the GPU tests run at the same time, each has its own files.
set(files "${CMAKE_CURRENT_BINARY_DIR}/files")
add_test(NAME c_api_files COMMAND luci_synthetic_reference "${files}/cpu")
set_tests_properties(c_api_files PROPERTIES FIXTURES_SETUP c_api_files)
add_test(NAME c_api COMMAND luci_c_api_test "${files}/cpu")
set_tests_properties(c_api PROPERTIES FIXTURES_REQUIRED c_api_files)

# An exception inside libluci, on the CPU. The program replaces operator new.
add_executable(luci_c_api_exception_test
    exception.test.cpp "${PROJECT_SOURCE_DIR}/luci/testing/out_of_memory.cpp")
target_link_libraries(luci_c_api_exception_test PRIVATE luci_c_api)
target_compile_options(luci_c_api_exception_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME c_api_exception COMMAND luci_c_api_exception_test "${files}/cpu")
set_tests_properties(c_api_exception PROPERTIES FIXTURES_REQUIRED c_api_files)
if(LUCI_BACKEND STREQUAL "hip")
    add_test(NAME c_api_gpu_files COMMAND luci_synthetic_reference "${files}/gpu" gpu)
    set_tests_properties(c_api_gpu_files PROPERTIES
        FIXTURES_SETUP c_api_gpu_files RESOURCE_LOCK gpu)
    foreach(name IN ITEMS c_api_gpu c_api_gpu_no_graphs)
        add_test(NAME ${name} COMMAND luci_c_api_test "${files}/gpu" gpu)
        set_tests_properties(${name} PROPERTIES
            FIXTURES_REQUIRED c_api_gpu_files RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(c_api_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
    add_test(NAME c_api_gpu_without_reference
        COMMAND "${CMAKE_COMMAND}" -DPROGRAM=$<TARGET_FILE:luci_c_api_test>
                -DFILES=${files}/gpu -DWORK=${files}/without_reference
                -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_reference.cmake")
    set_tests_properties(c_api_gpu_without_reference PROPERTIES
        FIXTURES_REQUIRED c_api_gpu_files RESOURCE_LOCK gpu)
    # The check above turns red on a program that passes without its reference.
    find_program(LUCI_TRUE true REQUIRED)
    add_test(NAME c_api_gpu_without_reference_sees_a_pass
        COMMAND "${CMAKE_COMMAND}" -DPROGRAM=${LUCI_TRUE}
                -DFILES=${files}/gpu -DWORK=${files}/true_without_reference
                -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_reference.cmake")
    set_tests_properties(c_api_gpu_without_reference_sees_a_pass PROPERTIES
        FIXTURES_REQUIRED c_api_gpu_files RESOURCE_LOCK gpu
        PASS_REGULAR_EXPRESSION "ended with '0', expected 1")
endif()

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
