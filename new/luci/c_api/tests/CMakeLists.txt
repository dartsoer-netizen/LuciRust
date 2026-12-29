add_executable(luci_c_api_test luci.test.cpp)
target_link_libraries(luci_c_api_test PRIVATE luci_c_api luci_inkling2 luci_synthetic)
target_compile_options(luci_c_api_test PRIVATE -Wall -Wextra -Wpedantic)
set(c_api_test luci_c_api_test "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME c_api COMMAND ${c_api_test})
if(LUCI_BACKEND STREQUAL "hip")
    foreach(name IN ITEMS c_api_gpu c_api_gpu_no_graphs)
        add_test(NAME ${name} COMMAND ${c_api_test} gpu)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
    endforeach()
    set_tests_properties(c_api_gpu_no_graphs PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
endif()

# Writes the files of the tests of app/, see app/CMakeLists.txt.
add_executable(luci_synthetic_reference synthetic_reference.test.cpp)
target_link_libraries(luci_synthetic_reference PRIVATE luci_inkling2 luci_synthetic)
target_compile_options(luci_synthetic_reference PRIVATE -Wall -Wextra -Wpedantic)
