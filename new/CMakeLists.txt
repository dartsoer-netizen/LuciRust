# The new engine. It builds on its own: nothing here refers to server/.
cmake_minimum_required(VERSION 3.22)
project(luci LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ggml is linked statically. The CPU backend is always built; hip adds the GPU
# one. HIP graph capture is ggml's own switch, -DGGML_HIP_GRAPHS=ON.
set(LUCI_BACKEND "cpu" CACHE STRING "Backend to build: cpu or hip")
set_property(CACHE LUCI_BACKEND PROPERTY STRINGS cpu hip)
set(LUCI_HIP_ARCHITECTURES "gfx1201" CACHE STRING "GPU targets of the hip backend")
if(LUCI_BACKEND STREQUAL "hip")
    set(GGML_HIP ON CACHE BOOL "" FORCE)
    set(CMAKE_HIP_ARCHITECTURES "${LUCI_HIP_ARCHITECTURES}" CACHE STRING "" FORCE)
    set(CMAKE_HIP_STANDARD 17)  # vendored ggml is C++17
elseif(LUCI_BACKEND STREQUAL "cpu")
    set(GGML_HIP OFF CACHE BOOL "" FORCE)
else()
    message(FATAL_ERROR "LUCI_BACKEND must be cpu or hip, not ${LUCI_BACKEND}")
endif()
set(BUILD_SHARED_LIBS OFF)
# The static libraries also go into the shared libluci (luci/c_api).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory(deps/llama.cpp/ggml EXCLUDE_FROM_ALL)
if(LUCI_BACKEND STREQUAL "hip")
    # Some ggml kernels include CUDA headers by name.
    target_include_directories(ggml-hip BEFORE PRIVATE hip_compat)
endif()

# Any warning of our code fails the build. Set here, once, for every directory
# that is added below; ggml above keeps its own flags.
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

option(LUCI_BUILD_TESTS "Build the tests of new/" ON)
if(LUCI_BUILD_TESTS)
    enable_testing()
    # A test that hangs fails.
    set(LUCI_TEST_TIMEOUT 600)  # seconds
    # luci/testing/start.h ends a hanging case before CTest does.
    add_compile_definitions(LUCI_TEST_TIMEOUT_SECONDS=${LUCI_TEST_TIMEOUT})
    add_subdirectory(tests)
endif()
add_subdirectory(luci/graph)
add_subdirectory(luci/inkling2)
add_subdirectory(luci/c_api)
if(LUCI_BUILD_TESTS)
    add_subdirectory(app)
    add_subdirectory(luci/testing/tests)
    # The mode 'speed' of new/scripts/real_model.py, with a stand-in luci and card.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME real_model_speed_script
        COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/scripts/tests/real_model_speed.test.py")
    set_tests_properties(real_model_speed_script PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
endif()
