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

# CPU only: no GPU code yet. ggml is linked statically.
set(BUILD_SHARED_LIBS OFF)
add_subdirectory(deps/llama.cpp/ggml EXCLUDE_FROM_ALL)

enable_testing()
add_subdirectory(luci/graph)
