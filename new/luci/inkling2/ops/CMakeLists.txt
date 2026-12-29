add_library(luci_inkling2_ops STATIC
    attention.cpp
    block_mix.cpp
    candidates.cpp
    convolution.cpp
    experts.cpp
    loop_control.cpp)
target_include_directories(luci_inkling2_ops PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_inkling2_ops PUBLIC luci_graph)
target_compile_options(luci_inkling2_ops PRIVATE -Wall -Wextra -Wpedantic)
