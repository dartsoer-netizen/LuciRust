add_library(luci_inkling2_ops STATIC
    attention.cpp
    block_mix.cpp
    convolution.cpp
    experts.cpp
    hand_made_node.cpp
    loop_control.cpp)
target_include_directories(luci_inkling2_ops PUBLIC "${PROJECT_SOURCE_DIR}")
# ggml is PRIVATE here too: the headers of ops/ only declare its types.
target_link_libraries(luci_inkling2_ops PUBLIC luci_graph PRIVATE ggml)
target_compile_options(luci_inkling2_ops PRIVATE -Wall -Wextra -Wpedantic)
