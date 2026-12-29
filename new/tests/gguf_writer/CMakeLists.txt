# Writes GGUF files for tests. It knows no model.
add_library(luci_gguf_writer STATIC file_writer.cpp)
target_include_directories(luci_gguf_writer PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_gguf_writer PUBLIC luci_graph)
target_compile_options(luci_gguf_writer PRIVATE -Wall -Wextra -Wpedantic)
