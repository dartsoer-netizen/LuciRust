# The model file behind the recorded graphs.
add_library(luci_synthetic STATIC model.cpp)
target_include_directories(luci_synthetic PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_synthetic PUBLIC luci_gguf_writer luci_graph)
target_compile_options(luci_synthetic PRIVATE -Wall -Wextra -Wpedantic)

add_executable(luci_synthetic_model_test model.test.cpp)
target_link_libraries(luci_synthetic_model_test PRIVATE luci_synthetic)
target_compile_options(luci_synthetic_model_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME synthetic_model COMMAND luci_synthetic_model_test "${CMAKE_CURRENT_BINARY_DIR}")

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
