add_executable(luci_quantizer_test quantizer.test.cpp)
target_link_libraries(luci_quantizer_test PRIVATE luci_graph)
target_compile_options(luci_quantizer_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME quantizer COMMAND luci_quantizer_test)

add_executable(luci_file_header_test file_header.test.cpp)
target_link_libraries(luci_file_header_test PRIVATE luci_graph luci_gguf_writer)
target_compile_options(luci_file_header_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME file_header COMMAND luci_file_header_test "${CMAKE_CURRENT_BINARY_DIR}")

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
