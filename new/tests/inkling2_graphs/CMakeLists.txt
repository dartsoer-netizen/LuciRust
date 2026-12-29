# Compares our graphs with those recorded from the old engine.
add_library(luci_fixtures STATIC scenario.cpp)
target_include_directories(luci_fixtures PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_fixtures PUBLIC luci_graph)
target_compile_options(luci_fixtures PRIVATE -Wall -Wextra -Wpedantic)

foreach(name IN ITEMS scenario recorded_form)
    add_executable(luci_${name}_test ${name}.test.cpp)
    target_link_libraries(luci_${name}_test PRIVATE luci_fixtures)
    target_compile_options(luci_${name}_test PRIVATE -Wall -Wextra -Wpedantic)
endforeach()
add_test(NAME scenario COMMAND luci_scenario_test)
add_test(NAME recorded_form COMMAND luci_recorded_form_test
    "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
