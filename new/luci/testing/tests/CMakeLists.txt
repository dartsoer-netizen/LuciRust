# The wrappers that every test states its expectations through.
add_executable(luci_check_test check.test.cpp)
target_link_libraries(luci_check_test PRIVATE luci_graph)
target_compile_options(luci_check_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME check COMMAND luci_check_test holds)

# The system calls of the wrapper: their failures and interruptions.
add_executable(luci_system_test system.test.cpp)
target_link_libraries(luci_system_test PRIVATE luci_graph)
target_compile_options(luci_system_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME system COMMAND luci_system_test)

# That new/scripts/check.sh turns red, on a small repository of the test's own.
add_test(NAME check_script COMMAND "${PROJECT_SOURCE_DIR}/scripts/tests/check.test.sh")
# The same for new/scripts/real_model.py, with a stand-in luci and card.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME real_model_script
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/tests/real_model.test.py")

# A failed expectation marks the process, so each wrong case is its own run.
foreach(case IN ITEMS that fail value_of_a_result value_of_a_pointer value_of_an_optional
                      succeeds succeeds_with_a_value says says_nothing fails_on_a_value
                      fails_on_success fails_with_another_text fails_without_a_text swallowed
                      on_another_thread without_an_expectation empty_list
                      unknown_exception standard_exception aborts segfaults float_error
                      is_killed exits_with_success throw_in_destructor abort_at_exit
                      abort_in_the_second hangs parent_is_killed
                      parent_is_killed_while_busy)
    add_test(NAME check_${case}
        COMMAND "${CMAKE_COMMAND}" -DPROGRAM=$<TARGET_FILE:luci_check_test> -DCASE=${case}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_failure.cmake")
endforeach()

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
