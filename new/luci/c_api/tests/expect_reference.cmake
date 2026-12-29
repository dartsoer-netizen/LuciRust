# Requires that the GPU test fails without its reference tokens: with a missing
# and with an empty expected.txt.
# cmake -DPROGRAM=<luci_c_api_test> -DFILES=<its files> -DWORK=<folder> -P ...
file(REMOVE_RECURSE "${WORK}")
file(COPY "${FILES}/model.gguf" DESTINATION "${WORK}")

function(expect_failure_with text)
    execute_process(COMMAND "${PROGRAM}" "${WORK}" gpu
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE errors)
    if(NOT result STREQUAL "1" OR NOT errors MATCHES "case failed: equals_the_decoder\n${text}")
        message(FATAL_ERROR "ended with '${result}', expected 1 and: ${text}\n${errors}")
    endif()
endfunction()

expect_failure_with("[^\n]*check failed: cannot read expected.txt\n")
file(TOUCH "${WORK}/expected.txt")
expect_failure_with("[^\n]*luci.test.cpp:[0-9]+: check failed\n")
file(REMOVE_RECURSE "${WORK}")
