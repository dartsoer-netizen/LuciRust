# Requires that PROGRAM defines no symbol of ggml: libluci holds its own copy,
# and a second one in the process would enable the peer access of the GPUs again.
# cmake -DNM=<nm> -DPROGRAM=<luci_c_api_test> -P expect_no_ggml.cmake
execute_process(COMMAND "${NM}" -C --defined-only "${PROGRAM}"
    RESULT_VARIABLE result OUTPUT_VARIABLE symbols)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "nm ended with '${result}'")
endif()
# Without it the list would pass as one without ggml.
if(NOT symbols MATCHES " T main\n")
    message(FATAL_ERROR "nm does not list main of ${PROGRAM}")
endif()
string(TOLOWER "${symbols}" symbols)
if(symbols MATCHES "[^\n]*ggml[^\n]*")
    message(FATAL_ERROR "${PROGRAM} holds ggml: ${CMAKE_MATCH_0}")
endif()
