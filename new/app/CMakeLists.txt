# The program luci is built with cargo, see app/Cargo.toml. Here are only its
# tests: they run it against libluci of this build.
option(LUCI_APP_TESTS "Test the Rust program of new/app/ (needs cargo)" ON)
if(NOT LUCI_APP_TESTS)
    message(STATUS "LUCI_APP_TESTS is OFF: the Rust program is not tested")
    return()
endif()
find_program(LUCI_CARGO cargo)
if(NOT LUCI_CARGO)
    message(FATAL_ERROR "cargo is missing: install Rust, or set -DLUCI_APP_TESTS=OFF")
endif()

# The files come from luci_synthetic_reference. Each backend has its own cargo
# folder, as the program holds the path of its libluci.
set(files "${CMAKE_CURRENT_BINARY_DIR}/files")
set(cargo_test
    "${CMAKE_COMMAND}" -E env "LUCI_BUILD_DIR=${PROJECT_BINARY_DIR}"
    "CARGO_TARGET_DIR=${CMAKE_CURRENT_BINARY_DIR}/target")
set(cargo_arguments
    "${LUCI_CARGO}" test --locked --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    -- --include-ignored)

# Without a GPU the tests named gpu_* are filtered out.
add_test(NAME app_files COMMAND luci_synthetic_reference "${files}/cpu")
set_tests_properties(app_files PROPERTIES FIXTURES_SETUP app_files)
add_test(NAME app COMMAND ${cargo_test} "LUCI_TEST_DIR=${files}/cpu"
    ${cargo_arguments} --skip gpu_)
# The tests of app write the same files in the cargo folder.
set_tests_properties(app PROPERTIES FIXTURES_REQUIRED app_files RESOURCE_LOCK cargo_folder)

if(LUCI_BACKEND STREQUAL "hip")
    add_test(NAME app_gpu_files COMMAND luci_synthetic_reference "${files}/gpu" gpu)
    set_tests_properties(app_gpu_files PROPERTIES FIXTURES_SETUP app_gpu_files RESOURCE_LOCK gpu)
    foreach(name IN ITEMS app_gpu app_gpu_no_graphs)
        add_test(NAME ${name} COMMAND ${cargo_test} "LUCI_TEST_DIR=${files}/gpu"
            ${cargo_arguments})
        set_tests_properties(${name} PROPERTIES
            FIXTURES_REQUIRED app_gpu_files RESOURCE_LOCK "gpu;cargo_folder")
    endforeach()
    set_tests_properties(app_gpu_no_graphs PROPERTIES ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
else()
    add_test(NAME app_gpu COMMAND "${CMAKE_COMMAND}" -E true)
    set_tests_properties(app_gpu PROPERTIES DISABLED ON)
endif()

get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT ${LUCI_TEST_TIMEOUT})
