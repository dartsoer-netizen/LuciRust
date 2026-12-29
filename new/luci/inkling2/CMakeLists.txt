add_library(luci_inkling2 STATIC
    attention.cpp
    config.cpp
    expert_bank.cpp
    experts.cpp
    head.cpp
    input_mix.cpp
    loader.cpp
    loop_schedule.cpp
    model.cpp
    recipes.cpp)
target_include_directories(luci_inkling2 PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_inkling2 PUBLIC luci_graph)
target_compile_options(luci_inkling2 PRIVATE -Wall -Wextra -Wpedantic)

add_executable(luci_loop_schedule_test loop_schedule.test.cpp)
target_link_libraries(luci_loop_schedule_test PRIVATE luci_inkling2)
add_test(NAME loop_schedule COMMAND luci_loop_schedule_test)

add_executable(luci_model_test model.test.cpp)
target_link_libraries(luci_model_test PRIVATE luci_inkling2 luci_synthetic)
add_test(NAME inkling2_model COMMAND luci_model_test "${CMAKE_CURRENT_BINARY_DIR}"
         "${PROJECT_SOURCE_DIR}/tests/fixtures/inkling2_fingerprint")

# By hand only: takes the path of a real file and loads it on the GPU.
add_executable(luci_load_check load_check.cpp)
target_link_libraries(luci_load_check PRIVATE luci_inkling2)

foreach(name IN ITEMS loop_schedule_test model_test load_check)
    target_compile_options(luci_${name} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()
