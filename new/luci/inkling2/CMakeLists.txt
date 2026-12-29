add_library(luci_inkling2 STATIC
    attention.cpp
    cache_size.cpp
    config.cpp
    engine.cpp
    expert_bank.cpp
    experts.cpp
    head.cpp
    input_mix.cpp
    kv_storage.cpp
    loader.cpp
    loop_schedule.cpp
    model.cpp
    recipes.cpp)
target_include_directories(luci_inkling2 PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_inkling2 PUBLIC luci_graph)
target_compile_options(luci_inkling2 PRIVATE -Wall -Wextra -Wpedantic)

if(LUCI_BUILD_TESTS)
    add_subdirectory(tests)
endif()
