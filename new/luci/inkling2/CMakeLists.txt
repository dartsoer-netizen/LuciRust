add_library(luci_inkling2 STATIC
    attention.cpp
    attention_run.cpp
    attention_weights.cpp
    cache_size.cpp
    chunk_buffers.cpp
    config.cpp
    engine.cpp
    expert_bank.cpp
    experts.cpp
    experts_run.cpp
    head.cpp
    head_run.cpp
    input_mix.cpp
    input_mix_run.cpp
    kernel_limits.cpp
    kv_storage.cpp
    layer.cpp
    layer_run.cpp
    linear_decoder.cpp
    loaded_model.cpp
    loader.cpp
    loop_controllers.cpp
    loop_schedule.cpp
    model.cpp
    prefill.cpp
    recipes.cpp
    step_results.cpp
    target_graph.cpp
    target_step.cpp
    top_candidates_graph.cpp
    wavefront_graphs.cpp
    wavefront_layout.cpp)
add_subdirectory(ops)
target_include_directories(luci_inkling2 PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_inkling2 PUBLIC luci_graph PRIVATE luci_inkling2_ops)
target_compile_options(luci_inkling2 PRIVATE -Wall -Wextra -Wpedantic)

if(LUCI_BUILD_TESTS)
    add_subdirectory(tests)
endif()
