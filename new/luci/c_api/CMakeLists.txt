# libluci, the engine behind a C interface. Only the functions of luci.h are
# exported: its own code is hidden by default, the static libraries by the linker.
add_library(luci_c_api SHARED luci.cpp)
set_target_properties(luci_c_api PROPERTIES
    OUTPUT_NAME luci
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(luci_c_api PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(luci_c_api PRIVATE luci_inkling2)
target_compile_definitions(luci_c_api PRIVATE LUCI_BUILD)
# GNU linker flags. On Windows only dllexport names leave a DLL, and an
# undefined name fails the link without a flag.
if(NOT WIN32)
    target_link_options(luci_c_api PRIVATE -Wl,--exclude-libs,ALL -Wl,--no-undefined)
endif()
target_compile_options(luci_c_api PRIVATE -Wall -Wextra -Wpedantic)

if(LUCI_BUILD_TESTS)
    add_subdirectory(tests)
endif()
