# JPEG and PNG decoders behind common/vision/image_decode: libjpeg-turbo from
# its pinned release archive, lodepng from two files at a pinned commit. License
# texts are in ImageCodecs.NOTICES.md and the libjpeg-turbo archive.
include_guard(GLOBAL)

include(ExternalProject)

# DOWNLOAD_EXTRACT_TIMESTAMP exists from CMake 3.24; older releases would read
# it as part of URL_HASH.
set(IMAGE_CODEC_EXTRACT_TIMESTAMP)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(IMAGE_CODEC_EXTRACT_TIMESTAMP DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endif()

set(LUCE_IMAGE_CODECS_CACHE_DIR "" CACHE PATH
    "Optional persistent directory to cache downloaded image codec sources")
set(_luce_jpeg_download_dir_arg)
if(LUCE_IMAGE_CODECS_CACHE_DIR)
    file(MAKE_DIRECTORY "${LUCE_IMAGE_CODECS_CACHE_DIR}")
    set(_luce_jpeg_download_dir_arg DOWNLOAD_DIR "${LUCE_IMAGE_CODECS_CACHE_DIR}")
endif()

set(IMAGE_CODEC_JPEG_ARCHIVE_NAME jpeg)
set(_luce_jpeg_msvc_abi OFF)
if(MSVC OR CMAKE_C_SIMULATE_ID STREQUAL "MSVC")
    set(IMAGE_CODEC_JPEG_ARCHIVE_NAME jpeg-static)
    set(_luce_jpeg_msvc_abi ON)
endif()
get_property(_luce_jpeg_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

# MSVC ABI: libjpeg-turbo must use the C run-time its consumers use, or one
# binary carries two (and its default static-CRT clang flags are ones sccache
# cannot cache). The consumers' run-time is CMAKE_MSVC_RUNTIME_LIBRARY, or
# CMake's default when it is unset. It can depend on the configuration, so it
# is evaluated per configuration into an initial-cache file that the
# libjpeg-turbo build reads (WITH_CRT_DLL=ON only stops libjpeg-turbo from
# forcing its static default). The build is reconfigured when that file
# changes. With a multi-config generator each configuration gets its own
# libjpeg-turbo build and library, so switching configurations never reuses a
# library built for another run-time.
if(_luce_jpeg_msvc_abi)
    if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
        set(_luce_jpeg_runtime "${CMAKE_MSVC_RUNTIME_LIBRARY}")
    else()
        set(_luce_jpeg_runtime "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    set(_luce_jpeg_runtime_dir ${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo-runtime)
    file(GENERATE OUTPUT "${_luce_jpeg_runtime_dir}/$<CONFIG>.cmake"
        CONTENT "set(CMAKE_MSVC_RUNTIME_LIBRARY \"${_luce_jpeg_runtime}\" CACHE STRING \"\" FORCE)\n")
endif()

# One libjpeg-turbo build per configuration with a multi-config generator,
# else one ("single" is a placeholder: CMAKE_BUILD_TYPE may be empty).
if(_luce_jpeg_msvc_abi AND _luce_jpeg_multi_config)
    set(_luce_jpeg_configs ${CMAKE_CONFIGURATION_TYPES})
else()
    set(_luce_jpeg_configs single)
endif()

add_library(image_codec_jpeg STATIC IMPORTED GLOBAL)
foreach(_luce_jpeg_config IN LISTS _luce_jpeg_configs)
    if(_luce_jpeg_msvc_abi AND _luce_jpeg_multi_config)
        set(_luce_jpeg_name libjpeg_turbo_external_${_luce_jpeg_config})
        set(_luce_jpeg_prefix ${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo-prefix/${_luce_jpeg_config})
    else()
        set(_luce_jpeg_name libjpeg_turbo_external)
        set(_luce_jpeg_prefix ${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo-prefix)
    endif()
    set(_luce_jpeg_archive
        ${_luce_jpeg_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}${IMAGE_CODEC_JPEG_ARCHIVE_NAME}${CMAKE_STATIC_LIBRARY_SUFFIX})
    file(MAKE_DIRECTORY ${_luce_jpeg_prefix}/include)
    set(_luce_jpeg_cmake_args
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_PREFIX=${_luce_jpeg_prefix}
        -DCMAKE_INSTALL_LIBDIR=lib
        -DENABLE_SHARED=OFF
        -DENABLE_STATIC=ON
        -DWITH_TOOLS=OFF
        -DWITH_TESTS=OFF
        -DWITH_SIMD=OFF
        -DWITH_TURBOJPEG=OFF
        # libjpeg-turbo defaults BUILD to today's date and writes it into
        # jconfigint.h, which ~70 of its sources include: every compiler cache
        # missed on them once a day. Only the encoder's version banner reads it;
        # name the pinned archive instead (the URL_HASH prefix below).
        -DBUILD=sha256-ecae8008)
    set(_luce_jpeg_build_args)
    if(_luce_jpeg_msvc_abi)
        if(_luce_jpeg_multi_config)
            set(_luce_jpeg_runtime_file "${_luce_jpeg_runtime_dir}/${_luce_jpeg_config}.cmake")
        else()
            set(_luce_jpeg_runtime_file "${_luce_jpeg_runtime_dir}/${CMAKE_BUILD_TYPE}.cmake")
        endif()
        list(APPEND _luce_jpeg_cmake_args -C "${_luce_jpeg_runtime_file}" -DWITH_CRT_DLL=ON)
        if(_luce_jpeg_multi_config)
            # The libjpeg-turbo build is multi-config too; build and install
            # its Release configuration (the run-time comes from the file).
            set(_luce_jpeg_build_args --config Release)
        endif()
    endif()
    if(CMAKE_C_COMPILER_LAUNCHER)
        list(APPEND _luce_jpeg_cmake_args
            "-DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}")
    endif()
    set(_luce_jpeg_install_arg)
    if(_luce_jpeg_build_args)
        set(_luce_jpeg_install_arg INSTALL_COMMAND
            ${CMAKE_COMMAND} --build <BINARY_DIR> --target install ${_luce_jpeg_build_args})
    endif()
    ExternalProject_Add(${_luce_jpeg_name}
        URL https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz
        URL_HASH SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
        ${_luce_jpeg_download_dir_arg}
        ${IMAGE_CODEC_EXTRACT_TIMESTAMP}
        CMAKE_ARGS ${_luce_jpeg_cmake_args}
        BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --parallel 2 ${_luce_jpeg_build_args}
        ${_luce_jpeg_install_arg}
        BUILD_BYPRODUCTS ${_luce_jpeg_archive})
    if(_luce_jpeg_msvc_abi)
        # Reconfigure when the run-time selection changes.
        ExternalProject_Add_Step(${_luce_jpeg_name} msvc_runtime
            DEPENDS "${_luce_jpeg_runtime_file}"
            DEPENDERS configure
            COMMAND ${CMAKE_COMMAND} -E true)
    endif()
    add_dependencies(image_codec_jpeg ${_luce_jpeg_name})
    if(_luce_jpeg_msvc_abi AND _luce_jpeg_multi_config)
        string(TOUPPER "${_luce_jpeg_config}" _luce_jpeg_config_upper)
        set_property(TARGET image_codec_jpeg PROPERTY
            IMPORTED_LOCATION_${_luce_jpeg_config_upper} ${_luce_jpeg_archive})
    else()
        set_target_properties(image_codec_jpeg PROPERTIES
            IMPORTED_LOCATION ${_luce_jpeg_archive}
            INTERFACE_INCLUDE_DIRECTORIES ${_luce_jpeg_prefix}/include)
    endif()
endforeach()
if(_luce_jpeg_msvc_abi AND _luce_jpeg_multi_config)
    set_property(TARGET image_codec_jpeg PROPERTY INTERFACE_INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo-prefix/$<CONFIG>/include")
endif()
list(GET _luce_jpeg_configs 0 _luce_jpeg_config)
if(_luce_jpeg_msvc_abi AND _luce_jpeg_multi_config)
    set(_luce_jpeg_name libjpeg_turbo_external_${_luce_jpeg_config})
else()
    set(_luce_jpeg_name libjpeg_turbo_external)
endif()
unset(_luce_jpeg_cmake_args)
unset(_luce_jpeg_build_args)
unset(_luce_jpeg_install_arg)
unset(_luce_jpeg_download_dir_arg)

# lodepng has no release archives and GitHub's commit archives are not
# byte-stable, so fetch its two files at a pinned commit (raw files are) and
# check each against its hash. Retried because CI runners drop downloads.
set(IMAGE_CODEC_PNG_COMMIT ed6fe5825c6a4fbb7f58ab35a4231c7543cd452a)
if(LUCE_IMAGE_CODECS_CACHE_DIR)
    set(IMAGE_CODEC_PNG_DIR ${LUCE_IMAGE_CODECS_CACHE_DIR}/lodepng-${IMAGE_CODEC_PNG_COMMIT})
else()
    set(IMAGE_CODEC_PNG_DIR ${CMAKE_CURRENT_BINARY_DIR}/lodepng-${IMAGE_CODEC_PNG_COMMIT})
endif()
foreach(entry
        "lodepng.cpp=d98e1f40d303c1038a096ebf93b413a565a91cf2c72b9d2fa5c625c4279c3cb6"
        "lodepng.h=23c27abb06883ed98184d16d0b20771b526dca1e8e13236c2397316769c0dc8b")
    string(REPLACE "=" ";" entry "${entry}")
    list(GET entry 0 file)
    list(GET entry 1 hash)
    set(target ${IMAGE_CODEC_PNG_DIR}/${file})
    set(tmp_target "${IMAGE_CODEC_PNG_DIR}/.${file}.tmp")
    set(have "")
    file(MAKE_DIRECTORY "${IMAGE_CODEC_PNG_DIR}")
    foreach(attempt RANGE 1 3)
        if(EXISTS ${target})
            file(SHA256 ${target} have)
            if(have STREQUAL hash)
                break()
            endif()
            file(REMOVE ${target})
        endif()
        file(REMOVE ${tmp_target})
        file(DOWNLOAD
            https://raw.githubusercontent.com/lvandeve/lodepng/${IMAGE_CODEC_PNG_COMMIT}/${file}
            ${tmp_target} TLS_VERIFY ON STATUS status)
        if(EXISTS ${tmp_target})
            file(SHA256 ${tmp_target} have)
            if(have STREQUAL hash)
                file(RENAME ${tmp_target} ${target})
                break()
            endif()
            file(REMOVE ${tmp_target})
        endif()
    endforeach()
    if(EXISTS ${target})
        file(SHA256 ${target} have)
    endif()
    if(NOT have STREQUAL hash)
        message(FATAL_ERROR "lodepng: could not fetch ${file} with SHA256 ${hash} (${status})")
    endif()
endforeach()
add_library(image_codec_png STATIC ${IMAGE_CODEC_PNG_DIR}/lodepng.cpp)
target_include_directories(image_codec_png PUBLIC ${IMAGE_CODEC_PNG_DIR})

# Expose the original JPEG notices for production installation after the
# dependency build has downloaded its hash-verified source archive.
ExternalProject_Get_Property(${_luce_jpeg_name} SOURCE_DIR)
set(IMAGE_CODEC_JPEG_SOURCE_DIR "${SOURCE_DIR}")
unset(SOURCE_DIR)
