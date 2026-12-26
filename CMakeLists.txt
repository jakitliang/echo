cmake_minimum_required(VERSION 3.24)
project(Echo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ----- Build options -----

option(ECHO_WITH_OPENVINO "Build the official OpenVINO NPU adapter" OFF)
option(ECHO_BUILD_TESTS "Build independent Echo tests" ON)

# ----- Dependencies -----

include(FetchContent)

FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(json)

FetchContent_Declare(
    boost
    URL https://archives.boost.io/release/1.88.0/source/boost_1_88_0.tar.bz2
    URL_HASH SHA256=46d9d2c06637b219270877c9e16155cbd015b6dc84349af064c088e9b5b12f7b
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR echo-header-only-no-subproject
)
FetchContent_MakeAvailable(boost)

find_package(Threads REQUIRED)
if (ECHO_WITH_OPENVINO)
    find_package(OpenVINOGenAI 2026.4 REQUIRED)
endif ()

function(echo_warnings target)
    if (MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /EHsc /MP1)
    else ()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif ()
endfunction()

if (NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif ()

add_subdirectory(src)

if (ECHO_BUILD_TESTS)
    enable_testing()
endif ()

if (ECHO_BUILD_TESTS OR ECHO_WITH_OPENVINO)
    add_subdirectory(tests)
endif ()
