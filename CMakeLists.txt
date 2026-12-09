cmake_minimum_required(VERSION 3.16)
project(ranset VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(RANSET_BUILD_CLI "Build the ranset CLI tool" ON)
option(RANSET_BUILD_SHARED "Build shared library instead of static" OFF)
option(RANSET_BUILD_TESTS "Build unit and integration tests" ON)

set(RANSET_CORE_SOURCES
    src/entropy.c
    src/transform.c
    src/container.c
    src/codec.c
    src/seq.c
)

find_package(Threads REQUIRED)

if(RANSET_BUILD_SHARED)
    add_library(ranset SHARED ${RANSET_CORE_SOURCES})
else()
    add_library(ranset STATIC ${RANSET_CORE_SOURCES})
endif()
add_library(ranset::ranset ALIAS ranset)

target_include_directories(ranset
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(ranset PUBLIC Threads::Threads)
if(UNIX)
    target_link_libraries(ranset PUBLIC m)
endif()

if(MSVC)
    target_compile_options(ranset PRIVATE /W4 /O2)
else()
    target_compile_options(ranset PRIVATE -Wall -Wextra)
endif()

if(RANSET_BUILD_CLI)
    add_executable(ranset_cli src/cli.c)
    set_target_properties(ranset_cli PROPERTIES OUTPUT_NAME ranset)
    target_link_libraries(ranset_cli PRIVATE ranset)
endif()

if(RANSET_BUILD_TESTS)
    include(CTest)
    enable_testing()

    foreach(t test_entropy test_transform test_container test_codec test_seq)
        add_executable(${t} tests/${t}.c)
        target_link_libraries(${t} PRIVATE ranset)
        if(UNIX AND NOT APPLE)
            target_compile_definitions(${t} PRIVATE _POSIX_C_SOURCE=200809L)
        endif()
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
endif()
