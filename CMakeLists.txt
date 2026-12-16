cmake_minimum_required(VERSION 3.16)

set(QUINCET_VERSION "" CACHE STRING "Override project version (default: derived from git tag)")
if(NOT QUINCET_VERSION)
    find_package(Git QUIET)
    if(Git_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" describe --tags --abbrev=0 --match "v[0-9]*.[0-9]*.[0-9]*"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE _quincet_git_tag
            RESULT_VARIABLE _quincet_git_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_quincet_git_rc EQUAL 0 AND _quincet_git_tag MATCHES "^v([0-9]+\\.[0-9]+\\.[0-9]+)")
            set(QUINCET_VERSION "${CMAKE_MATCH_1}")
        endif()
    endif()
endif()
if(NOT QUINCET_VERSION)
    set(QUINCET_VERSION "0.0.0")
endif()

project(quincet VERSION ${QUINCET_VERSION} LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(QUINCET_CLI_DISPATCH "Select the x86-64 CLI codec at runtime" OFF)

add_library(quincet INTERFACE)
target_include_directories(quincet INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

add_executable(quincet_cli src/quincet_cli.c)
set_target_properties(quincet_cli PROPERTIES OUTPUT_NAME quincet)
if(MSVC)
    target_compile_definitions(quincet_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
elseif(UNIX)
    target_compile_options(quincet_cli PRIVATE -Wall -Wextra -Werror)
endif()

if(QUINCET_CLI_DISPATCH)
    include(CheckCSourceCompiles)
    check_c_source_compiles("
        #if (!defined(__x86_64__) && !defined(_M_X64)) || defined(_M_ARM64EC)
        #error Expected x86-64
        #endif
        int main(void) { return 0; }
    " QUINCET_TARGET_X64)
    if(NOT QUINCET_TARGET_X64)
        message(FATAL_ERROR "QUINCET_CLI_DISPATCH requires an x86-64 target")
    endif()

    set(codec_base)
    if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
        set(codec_fp /fp:precise)
        set(codec_isa /arch:AVX2)
    elseif(MSVC)
        set(codec_fp /clang:-ffp-contract=off)
        set(codec_isa /clang:-mavx2 /clang:-mbmi2)
    else()
        set(codec_fp -ffp-contract=off)
        set(codec_base -march=x86-64 -mtune=generic)
        set(codec_isa -mavx2 -mbmi2)
    endif()
    target_compile_options(quincet_cli PRIVATE ${codec_base})

    foreach(codec IN ITEMS quincet_baseline quincet_avx2)
        add_library(${codec} OBJECT src/quincet_codec.c)
        target_link_libraries(${codec} PRIVATE quincet)
        target_compile_options(${codec} PRIVATE ${codec_fp} ${codec_base})
        set_property(TARGET ${codec} PROPERTY INTERPROCEDURAL_OPTIMIZATION OFF)
    endforeach()
    target_compile_definitions(quincet_baseline PRIVATE QUINCET_NO_SIMD)
    target_compile_options(quincet_avx2 PRIVATE ${codec_isa})

    add_library(quincet_dispatch OBJECT src/quincet_dispatch.c)
    target_link_libraries(quincet_dispatch PUBLIC quincet)
    target_compile_options(quincet_dispatch PRIVATE ${codec_base})
    target_compile_definitions(quincet_dispatch PUBLIC QUINCET_CLI_DISPATCH)
    if(MSVC)
        target_compile_definitions(quincet_dispatch PUBLIC _CRT_SECURE_NO_WARNINGS)
    elseif(UNIX)
        target_link_libraries(quincet_dispatch PUBLIC m)
    endif()
    # The two codec objects need separate paths because their filenames match.
    set(dispatch_objects quincet_dispatch quincet_baseline quincet_avx2)
    target_link_libraries(quincet_cli PRIVATE ${dispatch_objects})
else()
    target_link_libraries(quincet_cli PRIVATE quincet)
    if(UNIX)
        target_link_libraries(quincet_cli PRIVATE m)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_quincet tests/test_quincet.c)
    target_link_libraries(test_quincet PRIVATE quincet)
    if(UNIX)
        target_link_libraries(test_quincet PRIVATE m)
        target_compile_options(test_quincet PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_quincet COMMAND test_quincet)

    add_executable(test_quincet_scalar tests/test_quincet.c)
    target_compile_definitions(test_quincet_scalar PRIVATE QUINCET_NO_SIMD)
    target_link_libraries(test_quincet_scalar PRIVATE quincet)
    if(UNIX)
        target_link_libraries(test_quincet_scalar PRIVATE m)
        target_compile_options(test_quincet_scalar PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_quincet_scalar COMMAND test_quincet_scalar)

    if(QUINCET_CLI_DISPATCH)
        add_executable(test_quincet_dispatch tests/test_quincet.c)
        target_link_libraries(test_quincet_dispatch PRIVATE ${dispatch_objects})
        target_compile_options(test_quincet_dispatch PRIVATE ${codec_base})
        add_test(NAME test_dispatch COMMAND test_quincet_dispatch)
        add_test(NAME test_dispatch_baseline COMMAND test_quincet_dispatch)
        add_test(NAME test_cli_baseline COMMAND quincet_cli --backend)
        set_tests_properties(test_dispatch_baseline test_cli_baseline PROPERTIES
            ENVIRONMENT "QUINCET_FORCE_BASELINE=1")
        set_tests_properties(test_cli_baseline PROPERTIES PASS_REGULAR_EXPRESSION "^SCALAR")
    endif()
endif()
