###############################################################################
# ROVKL - RISC-V Optimized Vector Kernel Library
# 
# Production-ready DSP & ML kernels with auto-tuning for RISC-V Vector Extension
# 
# Copyright (c) 2026 Yashodip More
# Licensed under MIT License
###############################################################################
cmake_minimum_required(VERSION 3.20)
project(rovkl
    VERSION 1.0.0
    DESCRIPTION "RISC-V Optimized Vector Kernel Library"
    LANGUAGES C
)

###############################################################################
# Build Options
###############################################################################
option(ROVKL_BUILD_TESTS      "Build test suite"          ON)
option(ROVKL_BUILD_BENCHMARKS "Build benchmark suite"     ON)
option(ROVKL_BUILD_SHARED     "Build shared library"      OFF)
option(ROVKL_ENABLE_PROFILING "Enable profiling API"      ON)
option(ROVKL_ENABLE_Q15       "Enable Q15 fixed-point"    ON)
option(ROVKL_ENABLE_Q31       "Enable Q31 fixed-point"    ON)
option(ROVKL_ENABLE_F64       "Enable float64 kernels"    ON)

# Auto-tuner tile size defaults (can be overridden by auto-tuner)
set(ROVKL_DEFAULT_TILE_M 64  CACHE STRING "Default tile M for GEMM")
set(ROVKL_DEFAULT_TILE_N 128 CACHE STRING "Default tile N for GEMM")
set(ROVKL_DEFAULT_TILE_K 64  CACHE STRING "Default tile K for GEMM")

###############################################################################
# Compiler Configuration
###############################################################################
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# RISC-V specific flags
if(CMAKE_CROSSCOMPILING)
    set(RISCV_ARCH "rv64gcv" CACHE STRING "RISC-V architecture string")
    set(RISCV_ABI  "lp64d"   CACHE STRING "RISC-V ABI")
    add_compile_options(
        -march=${RISCV_ARCH}
        -mabi=${RISCV_ABI}
    )
endif()

# Optimization flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -ffast-math -funroll-loops)
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O0 -g3 -DROVKL_DEBUG=1)
elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    add_compile_options(-O2 -g -DROVKL_DEBUG=1)
endif()

# Common warning flags
add_compile_options(
    -Wall -Wextra -Wpedantic
    -Wno-unused-parameter
    -Wno-sign-compare
)

###############################################################################
# Configure Header
###############################################################################
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/rovkl_config.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/rovkl_config.h
    @ONLY
)

###############################################################################
# Library Sources
###############################################################################
set(ROVKL_SOURCES
    src/core/utils.c
    src/dsp/fir_filter.c
    src/dsp/fft.c
    src/dsp/correlation.c
    src/blas/gemm.c
    src/blas/gemv.c
    src/blas/axpy.c
    src/ml/conv2d.c
    src/ml/softmax.c
    src/ml/layernorm.c
)

set(ROVKL_HEADERS
    include/rovkl.h
    include/rovkl_internal.h
    ${CMAKE_CURRENT_BINARY_DIR}/include/rovkl_config.h
)

###############################################################################
# Library Target
###############################################################################
if(ROVKL_BUILD_SHARED)
    add_library(rovkl SHARED ${ROVKL_SOURCES})
    set_target_properties(rovkl PROPERTIES
        VERSION   ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
else()
    add_library(rovkl STATIC ${ROVKL_SOURCES})
endif()

target_include_directories(rovkl
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(rovkl PUBLIC m)

# Define preprocessor macros
target_compile_definitions(rovkl PRIVATE
    ROVKL_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    ROVKL_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    ROVKL_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    $<$<BOOL:${ROVKL_ENABLE_PROFILING}>:ROVKL_ENABLE_PROFILING=1>
    $<$<BOOL:${ROVKL_ENABLE_Q15}>:ROVKL_ENABLE_Q15=1>
    $<$<BOOL:${ROVKL_ENABLE_Q31}>:ROVKL_ENABLE_Q31=1>
    $<$<BOOL:${ROVKL_ENABLE_F64}>:ROVKL_ENABLE_F64=1>
)

###############################################################################
# Tests
###############################################################################
if(ROVKL_BUILD_TESTS)
    enable_testing()

    set(TEST_SOURCES
        tests/test_dsp.c
        tests/test_blas.c
        tests/test_ml.c
    )

    foreach(test_src ${TEST_SOURCES})
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${test_src})
        target_link_libraries(${test_name} PRIVATE rovkl m)
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_BINARY_DIR}/include
        )
        add_test(
            NAME ${test_name}
            COMMAND ${test_name}
        )
    endforeach()
endif()

###############################################################################
# Benchmark
###############################################################################
if(ROVKL_BUILD_BENCHMARKS)
    add_executable(rovkl_benchmark benchmark/benchmark.c)
    target_link_libraries(rovkl_benchmark PRIVATE rovkl m)
    target_include_directories(rovkl_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR}/include
    )
endif()

###############################################################################
# Installation
###############################################################################
include(GNUInstallDirs)

install(TARGETS rovkl
    EXPORT rovklTargets
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(FILES
    include/rovkl.h
    include/rovkl_internal.h
    ${CMAKE_CURRENT_BINARY_DIR}/include/rovkl_config.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rovkl
)

install(EXPORT rovklTargets
    FILE        rovklTargets.cmake
    NAMESPACE   rovkl::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rovkl
)

# Generate package config
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rovklConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rovklConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/rovklConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rovkl
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/rovklConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/rovklConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rovkl
)

###############################################################################
# Summary
###############################################################################
message(STATUS "")
message(STATUS "=== ROVKL Build Configuration ===")
message(STATUS "  Version:       ${PROJECT_VERSION}")
message(STATUS "  Build Type:    ${CMAKE_BUILD_TYPE}")
message(STATUS "  C Compiler:    ${CMAKE_C_COMPILER}")
message(STATUS "  Tests:         ${ROVKL_BUILD_TESTS}")
message(STATUS "  Benchmarks:    ${ROVKL_BUILD_BENCHMARKS}")
message(STATUS "  Shared Lib:    ${ROVKL_BUILD_SHARED}")
message(STATUS "  Profiling:     ${ROVKL_ENABLE_PROFILING}")
message(STATUS "  Q15 Support:   ${ROVKL_ENABLE_Q15}")
message(STATUS "  Q31 Support:   ${ROVKL_ENABLE_Q31}")
message(STATUS "  F64 Support:   ${ROVKL_ENABLE_F64}")
message(STATUS "=================================")
message(STATUS "")
