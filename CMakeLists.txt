cmake_minimum_required(VERSION 3.14...3.28)
project("BitStream-CPU" C CXX)

set(LLAMA_VERSION_MAJOR 1)
set(LLAMA_VERSION_MINOR 1)
set(LLAMA_VERSION_PATCH 0)
set(LLAMA_VERSION_BASE "${LLAMA_VERSION_MAJOR}.${LLAMA_VERSION_MINOR}.${LLAMA_VERSION_PATCH}")
set(LLAMA_VERSION "${LLAMA_VERSION_BASE}-bitstream")

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Enforce 100% pure-CPU self-contained static executables inside BitStream-CPU/bin
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Static self-contained binaries" FORCE)
set(GGML_METAL        OFF CACHE BOOL "Disable Metal GPU" FORCE)
set(GGML_BLAS         OFF CACHE BOOL "Disable BLAS" FORCE)
set(GGML_ACCELERATE   OFF CACHE BOOL "Disable Apple Accelerate" FORCE)
set(GGML_CUDA         OFF CACHE BOOL "Disable CUDA" FORCE)
set(GGML_VULKAN       OFF CACHE BOOL "Disable Vulkan" FORCE)
set(GGML_SYCL         OFF CACHE BOOL "Disable SYCL" FORCE)
set(GGML_HIP          OFF CACHE BOOL "Disable HIP" FORCE)
set(GGML_OPENCL       OFF CACHE BOOL "Disable OpenCL" FORCE)
set(GGML_RPC          OFF CACHE BOOL "Disable RPC" FORCE)
set(GGML_CCACHE       OFF CACHE BOOL "Disable ccache" FORCE)
set(GGML_OPENMP       OFF CACHE BOOL "Disable OpenMP" FORCE)
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/engine/cmake/")
include("${CMAKE_CURRENT_SOURCE_DIR}/engine/cmake/common.cmake")

add_subdirectory(engine/ggml)
add_subdirectory(engine/src)
add_subdirectory(src)

