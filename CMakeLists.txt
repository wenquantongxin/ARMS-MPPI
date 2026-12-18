# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(ARMS_MPPI LANGUAGES CXX CUDA)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    message(FATAL_ERROR "The SIMPACK Realtime host requires Linux x86_64")
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "GCC 13 or newer is required")
endif()
set(SIMPACK_ROOT "" CACHE PATH "SIMPACK 2021x installation")
set(rt "${SIMPACK_ROOT}/run/realtime")
foreach(file IN ITEMS "${rt}/spck_rt.h" "${rt}/spck_rt_v1.h" "${rt}/linux64/libspck_rt.a"
                      "${SIMPACK_ROOT}/run/bin/linux64/simpack-slv")
    if(NOT EXISTS "${file}")
        message(FATAL_ERROR "Missing ${file}. Set SIMPACK_ROOT to the SIMPACK 2021x installation.")
    endif()
endforeach()
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_path(CURAND_INCLUDE_DIR curand_kernel.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)

add_library(arms_controller SHARED src/controller.cu src/wheel/allocator.cu)
target_include_directories(arms_controller PUBLIC include PRIVATE src third_party ${CURAND_INCLUDE_DIR})
set_target_properties(arms_controller PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_options(arms_controller PRIVATE --fmad=false --expt-relaxed-constexpr -Xcompiler=-fvisibility=hidden)

add_executable(arms_mppi cosim/main.cpp cosim/realtime.cpp)
target_compile_features(arms_mppi PRIVATE cxx_std_20)
target_compile_options(arms_mppi PRIVATE -ffp-contract=off -fno-fast-math)
target_include_directories(arms_mppi PRIVATE src third_party)
target_include_directories(arms_mppi SYSTEM PRIVATE "${rt}")
target_compile_definitions(arms_mppi PRIVATE SPCK_RT_API=2
    SIMPACK_ROOT="${SIMPACK_ROOT}" PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(arms_mppi PRIVATE arms_controller "${rt}/linux64/libspck_rt.a"
    Threads::Threads rt m ${CMAKE_DL_LIBS})
