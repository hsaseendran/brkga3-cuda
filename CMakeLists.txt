cmake_minimum_required(VERSION 3.18)
project(brkga3 LANGUAGES CXX CUDA)

# ============================================================================
# Standards
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target GPU architecture. Default = Ada Lovelace (L40S / RTX 40xx = SM 8.9).
# Override on the command line, e.g.:  cmake -DCMAKE_CUDA_ARCHITECTURES="80;86;89" ..
#   80 = A100, 86 = A10/RTX 30xx, 89 = L40S/RTX 40xx, 90 = H100
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

# Default to a Release build if the user didn't pick one.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ============================================================================
# CUDA Toolkit (provides CUB, cuRAND)
# ============================================================================
find_package(CUDAToolkit 12.0 REQUIRED)

# Vendored, header-only ALNS framework (used for warm-start in tsp / vrp_rpd).
set(ALNS_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/alns/include)
set(ALNS_EXAMPLES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/alns/examples)

# ============================================================================
# Core library
# ============================================================================
add_library(brkga3
    src/config.cpp
    src/brkga.cu
    src/population.cu
    src/island_manager.cu
    src/kernels/evolve.cu
    src/kernels/transpose.cu
    src/kernels/sort.cu
    src/kernels/sort_strategies.cu
    src/kernels/bb_segsort_impl.cu
)

target_include_directories(brkga3
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(brkga3
    PUBLIC
        CUDA::cudart
        CUDA::curand
)

set_target_properties(brkga3 PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(brkga3 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -Xcompiler=-Wall,-Wextra
    >
)

target_compile_options(brkga3 PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:
        -G -lineinfo
    >
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:
        -O3 --use_fast_math
    >
)

target_compile_definitions(brkga3 PUBLIC
    $<$<CONFIG:Debug>:BRKGA3_LOG_LEVEL=4>
    $<$<CONFIG:Release>:BRKGA3_LOG_LEVEL=2>
)

# ============================================================================
# Examples
# ============================================================================
option(BRKGA3_BUILD_EXAMPLES "Build example applications" ON)

if(BRKGA3_BUILD_EXAMPLES)
    set(EXAMPLES_COMMON_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples/common)

    # --- TSP (ALNS warm-start available via --warm-start) ---
    add_executable(brkga3_tsp examples/tsp/main.cu)
    target_include_directories(brkga3_tsp PRIVATE
        ${EXAMPLES_COMMON_DIR}
        ${ALNS_INCLUDE_DIR}
        ${ALNS_EXAMPLES_DIR}/tsp
    )
    target_link_libraries(brkga3_tsp PRIVATE brkga3)

    # --- CVRP (cold-start only, no external deps) ---
    add_executable(brkga3_cvrp examples/cvrp/main.cu)
    target_include_directories(brkga3_cvrp PRIVATE ${EXAMPLES_COMMON_DIR})
    target_link_libraries(brkga3_cvrp PRIVATE brkga3)

    # --- SCP (cold-start only, no external deps) ---
    add_executable(brkga3_scp examples/scp/main.cu)
    target_include_directories(brkga3_scp PRIVATE ${EXAMPLES_COMMON_DIR})
    target_link_libraries(brkga3_scp PRIVATE brkga3)

    # --- VRP-RPD (ALNS warm-start) ---
    add_executable(brkga3_vrp_rpd examples/vrp_rpd/main.cu)
    target_include_directories(brkga3_vrp_rpd PRIVATE
        ${EXAMPLES_COMMON_DIR}
        ${ALNS_INCLUDE_DIR}
        ${ALNS_EXAMPLES_DIR}/vrp_rpd
    )
    target_link_libraries(brkga3_vrp_rpd PRIVATE brkga3)
endif()
