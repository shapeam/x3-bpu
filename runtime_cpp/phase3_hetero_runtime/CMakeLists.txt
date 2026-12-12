cmake_minimum_required(VERSION 3.10)
project(phase3_hetero_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=armv8-a+simd -ffast-math -fno-math-errno -Wall -Wextra")

find_package(OpenMP)

find_path(HBDNN_INCLUDE_DIR
    NAMES dnn/hb_dnn.h
    PATHS /usr/include /usr/local/include
)

find_library(HBDNN_LIBRARY
    NAMES dnn
    PATHS /usr/lib /usr/lib/hbbpu /usr/lib/aarch64-linux-gnu /usr/local/lib
)

if(NOT HBDNN_INCLUDE_DIR OR NOT HBDNN_LIBRARY)
    message(FATAL_ERROR "未找到 Horizon hbDNN 头文件或 libdnn.so")
endif()

add_executable(hetero_bench
    main_bench.cpp
    neon_ops.cpp
    bert_tiny_runner.cpp
    smollm2_runner.cpp
)

target_include_directories(hetero_bench PRIVATE ${HBDNN_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hetero_bench PRIVATE ${HBDNN_LIBRARY} pthread dl rt)
if(OpenMP_CXX_FOUND)
    target_link_libraries(hetero_bench PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(hetero_bench PRIVATE HAVE_OPENMP=1)
endif()
