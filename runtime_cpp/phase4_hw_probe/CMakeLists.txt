cmake_minimum_required(VERSION 3.10)
project(phase4_hw_probe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=armv8-a+simd -ffast-math -fno-math-errno -Wall -Wextra")

find_package(OpenMP)
find_path(HBDNN_INCLUDE_DIR NAMES dnn/hb_dnn.h PATHS /usr/include /usr/local/include)
find_library(HBDNN_LIBRARY NAMES dnn PATHS /usr/lib /usr/lib/hbbpu /usr/lib/aarch64-linux-gnu /usr/local/lib)

add_executable(hw_probe
    hw_probe.cpp
    ../phase3_hetero_runtime/neon_ops.cpp
)

target_include_directories(hw_probe PRIVATE
    ${HBDNN_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../phase3_hetero_runtime
)
target_link_libraries(hw_probe PRIVATE ${HBDNN_LIBRARY} pthread dl rt)
if(OpenMP_CXX_FOUND)
    target_link_libraries(hw_probe PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(hw_probe PRIVATE HAVE_OPENMP=1)
endif()
