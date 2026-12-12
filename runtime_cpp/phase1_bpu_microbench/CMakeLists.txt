cmake_minimum_required(VERSION 3.10)
project(phase1_bpu_microbench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")

find_path(HBDNN_INCLUDE_DIR
    NAMES dnn/hb_dnn.h
    PATHS /usr/include /usr/local/include
)

find_library(HBDNN_LIBRARY
    NAMES dnn
    PATHS /usr/lib /usr/lib/hbbpu /usr/lib/aarch64-linux-gnu /usr/local/lib
)

if(NOT HBDNN_INCLUDE_DIR)
    message(FATAL_ERROR "未找到 dnn/hb_dnn.h，请确认已在 RDK X3 板端安装 hobot-dnn 开发包")
endif()

if(NOT HBDNN_LIBRARY)
    message(FATAL_ERROR "未找到 libdnn.so，请确认板端运行时库路径")
endif()

message(STATUS "HBDNN_INCLUDE_DIR = ${HBDNN_INCLUDE_DIR}")
message(STATUS "HBDNN_LIBRARY     = ${HBDNN_LIBRARY}")

add_executable(bpu_conv1x1_bench bpu_conv1x1_bench.cpp)
target_include_directories(bpu_conv1x1_bench PRIVATE ${HBDNN_INCLUDE_DIR})
target_link_libraries(bpu_conv1x1_bench PRIVATE ${HBDNN_LIBRARY} pthread dl rt)
