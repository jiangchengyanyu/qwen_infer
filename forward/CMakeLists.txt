cmake_minimum_required(VERSION 3.16)
project(qwen2_infer LANGUAGES CXX)

# C++17，禁用编译器扩展（更严格、更可移植）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 默认 Release（-O3 -DNDEBUG）；调试时手动 -DCMAKE_BUILD_TYPE=Debug
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 可执行目标：列明所有 .cpp。以后每新增一个源文件，在下面加一行。
add_executable(qwen2_infer
    src/main.cpp
    src/weights.cpp
    src/tensor.cpp
    src/ops.cpp
    src/rmsnorm.cpp
    src/linear.cpp
    src/attention.cpp
    src/mlp.cpp
    src/transformer_block.cpp
    src/qwen2_model.cpp
)

# 让各 .cpp 能直接 #include "weights.h"（头文件都在 src/ 下）
target_include_directories(qwen2_infer PRIVATE src)

# 严格告警
target_compile_options(qwen2_infer PRIVATE -Wall -Wextra)

# 可选：本机 CPU 指令优化，对手写 GEMM 提速明显；代价是失去跨机可移植性
target_compile_options(qwen2_infer PRIVATE -march=native)

# OpenMP 多线程：并行 matvec 的外循环（每个输出行互不依赖）
find_package(OpenMP REQUIRED)
target_link_libraries(qwen2_infer PRIVATE OpenMP::OpenMP_CXX)

# 等 tests/ 建起来后再开：
# enable_testing()
# add_subdirectory(tests)
