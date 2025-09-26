cmake_minimum_required(VERSION 3.10)
project(cuda-matmul-naive-tiled LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

add_executable(cuda_matmul
    src/main.cu
    src/matmul_cpu.cpp
    src/matmul_naive.cu
    src/matmul_tiled.cu
)

set_target_properties(cuda_matmul PROPERTIES CUDA_SEPARABLE_COMPILATION ON)