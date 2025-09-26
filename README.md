# CUDA MatMul (Naive + Tiled)

Low‑level CUDA implementation of matrix multiplication with:

- **CPU baseline** (triple loop)
- **Naive CUDA** (1 thread per output element)
- **Tiled CUDA** (shared memory; tile ∈ {8, 16, 32})

This repo showcases raw CUDA concepts: grids/blocks, thread indexing, shared memory tiling, host–device memory transfers, and GPU vs CPU benchmarking.

## Requirements

- NVIDIA GPU + CUDA toolkit  
- CMake ≥ 3.10  
- C++14 compiler (g++/clang++)  
- NVCC compatible with your CUDA toolkit  

## Build

```bash
mkdir build && cd build
cmake ..
make -j
```

## Run
```bash
# Usage: ./cuda_matmul M K N [tile]
./cuda_matmul 1024 1024 1024 16
```

## Args

- M K N -> multiply A(MxK) @ B(KxN) -> C(MxN)
- [tile] -> shared memory tile (optional; one of 8,16,32; default 16)

## What you’ll see
- CPU time (baseline)
- Naive CUDA time + correctness (allclose)
- Tiled CUDA time + correctness (allclose)

## Example output
```bash
Sizes: M=1024 K=1024 N=1024 tile=16
CPU time: 3750.19 ms
Naive CUDA time: 94.9064 ms | allclose: true
Tiled CUDA time: 0.411589 ms | allclose: true
```

## Notes
- Tiled kernel uses on-chip shared memory to reduce global loads and improve locality.
- You can try tile=8/16/32 larger tiles may help but can increase register/shared mem pressure depending on your GPU.