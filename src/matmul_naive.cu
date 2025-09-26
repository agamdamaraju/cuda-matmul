#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" __global__
void matmul_naive_kernel(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int K, int N) {
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.f;
        for (int t=0;t<K;++t) acc += A[row*K+t]*B[t*N+col];
        C[row*N+col] = acc;
    }
}

inline void cuda_check(cudaError_t e){ if(e!=cudaSuccess){printf("CUDA err %s\n", cudaGetErrorString(e)); abort(); } }

extern "C" void matmul_naive_cuda(const float* dA, const float* dB, float* dC, int M, int K, int N) {
    dim3 block(16,16);
    dim3 grid((N+15)/16, (M+15)/16);
    matmul_naive_kernel<<<grid,block>>>(dA,dB,dC,M,K,N);
    cuda_check(cudaGetLastError());
}