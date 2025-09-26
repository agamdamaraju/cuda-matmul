#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

template<int TILE>
__global__ void matmul_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y*TILE + threadIdx.y;
    int col = blockIdx.x*TILE + threadIdx.x;

    float acc = 0.f;
    int tiles = (K + TILE - 1)/TILE;

    for (int t=0;t<tiles;++t){
        int aRow=row, aCol=t*TILE+threadIdx.x;
        int bRow=t*TILE+threadIdx.y, bCol=col;

        As[threadIdx.y][threadIdx.x] = (aRow<M && aCol<K) ? A[aRow*K + aCol] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (bRow<K && bCol<N) ? B[bRow*N + bCol] : 0.f;
        __syncthreads();

        #pragma unroll
        for (int k=0;k<TILE;++k) acc += As[threadIdx.y][k]*Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row<M && col<N) C[row*N+col]=acc;
}

inline void cuda_check2(cudaError_t e){ if(e!=cudaSuccess){printf("CUDA err %s\n", cudaGetErrorString(e)); abort(); } }

extern "C" void matmul_tiled_cuda(const float* dA, const float* dB, float* dC, int M, int K, int N, int tile){
    dim3 block(tile, tile);
    dim3 grid((N+tile-1)/tile, (M+tile-1)/tile);
    switch(tile){
        case 8:  matmul_tiled_kernel<8> <<<grid,block>>>(dA,dB,dC,M,K,N); break;
        case 16: matmul_tiled_kernel<16><<<grid,block>>>(dA,dB,dC,M,K,N); break;
        case 32: matmul_tiled_kernel<32><<<grid,block>>>(dA,dB,dC,M,K,N); break;
        default: matmul_tiled_kernel<16><<<grid,dim3(16,16)>>>(dA,dB,dC,M,K,N);
    }
    cuda_check2(cudaGetLastError());
}