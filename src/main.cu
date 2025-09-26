#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstring>
#include "utils.h"

// cpu impl
void matmul_cpu(const float*, const float*, float*, int, int, int);

// cuda impls
extern "C" void matmul_naive_cuda(const float*, const float*, float*, int, int, int);
extern "C" void matmul_tiled_cuda(const float*, const float*, float*, int, int, int, int);

static void cuda_check(cudaError_t e){ if(e!=cudaSuccess){std::cerr<<"CUDA "<<cudaGetErrorString(e)<<"\n"; std::abort();} }

int main(int argc, char** argv) {
    int M=1024, K=1024, N=1024, tile=16;
    if (argc>=4){ M=std::atoi(argv[1]); K=std::atoi(argv[2]); N=std::atoi(argv[3]); }
    if (argc>=5){ tile=std::atoi(argv[4]); }

    std::cout << "Sizes: M="<<M<<" K="<<K<<" N="<<N<<" tile="<<tile<<"\n";

    std::vector<float> A(M*K), B(K*N), Ccpu(M*N), Cnaive(M*N), Ctiled(M*N);
    fill_random(A); fill_random(B);

    // CPU
    double t0=now_ms(); matmul_cpu(A.data(), B.data(), Ccpu.data(), M,K,N); double t1=now_ms();
    std::cout << "CPU time: " << (t1-t0) << " ms\n";

    // Device buffers
    float *dA, *dB, *dC;
    cuda_check(cudaMalloc(&dA, A.size()*sizeof(float)));
    cuda_check(cudaMalloc(&dB, B.size()*sizeof(float)));
    cuda_check(cudaMalloc(&dC, Ccpu.size()*sizeof(float)));
    cuda_check(cudaMemcpy(dA, A.data(), A.size()*sizeof(float), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(dB, B.data(), B.size()*sizeof(float), cudaMemcpyHostToDevice));

    // Naive
    cuda_check(cudaMemset(dC, 0, Ccpu.size()*sizeof(float)));
    cudaDeviceSynchronize();
    double n0=now_ms(); matmul_naive_cuda(dA,dB,dC,M,K,N); cudaDeviceSynchronize(); double n1=now_ms();
    cuda_check(cudaMemcpy(Cnaive.data(), dC, Cnaive.size()*sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "Naive CUDA time: " << (n1-n0) << " ms | allclose: "
              << (allclose(Cnaive, Ccpu) ? "true":"false") << "\n";

    // Tiled
    cuda_check(cudaMemset(dC, 0, Ccpu.size()*sizeof(float)));
    cudaDeviceSynchronize();
    double g0=now_ms(); matmul_tiled_cuda(dA,dB,dC,M,K,N,tile); cudaDeviceSynchronize(); double g1=now_ms();
    cuda_check(cudaMemcpy(Ctiled.data(), dC, Ctiled.size()*sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "Tiled CUDA time: " << (g1-g0) << " ms | allclose: "
              << (allclose(Ctiled, Ccpu) ? "true":"false") << "\n";

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}