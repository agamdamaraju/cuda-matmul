#include <vector>

void matmul_cpu(const float* A, const float* B, float* C, int M, int K, int N) {
    for (int i=0;i<M;++i) {
        for (int j=0;j<N;++j) {
            float acc = 0.0f;
            for (int k=0;k<K;++k) acc += A[i*K+k]*B[k*N+j];
            C[i*N+j] = acc;
        }
    }
}