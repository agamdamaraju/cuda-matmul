#pragma once
#include <random>
#include <vector>
#include <chrono>
#include <iostream>
#include <cmath>

inline void fill_random(std::vector<float>& v) {
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline bool allclose(const std::vector<float>& A, const std::vector<float>& B,
                     float atol=1e-4f, float rtol=1e-4f) {
    if (A.size() != B.size()) return false;
    for (size_t i=0;i<A.size();++i) {
        float diff = std::fabs(A[i]-B[i]);
        float tol = atol + rtol*std::fabs(B[i]);
        if (diff > tol) return false;
    }
    return true;
}