// tobu (TOB-71): winziger CPU-Ersatz für HIP-Kernel ohne Barrieren (ein Thread = eigene Ausgaben). Nur für Tests ohne GPU.
// Copyright (c) 2026 hakobu, Apache-2.0.
#pragma once
#include <cmath>
#include <cstddef>
#define __global__ static
#define __device__ static
using hipStream_t = void*;
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline dim3 blockIdx, blockDim, threadIdx;
template <class F, class... A>
void hipLaunchKernelGGL(F f, dim3 grid, dim3 block, std::size_t, hipStream_t, A... a) {
  blockDim = block;
  for (unsigned b = 0; b < grid.x; ++b)
    for (unsigned t = 0; t < block.x; ++t) {
      blockIdx = dim3(b, 0, 0);
      threadIdx = dim3(t, 0, 0);
      f(a...);
    }
}
