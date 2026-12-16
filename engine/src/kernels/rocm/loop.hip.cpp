// tobu (TOB-88, Experiment): siehe loop_kernels.hpp. Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code.
// Jeder Thread schreibt genau seine eigenen Ausgaben (keine Barrieren, kein gemeinsamer Speicher), damit der
// CPU-Test (tests/loop_cpu_test.cpp) dieselben Kernel ausführt.
#include "kernels/rocm/loop_kernels.hpp"

#include <cstddef>

namespace gufo::models::flash_next_iq::rocm::loop_kernels {
namespace {

constexpr std::uint32_t kThreads = 256;

__device__ std::uint32_t Index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

// Ein Thread je (Zeile, r): rank ≤ 64, beim Decode also ≤ 64 Threads über 10.240 Spalten. Für das Experiment genügt
// das (ein Bruchteil einer Schicht); bei Bedarf später als Block-Reduktion.
__global__ void LoraDownKernel(const float* x, const float* a, float* u, std::uint32_t rows, std::uint32_t dim,
                               std::uint32_t rank) {
  const std::uint32_t n = Index();
  if (n >= rows * rank)
    return;
  const std::size_t t = n / rank, r = n % rank;
  const float* xr = x + t * dim;
  const float* ar = a + r * dim;
  float sum = 0.0f;
  for (std::uint32_t j = 0; j < dim; ++j)
    sum += ar[j] * xr[j];
  u[n] = sum;
}

__global__ void MixApplyKernel(float* x, const float* h0, const float* decay, const float* b, const float* u,
                               std::uint32_t rows, std::uint32_t dim, std::uint32_t rank) {
  const std::uint32_t n = Index();
  if (n >= rows * dim)
    return;
  const std::size_t t = n / dim, j = n % dim;
  float delta = decay[j] * (h0[n] - x[n]);
  for (std::uint32_t r = 0; r < rank; ++r)
    delta += b[j * rank + r] * u[t * rank + r];
  x[n] += delta;
}

dim3 Grid(std::size_t count) {
  return dim3(static_cast<std::uint32_t>((count + kThreads - 1) / kThreads));
}

}  // namespace

void LoraDown(const float* x, const float* a, float* u, std::uint32_t rows, std::uint32_t dim, std::uint32_t rank,
              hipStream_t stream) {
  if (rank == 0 || rows == 0)
    return;
  hipLaunchKernelGGL(LoraDownKernel, Grid(std::size_t{rows} * rank), dim3(kThreads), 0, stream, x, a, u, rows, dim,
                     rank);
}

void MixApply(float* x, const float* h0, const float* decay, const float* b, const float* u, std::uint32_t rows,
              std::uint32_t dim, std::uint32_t rank, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(MixApplyKernel, Grid(std::size_t{rows} * dim), dim3(kThreads), 0, stream, x, h0, decay, b, u,
                     rows, dim, rank);
}

}  // namespace gufo::models::flash_next_iq::rocm::loop_kernels
