// tobu (TOB-88, Experiment): Kernel des Loop-Adapters. Copyright (c) 2026 hakobu, Apache-2.0.
// Läuft nur bei aktivem Plan mit Adapter-Datei (siehe loop_plan.hpp); kein Kernel des heutigen Wegs ist betroffen.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::flash_next_iq::rocm::loop_kernels {

/// u[t][r] = Σ_j a[r][j] · x[t][j]   (x: rows × dim, a: rank × dim, u: rows × rank)
void LoraDown(const float* x, const float* a, float* u, std::uint32_t rows, std::uint32_t dim, std::uint32_t rank,
              hipStream_t stream);
/// x[t][j] += decay[j] · (h0[t][j] − x[t][j]) + Σ_r b[j][r] · u[t][r]   (b: dim × rank)
void MixApply(float* x, const float* h0, const float* decay, const float* b, const float* u, std::uint32_t rows,
              std::uint32_t dim, std::uint32_t rank, hipStream_t stream);

}  // namespace gufo::models::flash_next_iq::rocm::loop_kernels
