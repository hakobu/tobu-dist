// tobu (Experiment): Kernel des HF-Looped-Adapters (loop_hc.hpp). Copyright (c) 2026 hakobu, Apache-2.0.
// Laufen nur mit TOBU_FNX_LOOP_T ≥ 2 und Checkpoint; kein Kernel des heutigen Wegs ist betroffen.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
namespace gufo::models::flash_next_iq::rocm::loop_hc_kernels {

/// Beschreibt ein LoRA-B-Ziel für den gebündelten Decode-Aufruf (b_q8: [rank][out] in int8 + scale[rank], koalesziert über out).
struct LoraUpTargetI8 {
  const std::int8_t* b_q8{nullptr};  ///< [rank][out] int8
  const float* b_scale{nullptr};     ///< [rank] per-k-row FP32 dequant scale
  float* y{nullptr};                 ///< Basiszeiger der Ausgabe
  std::uint32_t u_off{0};
  std::uint32_t y_stride{0};
  std::uint32_t y_off{0};
  std::uint32_t out{0};
};

/// Fused multi-target coalesced int8 LoRA up-projection + add for decode batches (up to 4 targets in 1 launch):
///   y_m[t][y_off + o] += Σ_k int8(b_q8[k][o]) · (b_scale[k] · u[t][u_off + k])
void LoraUpAddMultiI8(const float* u, std::uint32_t u_stride, const LoraUpTargetI8* targets, std::uint32_t n_targets,
                      std::uint32_t rank, std::uint32_t rows, hipStream_t stream);

/// Fused int8 Cross-Pass-Mixer up-projection + combine (decode batches, zero hc_b_ round-trip):
void MixerUpCombineI8(float* res, const float* u, std::uint32_t u_stride, std::uint32_t u_off,
                      const std::int8_t* b_q8, const float* b_scale, std::uint32_t rank, const float* g,
                      const float* dk, std::uint32_t rows, std::uint32_t dim, hipStream_t stream);

/// Fused int8 Cross-Pass-Mixer up-projection + combine + next layer grouped RMSNorm + Q8_1 quantization (decode):
/// 640 threads/block (20 waves/block = 80 waves across 4 streams) with coalesced char4/float4 loads (hidden == 2560).
bool MixerUpCombineNormQ8I8(float* res, const float* u, std::uint32_t u_stride, std::uint32_t u_off,
                            const std::int8_t* b_q8, const float* b_scale, std::uint32_t rank, const float* g,
                            const float* dk, const float* next_gamma, float* xn, void* xn_q8_1, std::uint32_t rows,
                            std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream);

/// Eingang der Wiederholung: res[t][s][d] = a + gs ⊙ (ns · rms(a[t][s]) − a) + gm ⊙ delta, a = h0.
void EntryCombine(float* res, const float* h0, const float* ns, const float* delta, const float* gs, const float* gm,
                  std::uint32_t rows, std::uint32_t hidden, std::uint32_t streams, hipStream_t stream);

/// Open-Channel v4 Eingang: s_hat = rms_match(ns, a), delta_hat = rms_match(delta, a), gs/gm schon tanh.
void EntryCombineV4(float* res, const float* h0, const float* ns, const float* delta, const float* gs, const float* gm,
                    std::uint32_t rows, std::uint32_t hidden, std::uint32_t streams, hipStream_t stream);

/// Cross-Pass-Mixer (Prefill nach hipblasGemmEx): res += dk ⊙ res + g ⊙ delta   (je Zeile dim Werte, float4)
void MixerCombine(float* res, const float* delta, const float* g, const float* dk, std::uint32_t rows,
                  std::uint32_t dim, hipStream_t stream);

/// Open-Channel v4 Cross-Pass-Mixer: delta_hat = rms_match(delta, res) je Strom, res = (1 + dk) ⊙ res + g ⊙ delta_hat.
void MixerCombineV4(float* res, const float* delta, const float* g, const float* dk, std::uint32_t rows,
                    std::uint32_t hidden, std::uint32_t streams, hipStream_t stream);

/// LoopCD-Hidden, geschützt (je Token über den HC-Vektor dim): Ausreißer-Kanäle (|m| > thr·rms, thr 0 = keine) und
/// Nicht-Denk-Token (mask[t] = 0; mask null = alle) bleiben unverändert, RMS-Abgleich über die übrigen Kanäle.
void LoopCd(float* res, const float* ref, const float* mask, float omega, float thr, std::uint32_t rows,
            std::uint32_t dim, hipStream_t stream);

/// y += x (count Werte)
void AddInPlace(float* y, const float* x, std::size_t count, hipStream_t stream);

/// Float32 -> F16 Zeilen-Konvertierung für kompakte LoRA-/Mixer-Zwischenwerte (u_half für hipblasGemmEx).
void CastF32ToF16(const float* src, __half* dst, std::size_t count, hipStream_t stream);

}  // namespace gufo::models::flash_next_iq::rocm::loop_hc_kernels
