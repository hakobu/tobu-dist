// Provably lossless Cauchy-Schwarz Q2/Q3 target lm_head screen (exact Q6_K rescore).
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0,
// and llama.cpp/ggml (MIT).
#include "fniq_mmq_prelude.h"
#include "head_screen.hpp"

namespace fniq_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
#define FNIQ_HAS_RAW_BUF 1
__device__ __forceinline__ auto d_buf_rsrc(const void* ptr, uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), short(0), bytes, 0x31004000);
}
#else
#define FNIQ_HAS_RAW_BUF 0
#endif

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

// Exact bit-identical Q6_K x Q8_1 dot product matching mul_mat_vec_q_dense<Q6_K> & mul_mat_vec_q6k_dense_2row.
__device__ __forceinline__ float d_score_q6k_row(const block_q6_K* __restrict__ wbase,
                                                 const block_q8_1* __restrict__ x_row,
                                                 int row, int k) {
  constexpr int qk = QK_K;
  constexpr int qi = QI6_K;
  constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x & 31;
  const int blocks_per_row = k / qk;
  const int iqs = vdr * (lane % (qi / vdr));
  const int bq8_offset =
      2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset =
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  const int qh_idx = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
  const int q8_idx = iqs % QI8_1;

  float sum = 0.0f;
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const block_q8_1* bq8 = x_row + kb * (qk / QK8_1);
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
      u[i] = get_int_b4(bq8[bq8_offset + 2 * i].qs, q8_idx);
      d8[i] = __low2float(bq8[bq8_offset + 2 * i].ds);
    }
    const block_q6_K* bq = wbase + static_cast<size_t>(row) * blocks_per_row + kb;
    const int vl = get_int_b2(bq->ql, iqs);
    const int vh = get_int_b2(bq->qh, qh_idx) >> vh_shift;
    const int8_t* scales = bq->scales + scale_offset;
    const float dw = __half2float(bq->d);
    sum += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, dw, d8);
  }
  return warp_reduce_sum<32>(sum);
}

// Build Q2-g32 or Q3-g32 coarse weights + exact Cauchy-Schwarz radius from Q6_K output.weight.
template<bool kQ3>
__global__ void __launch_bounds__(128)
k_head_screen_build_q6k(const block_q6_K* __restrict__ W,
                        uint64_t* __restrict__ q2_w,
                        uint32_t* __restrict__ q3_hi,
                        uint16_t* __restrict__ q_sc,
                        float* __restrict__ out_radius,
                        int M, int K) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row  = static_cast<int>(blockIdx.x) * 4 + wave;
  if (row >= M) return;

  const int nb256 = K >> 8;
  const int nb32  = K >> 5;
  const block_q6_K* w_row = W + static_cast<size_t>(row) * nb256;

  float ee = 0.0f;
  float ww = 0.0f;
  constexpr float kMaxLevel = kQ3 ? 7.0f : 3.0f;
  constexpr float kHalfShift = kQ3 ? 3.5f : 1.5f;
  constexpr int   kMaxCode = kQ3 ? 7 : 3;
  static constexpr float kMults[8] = {1.00f, 0.91f, 0.82f, 0.74f, 0.66f, 0.58f, 0.50f, 0.42f};

  for (int g = lane; g < nb32; g += 32) {
    const int b   = g >> 3;
    const int sub = g & 7;
    const int n128 = sub >> 2;
    const int q32  = sub & 3;
    const block_q6_K& blk = w_row[b];
    const float d_blk = __half2float(blk.d);
    const uint8_t* ql_n = blk.ql + n128 * 64;
    const uint8_t* qh_n = blk.qh + n128 * 32;
    const int8_t*  sc_n = blk.scales + n128 * 8;

    float wv[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int is = j >> 4;
      int q = 0;
      int sc = 0;
      if (q32 == 0) {
        q = static_cast<int>((ql_n[j] & 0x0Fu) | (((qh_n[j] >> 0) & 3u) << 4)) - 32;
        sc = sc_n[is + 0];
      } else if (q32 == 1) {
        q = static_cast<int>((ql_n[j + 32] & 0x0Fu) | (((qh_n[j] >> 2) & 3u) << 4)) - 32;
        sc = sc_n[is + 2];
      } else if (q32 == 2) {
        q = static_cast<int>((ql_n[j] >> 4) | (((qh_n[j] >> 4) & 3u) << 4)) - 32;
        sc = sc_n[is + 4];
      } else {
        q = static_cast<int>((ql_n[j + 32] >> 4) | (((qh_n[j] >> 6) & 3u) << 4)) - 32;
        sc = sc_n[is + 6];
      }
      const float val = d_blk * static_cast<float>(sc) * static_cast<float>(q);
      wv[j] = val;
      amax = fmaxf(amax, fabsf(val));
      ww = fmaf(val, val, ww);
    }

    uint16_t best_sc_bf16 = 0u;
    float best_err = 1e30f;
    float best_d = 0.0f;
    if (amax > 0.0f) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float cand = amax * kMults[m] / kMaxLevel;
        const uint16_t bf = d_f32_to_bf16(cand);
        const float d = d_bf16_to_f32(bf);
        if (!(d > 0.0f)) continue;
        const float inv_2d = 0.5f / d;
        float err = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const int c = max(0, min(kMaxCode, static_cast<int>(rintf(wv[j] * inv_2d + kHalfShift))));
          const float qval = static_cast<float>(2 * c - kMaxCode) * d;
          const float df = wv[j] - qval;
          err = fmaf(df, df, err);
        }
        if (err < best_err) {
          best_err = err;
          best_sc_bf16 = bf;
          best_d = d;
        }
      }
    } else {
      best_err = 0.0f;
    }

    uint32_t w_lo = 0u;
    uint32_t w_hi = 0u;
    uint32_t w_b2 = 0u;
    if (best_d > 0.0f) {
      const float inv_2d = 0.5f / best_d;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const uint32_t c = static_cast<uint32_t>(
            max(0, min(kMaxCode, static_cast<int>(rintf(wv[j] * inv_2d + kHalfShift)))));
        const uint32_t lo2 = c & 3u;
        const int p = j & 3;
        if (j < 16) {
          const int s = j >> 2;
          w_lo |= (lo2 << (p * 8 + s * 2));
        } else {
          const int s = (j - 16) >> 2;
          w_hi |= (lo2 << (p * 8 + s * 2));
        }
        if constexpr (kQ3) {
          const int s = j >> 2;
          w_b2 |= ((c >> 2) & 1u) << (p * 8 + s);
        }
      }
    }
    const size_t idx = static_cast<size_t>(row) * nb32 + g;
    q2_w[idx] = static_cast<uint64_t>(w_lo) | (static_cast<uint64_t>(w_hi) << 32);
    if constexpr (kQ3) {
      q3_hi[idx] = w_b2;
    }
    q_sc[idx] = best_sc_bf16;
    ee += best_err;
  }

  ee = warp_reduce_sum<32>(ee);
  ww = warp_reduce_sum<32>(ww);
  if (lane == 0) {
    out_radius[row] = 1.0005f * sqrtf(ee) + 0.0005f * sqrtf(ww);
  }
}

// Coarse GEMV: COLS=2 for NT<=4, COLS=1 for NT>=5 (avoids register spill on DFlash2 n=8),
// 4 waves/WG, streaming aux=6 loads, 1-instruction unpack + sudot4.
template<int NT, bool kQ3>
__global__ void __launch_bounds__(128)
k_head_screen_coarse(const uint64_t* __restrict__ q2_w,
                     const uint32_t* __restrict__ q3_hi,
                     const uint16_t* __restrict__ q_sc,
                     const block_q8_1* __restrict__ X,
                     float* __restrict__ rough,
                     int M, int K, int input_stride) {
  constexpr int COLS = (NT <= 4) ? 2 : 1;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * COLS;
  if (row0 >= M) return;
  const int row1 = min(row0 + 1, M - 1);
  const int nb32 = K >> 5;

  float acc[COLS][NT];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[c][t] = 0.0f;
  }

#if FNIQ_HAS_RAW_BUF
  const auto r_q2 = d_buf_rsrc(q2_w, static_cast<uint32_t>(static_cast<size_t>(M) * nb32 * 8));
  const auto r_sc = d_buf_rsrc(q_sc, static_cast<uint32_t>(static_cast<size_t>(M) * nb32 * 2));
  const auto r_b2 = kQ3 ? d_buf_rsrc(q3_hi, static_cast<uint32_t>(static_cast<size_t>(M) * nb32 * 4))
                        : d_buf_rsrc(q_sc, 4u);
  uint32_t off_q2[COLS], off_sc[COLS], off_b2[COLS];
  off_q2[0] = static_cast<uint32_t>(static_cast<size_t>(row0) * nb32 * 8);
  off_sc[0] = static_cast<uint32_t>(static_cast<size_t>(row0) * nb32 * 2);
  off_b2[0] = static_cast<uint32_t>(static_cast<size_t>(row0) * nb32 * 4);
  if constexpr (COLS == 2) {
    off_q2[1] = static_cast<uint32_t>(static_cast<size_t>(row1) * nb32 * 8);
    off_sc[1] = static_cast<uint32_t>(static_cast<size_t>(row1) * nb32 * 2);
    off_b2[1] = static_cast<uint32_t>(static_cast<size_t>(row1) * nb32 * 4);
  }
#endif

  constexpr float kBias = kQ3 ? 7.0f : 3.0f;

  for (int b = lane; b < nb32; b += 32) {
    int xq[NT][8];
    float dx[NT], sx[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const block_q8_1& xb = X[t * input_stride + b];
      dx[t] = __low2float(xb.ds);
      sx[t] = __high2float(xb.ds);
      const int* qp = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
      for (int k = 0; k < 8; ++k) xq[t][k] = qp[k];
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#if FNIQ_HAS_RAW_BUF
      const uint64_t qw = __builtin_bit_cast(
          uint64_t, __builtin_amdgcn_raw_buffer_load_b64(r_q2, off_q2[c] + static_cast<uint32_t>(b << 3), 0, 6));
      const uint16_t sc16 = __builtin_amdgcn_raw_buffer_load_b16(r_sc, off_sc[c] + static_cast<uint32_t>(b << 1), 0, 6);
      const uint32_t wb2 = kQ3
          ? __builtin_amdgcn_raw_buffer_load_b32(r_b2, off_b2[c] + static_cast<uint32_t>(b << 2), 0, 6)
          : 0u;
#else
      const size_t idx = static_cast<size_t>(c == 0 ? row0 : row1) * nb32 + b;
      const uint64_t qw = q2_w[idx];
      const uint16_t sc16 = q_sc[idx];
      const uint32_t wb2 = kQ3 ? q3_hi[idx] : 0u;
#endif
      const uint32_t w_lo = static_cast<uint32_t>(qw);
      const uint32_t w_hi = static_cast<uint32_t>(qw >> 32);
      const float dw = d_bf16_to_f32(sc16);

      uint32_t u[8];
      if constexpr (kQ3) {
        u[0] = ((w_lo      ) & 0x03030303u) | (((wb2     ) & 0x01010101u) << 2);
        u[1] = ((w_lo >>  2) & 0x03030303u) | (((wb2 >> 1) & 0x01010101u) << 2);
        u[2] = ((w_lo >>  4) & 0x03030303u) | (((wb2 >> 2) & 0x01010101u) << 2);
        u[3] = ((w_lo >>  6) & 0x03030303u) | (((wb2 >> 3) & 0x01010101u) << 2);
        u[4] = ((w_hi      ) & 0x03030303u) | (((wb2 >> 4) & 0x01010101u) << 2);
        u[5] = ((w_hi >>  2) & 0x03030303u) | (((wb2 >> 5) & 0x01010101u) << 2);
        u[6] = ((w_hi >>  4) & 0x03030303u) | (((wb2 >> 6) & 0x01010101u) << 2);
        u[7] = ((w_hi >>  6) & 0x03030303u) | (((wb2 >> 7) & 0x01010101u) << 2);
      } else {
        u[0] = (w_lo      ) & 0x03030303u;
        u[1] = (w_lo >>  2) & 0x03030303u;
        u[2] = (w_lo >>  4) & 0x03030303u;
        u[3] = (w_lo >>  6) & 0x03030303u;
        u[4] = (w_hi      ) & 0x03030303u;
        u[5] = (w_hi >>  2) & 0x03030303u;
        u[6] = (w_hi >>  4) & 0x03030303u;
        u[7] = (w_hi >>  6) & 0x03030303u;
      }

#pragma unroll
      for (int t = 0; t < NT; ++t) {
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          isum = __builtin_amdgcn_sudot4(false, static_cast<int>(u[k]), true, xq[t][k], isum, false);
        }
        acc[c][t] += dw * (2.0f * dx[t] * static_cast<float>(isum) - kBias * sx[t]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int row = row0 + c;
    if (row < M) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float v = warp_reduce_sum<32>(acc[c][t]);
        if (lane == 0) {
          rough[static_cast<size_t>(t) * M + row] = v;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128)
k_head_screen_seed_q6k(const block_q6_K* __restrict__ W,
                       const block_q8_1* __restrict__ X,
                       const float* __restrict__ rough,
                       float* __restrict__ peaks,
                       int M, int K, int input_stride) {
  constexpr int kSeeds = static_cast<int>(Q6kHeadScreenScratch::kSeeds);
  const int r     = static_cast<int>(blockIdx.y);
  const int shard = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane  = threadIdx.x & 31;
  const int shard_sz = (M + kSeeds - 1) / kSeeds;
  const int first = shard * shard_sz;
  const int last  = min(M, first + shard_sz);
  if (first >= last) {
    if (lane == 0) peaks[r * kSeeds + shard] = -INFINITY;
    return;
  }
  const float* r_row = rough + static_cast<size_t>(r) * M;
  float best = -INFINITY;
  int best_id = first;
  for (int i = first + lane; i < last; i += 32) {
    const float v = r_row[i];
    if (v > best) { best = v; best_id = i; }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float v = __shfl_down(best, d, 32);
    const int id  = __shfl_down(best_id, d, 32);
    if (v > best) { best = v; best_id = id; }
  }
  best_id = __shfl(best_id, 0, 32);
  const float score = d_score_q6k_row(W, X + static_cast<size_t>(r) * input_stride, best_id, K);
  if (lane == 0) peaks[r * kSeeds + shard] = score;
}

__global__ void __launch_bounds__(32)
k_head_screen_prepare_q8(const block_q8_1* __restrict__ X,
                         const float* __restrict__ peaks,
                         float2* __restrict__ cutoff,
                         int K, int input_stride) {
  constexpr int kSeeds = static_cast<int>(Q6kHeadScreenScratch::kSeeds);
  const int r    = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;
  const int nb32 = K >> 5;
  const block_q8_1* x_row = X + static_cast<size_t>(r) * input_stride;

  float xx = 0.0f;
  for (int b = lane; b < nb32; b += 32) {
    const block_q8_1& xb = x_row[b];
    const int* qp = reinterpret_cast<const int*>(xb.qs);
    int isq = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      isq = ggml_hip_dp4a(qp[k], qp[k], isq);
    }
    const float sc = __low2float(xb.ds);
    xx = isfinite(sc) ? fmaf(static_cast<float>(isq), sc * sc, xx) : INFINITY;
  }
  xx = warp_reduce_sum<32>(xx);

  float peak = -INFINITY;
  for (int s = lane; s < kSeeds; s += 32) {
    peak = fmaxf(peak, peaks[r * kSeeds + s]);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  }
  if (lane == 0) {
    cutoff[r] = make_float2(peak, 1.0005f * sqrtf(xx));
  }
}

__global__ void __launch_bounds__(128)
k_head_screen_rescore_q6k(const block_q6_K* __restrict__ W,
                          const block_q8_1* __restrict__ X,
                          const float* __restrict__ rough,
                          const float* __restrict__ radius,
                          const float2* __restrict__ cutoff,
                          float* __restrict__ out_logits,
                          int M, int K, int input_stride, double margin) {
  const int r         = static_cast<int>(blockIdx.y);
  const int i         = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
  const int lane      = threadIdx.x & 31;
  const int wave_base = static_cast<int>(blockIdx.x) * 128 + (threadIdx.x & ~31);
  const float2 bound  = cutoff[r];

  bool keep = false;
  if (i < M) {
    const double upper = static_cast<double>(rough[static_cast<size_t>(r) * M + i]) +
                         static_cast<double>(bound.y) * static_cast<double>(radius[i]);
    const double delta = upper - static_cast<double>(bound.x);
    keep = !(delta < margin && delta > -INFINITY);
  }
  uint32_t mask = static_cast<uint32_t>(__ballot(keep));
  float val = -INFINITY;
  const block_q8_1* x_row = X + static_cast<size_t>(r) * input_stride;
  while (mask) {
    const int j = __ffs(mask) - 1;
    const float sc = d_score_q6k_row(W, x_row, wave_base + j, K);
    if (lane == j) val = sc;
    mask &= mask - 1;
  }
  if (i < M) {
    out_logits[static_cast<size_t>(r) * M + i] = val;
  }
}

template<bool kQ3>
void launch_coarse(const Q6kHeadScreen& hs, const Q6kHeadScreenScratch& sc,
                   const block_q8_1* x, int n_tokens, int input_stride, hipStream_t stream) {
  const int M = static_cast<int>(hs.rows);
  const int K = static_cast<int>(hs.cols);
  const int rows_per_block = (n_tokens <= 4) ? 8 : 4;
  const dim3 grid((M + rows_per_block - 1) / rows_per_block);
  const dim3 block(128);
  switch (n_tokens) {
    case 1: hipLaunchKernelGGL((k_head_screen_coarse<1, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 2: hipLaunchKernelGGL((k_head_screen_coarse<2, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 3: hipLaunchKernelGGL((k_head_screen_coarse<3, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 4: hipLaunchKernelGGL((k_head_screen_coarse<4, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 5: hipLaunchKernelGGL((k_head_screen_coarse<5, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 6: hipLaunchKernelGGL((k_head_screen_coarse<6, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 7: hipLaunchKernelGGL((k_head_screen_coarse<7, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    case 8: hipLaunchKernelGGL((k_head_screen_coarse<8, kQ3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, x, sc.rough, M, K, input_stride); break;
    default: break;
  }
}

}  // namespace

void fniq_head_screen_build_q6k(const void* w_q6k, const Q6kHeadScreen& hs,
                                hipStream_t stream) {
  const int M = static_cast<int>(hs.rows);
  const int K = static_cast<int>(hs.cols);
  const dim3 grid((M + 3) / 4);
  const dim3 block(128);
  const auto* W = static_cast<const block_q6_K*>(w_q6k);
  if (hs.is_q3) {
    hipLaunchKernelGGL((k_head_screen_build_q6k<true>), grid, block, 0, stream,
                       W, hs.q2_w, hs.q3_hi, hs.q_sc, hs.radius, M, K);
  } else {
    hipLaunchKernelGGL((k_head_screen_build_q6k<false>), grid, block, 0, stream,
                       W, hs.q2_w, hs.q3_hi, hs.q_sc, hs.radius, M, K);
  }
}

void fniq_head_screen_q6k_run(const void* w_q6k, const Q6kHeadScreen& hs,
                              const Q6kHeadScreenScratch& sc,
                              const void* x_q8_1, float* out_logits,
                              int n_tokens, int input_stride, double margin,
                              hipStream_t stream) {
  const int M = static_cast<int>(hs.rows);
  const int K = static_cast<int>(hs.cols);
  const auto* W = static_cast<const block_q6_K*>(w_q6k);
  const auto* X = static_cast<const block_q8_1*>(x_q8_1);

  if (hs.is_q3) {
    launch_coarse<true>(hs, sc, X, n_tokens, input_stride, stream);
  } else {
    launch_coarse<false>(hs, sc, X, n_tokens, input_stride, stream);
  }
  hipLaunchKernelGGL(k_head_screen_seed_q6k,
                     dim3(Q6kHeadScreenScratch::kSeeds / 4, n_tokens), dim3(128), 0, stream,
                     W, X, sc.rough, sc.peaks, M, K, input_stride);
  hipLaunchKernelGGL(k_head_screen_prepare_q8,
                     dim3(n_tokens), dim3(32), 0, stream,
                     X, sc.peaks, sc.cutoff, K, input_stride);
  hipLaunchKernelGGL(k_head_screen_rescore_q6k,
                     dim3((M + 127) / 128, n_tokens), dim3(128), 0, stream,
                     W, X, sc.rough, hs.radius, sc.cutoff, out_logits, M, K, input_stride, margin);
}

namespace {

// Draft LM head GEMV reusing already-resident Q3-g32 head_screen weights (zero extra VRAM).
template<int NT>
__global__ void __launch_bounds__(128)
k_head_screen_draft_q3(const uint64_t* __restrict__ q2_w,
                       const uint32_t* __restrict__ q3_hi,
                       const uint16_t* __restrict__ q_sc,
                       const block_q8_1* __restrict__ X,
                       float* __restrict__ out_logits,
                       int M_total, int K, int input_stride,
                       int prefix_rows, const int32_t* __restrict__ remap_ids,
                       int out_rows) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int out_row = static_cast<int>(blockIdx.x) * 4 + wave;
  if (out_row >= out_rows) return;

  const int src_row = (out_row < prefix_rows)
                          ? out_row
                          : (remap_ids != nullptr ? remap_ids[out_row - prefix_rows] : -1);
  if (src_row < 0 || src_row >= M_total) {
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        out_logits[static_cast<size_t>(t) * out_rows + out_row] = -INFINITY;
      }
    }
    return;
  }

  const int nb32 = K >> 5;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#if FNIQ_HAS_RAW_BUF
  const auto r_q2 = d_buf_rsrc(q2_w, static_cast<uint32_t>(static_cast<size_t>(M_total) * nb32 * 8));
  const auto r_sc = d_buf_rsrc(q_sc, static_cast<uint32_t>(static_cast<size_t>(M_total) * nb32 * 2));
  const auto r_b2 = d_buf_rsrc(q3_hi, static_cast<uint32_t>(static_cast<size_t>(M_total) * nb32 * 4));
  const uint32_t off_q2 = static_cast<uint32_t>(static_cast<size_t>(src_row) * nb32 * 8);
  const uint32_t off_sc = static_cast<uint32_t>(static_cast<size_t>(src_row) * nb32 * 2);
  const uint32_t off_b2 = static_cast<uint32_t>(static_cast<size_t>(src_row) * nb32 * 4);
#endif

  for (int b = lane; b < nb32; b += 32) {
#if FNIQ_HAS_RAW_BUF
    const uint64_t qw = __builtin_bit_cast(
        uint64_t, __builtin_amdgcn_raw_buffer_load_b64(r_q2, off_q2 + static_cast<uint32_t>(b << 3), 0, 6));
    const uint16_t sc16 = __builtin_amdgcn_raw_buffer_load_b16(r_sc, off_sc + static_cast<uint32_t>(b << 1), 0, 6);
    const uint32_t wb2 = __builtin_amdgcn_raw_buffer_load_b32(r_b2, off_b2 + static_cast<uint32_t>(b << 2), 0, 6);
#else
    const size_t idx = static_cast<size_t>(src_row) * nb32 + b;
    const uint64_t qw = q2_w[idx];
    const uint16_t sc16 = q_sc[idx];
    const uint32_t wb2 = q3_hi[idx];
#endif
    const uint32_t w_lo = static_cast<uint32_t>(qw);
    const uint32_t w_hi = static_cast<uint32_t>(qw >> 32);
    const float dw = d_bf16_to_f32(sc16);

    uint32_t u[8];
    u[0] = ((w_lo      ) & 0x03030303u) | (((wb2     ) & 0x01010101u) << 2);
    u[1] = ((w_lo >>  2) & 0x03030303u) | (((wb2 >> 1) & 0x01010101u) << 2);
    u[2] = ((w_lo >>  4) & 0x03030303u) | (((wb2 >> 2) & 0x01010101u) << 2);
    u[3] = ((w_lo >>  6) & 0x03030303u) | (((wb2 >> 3) & 0x01010101u) << 2);
    u[4] = ((w_hi      ) & 0x03030303u) | (((wb2 >> 4) & 0x01010101u) << 2);
    u[5] = ((w_hi >>  2) & 0x03030303u) | (((wb2 >> 5) & 0x01010101u) << 2);
    u[6] = ((w_hi >>  4) & 0x03030303u) | (((wb2 >> 6) & 0x01010101u) << 2);
    u[7] = ((w_hi >>  6) & 0x03030303u) | (((wb2 >> 7) & 0x01010101u) << 2);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const block_q8_1& xb = X[t * input_stride + b];
      const float dx = __low2float(xb.ds);
      const float sx = __high2float(xb.ds);
      const int* qp = reinterpret_cast<const int*>(xb.qs);
      int isum = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        isum = __builtin_amdgcn_sudot4(false, static_cast<int>(u[k]), true, qp[k], isum, false);
      }
      acc[t] += dw * (2.0f * dx * static_cast<float>(isum) - 7.0f * sx);
    }
  }

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const float v = warp_reduce_sum<32>(acc[t]);
    if (lane == 0) {
      out_logits[static_cast<size_t>(t) * out_rows + out_row] = v;
    }
  }
}

}  // namespace

void fniq_head_screen_draft_q3(const Q6kHeadScreen& hs, const void* x_q8_1,
                               float* out_logits, int n_tokens,
                               int input_stride, int prefix_rows,
                               const int32_t* remap_ids, int remap_rows,
                               hipStream_t stream) {
  const int out_rows = prefix_rows + remap_rows;
  if (out_rows <= 0 || n_tokens <= 0 || n_tokens > 8) return;
  const int M = static_cast<int>(hs.rows);
  const int K = static_cast<int>(hs.cols);
  const auto* X = static_cast<const block_q8_1*>(x_q8_1);
  const dim3 grid((out_rows + 3) / 4);
  const dim3 block(128);
  switch (n_tokens) {
    case 1: hipLaunchKernelGGL((k_head_screen_draft_q3<1>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 2: hipLaunchKernelGGL((k_head_screen_draft_q3<2>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 3: hipLaunchKernelGGL((k_head_screen_draft_q3<3>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 4: hipLaunchKernelGGL((k_head_screen_draft_q3<4>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 5: hipLaunchKernelGGL((k_head_screen_draft_q3<5>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 6: hipLaunchKernelGGL((k_head_screen_draft_q3<6>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 7: hipLaunchKernelGGL((k_head_screen_draft_q3<7>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    case 8: hipLaunchKernelGGL((k_head_screen_draft_q3<8>), grid, block, 0, stream, hs.q2_w, hs.q3_hi, hs.q_sc, X, out_logits, M, K, input_stride, prefix_rows, remap_ids, out_rows); break;
    default: break;
  }
}

}  // namespace fniq_mmq
