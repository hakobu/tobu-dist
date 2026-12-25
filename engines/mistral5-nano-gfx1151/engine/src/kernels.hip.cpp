// tobu-nemochonk: Fused HIP kernels for Mistral 5 Nano on AMD Strix Halo (gfx1151).
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
#include "kernels.hpp"
#include <cstddef>

#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdio>
#include <type_traits>

namespace tobu::nemo {

namespace {

__device__ __constant__ int8_t d_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float d_e8m0_to_fp32_half(uint8_t x) {
  uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
  uint32_t bits = __float_as_uint(f);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
  __half hh;
  *reinterpret_cast<uint16_t*>(&hh) = h;
  return __half2float(hh);
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float f) {
  __half hh = __float2half(f);
  return *reinterpret_cast<const uint16_t*>(&hh);
}

__device__ __forceinline__ float d_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float d_relu_tanh_sqr(float x, float limit) {
  if (x <= 0.0f) return 0.0f;
  // Exact identity: limit * tanh(x / limit) = limit * (1 - e^(-2x/limit)) / (1 + e^(-2x/limit))
  float q = __expf(-x * (2.0f / limit));
  float c = limit * (1.0f - q) / (1.0f + q);
  return c * c;
}

__device__ __forceinline__ void d_local_sync() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
  __syncthreads();
#endif
}

template <int O>
__device__ __forceinline__ float d_row_peer(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x160 | O, 15, 15, true));
#else
  return __shfl_xor(v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float d_lane_xor(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  int i = __float_as_int(v);
  if constexpr (O == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
  } else {
    return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 | O, 0xf, 0xf, false));
  }
#else
  return __shfl_xor(v, O, 32);
#endif
}

__device__ __forceinline__ float warp_reduce_sum32(float v) {
  v += d_lane_xor<16>(v);
  v += d_lane_xor<8>(v);
  v += d_lane_xor<4>(v);
  v += d_lane_xor<2>(v);
  v += d_lane_xor<1>(v);
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum32_u32(uint32_t v) {
  v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 16, 32));
  v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 8, 32));
  v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 4, 32));
  v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 2, 32));
  v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 1, 32));
  return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
  v = fmaxf(v, d_lane_xor<16>(v));
  v = fmaxf(v, d_lane_xor<8>(v));
  v = fmaxf(v, d_lane_xor<4>(v));
  v = fmaxf(v, d_lane_xor<2>(v));
  v = fmaxf(v, d_lane_xor<1>(v));
  return v;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ auto d_buf_rsrc(const void* ptr, uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), short(0), bytes, 0x31004000);
}
#endif

__device__ __forceinline__ int d_e2m1_i8(uint32_t n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  uint32_t m = n & 0x07070707u;
  uint32_t s = (n & 0x08080808u) >> 3;
  uint32_t mask = s * 0xFFu;
  uint32_t pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, m);
  uint32_t neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, m);
  return static_cast<int>((pos & ~mask) | (neg & mask));
#else
  return (static_cast<int>(static_cast<uint8_t>(d_kvalues_mxfp4[n & 0xFu]))) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_mxfp4[(n >> 8) & 0xFu])) << 8) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_mxfp4[(n >> 16) & 0xFu])) << 16) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_mxfp4[(n >> 24) & 0xFu])) << 24);
#endif
}

// 4-instruction v_perm_b32 hardware LUT for IQ4_NL:
// {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
__device__ __forceinline__ int d_iq4nl_i8(uint32_t n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  uint32_t m = n & 0x07070707u;
  uint32_t s = (n & 0x08080808u) >> 3;
  uint32_t mask = s * 0xFFu;
  uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, m);
  uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, m);
  return static_cast<int>((lo & ~mask) | (hi & mask));
#else
  return (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[n & 0xFu]))) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[(n >> 8) & 0xFu])) << 8) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[(n >> 16) & 0xFu])) << 16) |
         (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[(n >> 24) & 0xFu])) << 24);
#endif
}

__device__ __forceinline__ int d_sdot4(int a, int b, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
  int8_t a0 = a & 0xFF, a1 = (a >> 8) & 0xFF, a2 = (a >> 16) & 0xFF, a3 = (a >> 24) & 0xFF;
  int8_t b0 = b & 0xFF, b1 = (b >> 8) & 0xFF, b2 = (b >> 16) & 0xFF, b3 = (b >> 24) & 0xFF;
  return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// ---------- Load-time BF16 -> Q8_0 / Q6_K and F32 -> BF16 repack ----------
__global__ void k_repack_bf16_to_q8_0(const uint16_t* __restrict__ src,
                                      BlockQ8_0* __restrict__ dst,
                                      int total_blocks) {
  int blk_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (blk_id >= total_blocks) return;
  const uint16_t* s = src + static_cast<size_t>(blk_id) * 32;
  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    vals[i] = d_bf16_to_f32(s[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  float d = amax / 127.0f;
  float id = d != 0.0f ? (1.0f / d) : 0.0f;
  BlockQ8_0 out;
  out.d = d_f32_to_f16(d);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = __float2int_rn(vals[i] * id);
    out.qs[i] = static_cast<int8_t>(max(-127, min(127, q)));
  }
  dst[blk_id] = out;
}

__device__ __forceinline__ int d_best_iq4nl_idx(float v) {
  int best = 0;
  float best_err = fabsf(v - static_cast<float>(d_kvalues_iq4nl[0]));
#pragma unroll
  for (int j = 1; j < 16; ++j) {
    float err = fabsf(v - static_cast<float>(d_kvalues_iq4nl[j]));
    if (err < best_err) {
      best_err = err;
      best = j;
    }
  }
  return best;
}

__global__ void k_repack_bf16_to_iq4_nl(const uint16_t* __restrict__ src,
                                        BlockIq4Nl* __restrict__ dst,
                                        int total_blocks) {
  int blk_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (blk_id >= total_blocks) return;
  const uint16_t* s = src + static_cast<size_t>(blk_id) * 32;
  float vals[32];
  float max_v = 0.0f;
  float amax  = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    float v = d_bf16_to_f32(s[i]);
    vals[i] = v;
    float av = fabsf(v);
    if (av > amax) {
      amax = av;
      max_v = v;
    }
  }
  BlockIq4Nl out;
  if (amax == 0.0f) {
    out.d = d_f32_to_f16(0.0f);
#pragma unroll
    for (int i = 0; i < 16; ++i) out.qs[i] = 0;
    dst[blk_id] = out;
    return;
  }
  // Signed GGML IQ4_NL scale: maps signed max magnitude to -127, then 1-step least-squares refinement!
  float d = max_v / -127.0f;
  float id = 1.0f / d;
  int q[32];
  float sum_xy = 0.0f, sum_yy = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int qi = d_best_iq4nl_idx(vals[i] * id);
    q[i] = qi;
    float lv = static_cast<float>(d_kvalues_iq4nl[qi]);
    sum_xy += vals[i] * lv;
    sum_yy += lv * lv;
  }
  if (sum_yy > 0.0f) {
    float d_opt = sum_xy / sum_yy;
    if (d_opt != 0.0f) {
      d = d_opt;
      float id2 = 1.0f / d;
      float sum_xy2 = 0.0f, sum_yy2 = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        int qi = d_best_iq4nl_idx(vals[i] * id2);
        q[i] = qi;
        float lv = static_cast<float>(d_kvalues_iq4nl[qi]);
        sum_xy2 += vals[i] * lv;
        sum_yy2 += lv * lv;
      }
      if (sum_yy2 > 0.0f) d = sum_xy2 / sum_yy2;
    }
  }
  out.d = d_f32_to_f16(d);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    out.qs[i] = static_cast<uint8_t>((q[i] & 0x0F) | ((q[i + 16] & 0x0F) << 4));
  }
  dst[blk_id] = out;
}

__global__ void k_repack_bf16_to_q6_k(const uint16_t* __restrict__ src,
                                      BlockQ6_K* __restrict__ dst,
                                      int total_blocks) {
  int blk_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (blk_id >= total_blocks) return;
  const uint16_t* s = src + static_cast<size_t>(blk_id) * 256;

  float sub_s[16];
  float max_s = 0.0f;
  for (int ib = 0; ib < 16; ++ib) {
    float amax = 0.0f;
    const uint16_t* sb = s + ib * 16;
    for (int j = 0; j < 16; ++j) {
      amax = fmaxf(amax, fabsf(d_bf16_to_f32(sb[j])));
    }
    float sf = amax / 31.0f;
    sub_s[ib] = sf;
    max_s = fmaxf(max_s, sf);
  }

  BlockQ6_K out;
  float d_raw = max_s / 127.0f;
  out.d = d_f32_to_f16(d_raw);
  float d_f = d_f16_to_f32(out.d);

  uint8_t q[256];
  for (int ib = 0; ib < 16; ++ib) {
    int is = (d_f > 0.0f) ? min(127, max(0, __float2int_rn(sub_s[ib] / d_f))) : 0;
    out.scales[ib] = static_cast<int8_t>(is);
    float eff = d_f * static_cast<float>(is);
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    const uint16_t* sb = s + ib * 16;
    for (int j = 0; j < 16; ++j) {
      int v = __float2int_rn(d_bf16_to_f32(sb[j]) * inv) + 32;
      q[ib * 16 + j] = static_cast<uint8_t>(max(0, min(63, v)));
    }
  }

  for (int h = 0; h < 2; ++h) {
    for (int l = 0; l < 32; ++l) {
      uint8_t q0 = q[h * 128 + 0 * 32 + l];
      uint8_t q1 = q[h * 128 + 1 * 32 + l];
      uint8_t q2 = q[h * 128 + 2 * 32 + l];
      uint8_t q3 = q[h * 128 + 3 * 32 + l];
      out.ql[h * 64 + l]      = static_cast<uint8_t>((q0 & 0x0Fu) | ((q2 & 0x0Fu) << 4));
      out.ql[h * 64 + 32 + l] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
      out.qh[h * 32 + l]      = static_cast<uint8_t>(((q0 >> 4) & 3u) |
                                                     (((q1 >> 4) & 3u) << 2) |
                                                     (((q2 >> 4) & 3u) << 4) |
                                                     (((q3 >> 4) & 3u) << 6));
    }
  }
  dst[blk_id] = out;
}

// ---------- Embedding lookup ----------
__global__ void k_embed_bf16(const uint16_t* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int n_embd) {
  int t = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_embd) return;
  int tok = ids[t];
  if (tok < 0) return;
  out[static_cast<size_t>(t) * n_embd + j] = d_bf16_to_f32(embd[static_cast<size_t>(tok) * n_embd + j]);
}

__global__ void k_embed_q8_0(const BlockQ8_0* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int n_embd) {
  int t = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_embd) return;
  int tok = ids[t];
  if (tok < 0) return;
  int nb = n_embd / 32;
  const BlockQ8_0& b = embd[static_cast<size_t>(tok) * nb + (j / 32)];
  out[static_cast<size_t>(t) * n_embd + j] = static_cast<float>(b.qs[j & 31]) * d_f16_to_f32(b.d);
}

__global__ void k_embed_f32(const float* __restrict__ embd, const int32_t* __restrict__ ids,
                            float* __restrict__ out, int n_embd) {
  int t = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_embd) return;
  int tok = ids[t];
  if (tok < 0) return;
  out[static_cast<size_t>(t) * n_embd + j] = embd[static_cast<size_t>(tok) * n_embd + j];
}

__global__ void k_scatter_bf16_rows_to_f32(const uint16_t* __restrict__ src_bf16,
                                           const int32_t* __restrict__ dst_rows,
                                           float* __restrict__ out_f32,
                                           int n_embd) {
  int r = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_embd) return;
  int dst_t = dst_rows[r];
  out_f32[static_cast<size_t>(dst_t) * n_embd + j] =
      d_bf16_to_f32(src_bf16[static_cast<size_t>(r) * n_embd + j]);
}

template <bool BF16_STREAMS>
__global__ void k_init_streams3(const float* __restrict__ x, void* __restrict__ streams_raw,
                                int n_tokens, int n_embd) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_tokens * n_embd;
  if (idx >= total) return;
  int t = idx / n_embd;
  int j = idx % n_embd;
  float v = x[idx];
  if constexpr (BF16_STREAMS) {
    uint16_t bv = d_f32_to_bf16(v);
    uint16_t* dst = static_cast<uint16_t*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    dst[j] = bv;
    dst[n_embd + j] = bv;
    dst[2 * n_embd + j] = bv;
  } else {
    float* dst = static_cast<float*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    dst[j] = v;
    dst[n_embd + j] = v;
    dst[2 * n_embd + j] = v;
  }
}

// ---------- Fused 3-stream Hyper-Connections ----------
__global__ void k_hc_read_rmsnorm(const float* __restrict__ streams,
                                  const float* __restrict__ w_read,
                                  const float* __restrict__ norm,
                                  float* __restrict__ out,
                                  int n_embd, float eps) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  const float* s0 = streams + static_cast<size_t>(t) * 3 * n_embd;
  const float* s1 = s0 + n_embd;
  const float* s2 = s1 + n_embd;
  float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];
  float* dst = out + static_cast<size_t>(t) * n_embd;

  float sum_sq = 0.0f;
  for (int j = tid; j < n_embd; j += blockDim.x) {
    float v = w0 * s0[j] + w1 * s1[j] + w2 * s2[j];
    dst[j] = v;
    sum_sq += v * v;
  }
  __shared__ float smem[8];
  float wsum = warp_reduce_sum32(sum_sq);
  if ((tid & 31) == 0) smem[tid >> 5] = wsum;
  __syncthreads();
  if (tid < 32) {
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    tot = warp_reduce_sum32(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
  }
  __syncthreads();
  float inv = smem[0];
  for (int j = tid; j < n_embd; j += blockDim.x) {
    dst[j] = dst[j] * inv * norm[j];
  }
}

// Fused 3-stream HC read + RMSNorm + Q8_1 quantization in registers/LDS (eliminates 118 launches/tok!)
__global__ void __launch_bounds__(256)
k_hc_read_rmsnorm_q8_1(const float* __restrict__ streams,
                       const float* __restrict__ w_read,
                       const float* __restrict__ norm,
                       float* __restrict__ out_f32,
                       BlockQ8_1* __restrict__ out_q8,
                       int n_embd, float eps) {
  int t    = blockIdx.x;
  int tid  = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;
  const float* s0 = streams + static_cast<size_t>(t) * 3 * n_embd;
  const float* s1 = s0 + n_embd;
  const float* s2 = s1 + n_embd;
  float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];
  float* dst_f32 = out_f32 ? (out_f32 + static_cast<size_t>(t) * n_embd) : nullptr;
  int nb = n_embd >> 5;
  BlockQ8_1* dst_q8 = out_q8 + static_cast<size_t>(t) * nb;

  __shared__ float sh_v[4096];
  __shared__ float smem[8];

  float sum_sq = 0.0f;
  for (int j = tid; j < n_embd; j += 256) {
    float v = w0 * s0[j] + w1 * s1[j] + w2 * s2[j];
    sh_v[j] = v;
    sum_sq += v * v;
  }
  float wsum = warp_reduce_sum32(sum_sq);
  if (lane == 0) smem[wave] = wsum;
  __syncthreads();
  if (tid < 32) {
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    tot = warp_reduce_sum32(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
  }
  __syncthreads();
  float inv = smem[0];

  for (int b = wave; b < nb; b += 8) {
    int j = (b << 5) + lane;
    float val = sh_v[j] * inv * norm[j];
    if (dst_f32) dst_f32[j] = val;
    float amax = warp_reduce_max32(fabsf(val));
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(val * id)));
    float sum_q = warp_reduce_sum32(static_cast<float>(qi));
    BlockQ8_1* qb = dst_q8 + b;
    qb->qs[lane] = static_cast<int8_t>(qi);
    if (lane == 0) {
      qb->d = d_f32_to_f16(d);
      qb->s = d_f32_to_f16(d * sum_q);
    }
  }
}

template <bool BF16_STREAMS>
__global__ void k_hc_mix_write(void* __restrict__ streams_raw,
                               const float* __restrict__ mix,
                               const float* __restrict__ w_write,
                               const float* __restrict__ update,
                               const float* __restrict__ update_extra,
                               int n_tokens, int n_embd) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_tokens * n_embd;
  if (idx >= total) return;
  int t = idx / n_embd;
  int j = idx % n_embd;
  float x0, x1, x2;
  if constexpr (BF16_STREAMS) {
    uint16_t* s0 = static_cast<uint16_t*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    x0 = d_bf16_to_f32(s0[j]);
    x1 = d_bf16_to_f32(s0[n_embd + j]);
    x2 = d_bf16_to_f32(s0[2 * n_embd + j]);
  } else {
    float* s0 = static_cast<float*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    x0 = s0[j]; x1 = s0[n_embd + j]; x2 = s0[2 * n_embd + j];
  }
  float u = update[idx] + (update_extra ? update_extra[idx] : 0.0f);
  float y0 = mix[0] * x0 + mix[1] * x1 + mix[2] * x2 + w_write[0] * u;
  float y1 = mix[3] * x0 + mix[4] * x1 + mix[5] * x2 + w_write[1] * u;
  float y2 = mix[6] * x0 + mix[7] * x1 + mix[8] * x2 + w_write[2] * u;
  if constexpr (BF16_STREAMS) {
    uint16_t* s0 = static_cast<uint16_t*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    s0[j] = d_f32_to_bf16(y0);
    s0[n_embd + j] = d_f32_to_bf16(y1);
    s0[2 * n_embd + j] = d_f32_to_bf16(y2);
  } else {
    float* s0 = static_cast<float*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
    s0[j] = y0;
    s0[n_embd + j] = y1;
    s0[2 * n_embd + j] = y2;
  }
}

// ---------- RMSNorm / LayerNorm / Activation / Helpers ----------
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ out, int dim, float eps) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  const float* src = x + static_cast<size_t>(t) * dim;
  float* dst = out + static_cast<size_t>(t) * dim;
  float s = 0.0f;
  for (int j = tid; j < dim; j += blockDim.x) {
    float v = src[j];
    s += v * v;
  }
  __shared__ float smem[8];
  float ws = warp_reduce_sum32(s);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  if (tid < 32) {
    float tot = warp_reduce_sum32(tid < (blockDim.x >> 5) ? smem[tid] : 0.0f);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = smem[0];
  for (int j = tid; j < dim; j += blockDim.x) {
    dst[j] = src[j] * inv * w[j];
  }
}

__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ out,
                            int dim, float eps) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  const float* src = x + static_cast<size_t>(t) * dim;
  float* dst = out + static_cast<size_t>(t) * dim;
  float sum = 0.0f;
  for (int j = tid; j < dim; j += blockDim.x) sum += src[j];
  __shared__ float smem[8];
  float ws = warp_reduce_sum32(sum);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  if (tid < 32) {
    float tot = warp_reduce_sum32(tid < (blockDim.x >> 5) ? smem[tid] : 0.0f);
    if (tid == 0) smem[0] = tot / static_cast<float>(dim);
  }
  __syncthreads();
  float mean = smem[0];
  float var = 0.0f;
  for (int j = tid; j < dim; j += blockDim.x) {
    float d = src[j] - mean;
    var += d * d;
  }
  float wv = warp_reduce_sum32(var);
  if ((tid & 31) == 0) smem[tid >> 5] = wv;
  __syncthreads();
  if (tid < 32) {
    float tot = warp_reduce_sum32(tid < (blockDim.x >> 5) ? smem[tid] : 0.0f);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = smem[0];
  for (int j = tid; j < dim; j += blockDim.x) {
    float v = (src[j] - mean) * inv * w[j];
    if (b) v += b[j];
    dst[j] = v;
  }
}

__global__ void k_relu_tanh_sqr(float* __restrict__ x, int n, float limit) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = d_relu_tanh_sqr(x[i], limit);
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void k_concat2(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ out, int n_tokens, int da, int db) {
  int tot = da + db;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_tokens * tot) return;
  int t = idx / tot;
  int j = idx % tot;
  out[idx] = (j < da) ? a[static_cast<size_t>(t) * da + j] : b[static_cast<size_t>(t) * db + (j - da)];
}

// Fast 2-stage multi-block vectorized argmax over vocab (262144 -> 64 blocks x float4!)
__global__ void __launch_bounds__(256)
k_argmax_stage1(const float* __restrict__ logits, float* __restrict__ tmp_vals,
                int32_t* __restrict__ tmp_ids, int vocab) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int gdim = gridDim.x;
  float best_v = -INFINITY;
  int best_i = 0;

  int v4 = vocab >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(logits);
  int stride = gdim * blockDim.x;
  for (int idx = bid * blockDim.x + tid; idx < v4; idx += stride) {
    float4 fv = l4[idx];
    int base = idx << 2;
    if (fv.x > best_v || (fv.x == best_v && base < best_i))     { best_v = fv.x; best_i = base; }
    if (fv.y > best_v || (fv.y == best_v && base + 1 < best_i)) { best_v = fv.y; best_i = base + 1; }
    if (fv.z > best_v || (fv.z == best_v && base + 2 < best_i)) { best_v = fv.z; best_i = base + 2; }
    if (fv.w > best_v || (fv.w == best_v && base + 3 < best_i)) { best_v = fv.w; best_i = base + 3; }
  }
  for (int i = (v4 << 2) + bid * blockDim.x + tid; i < vocab; i += stride) {
    float v = logits[i];
    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
  }

  __shared__ float sv[256];
  __shared__ int   si[256];
  sv[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) {
      float ov = sv[tid + st];
      int   oi = si[tid + st];
      if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
        sv[tid] = ov;
        si[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    tmp_vals[bid] = sv[0];
    tmp_ids[bid]  = si[0];
  }
}

__global__ void __launch_bounds__(64)
k_argmax_stage2(const float* __restrict__ tmp_vals, const int32_t* __restrict__ tmp_ids,
                int32_t* __restrict__ out_id, int n_blocks) {
  int tid = threadIdx.x;
  __shared__ float sv[64];
  __shared__ int   si[64];
  sv[tid] = (tid < n_blocks) ? tmp_vals[tid] : -INFINITY;
  si[tid] = (tid < n_blocks) ? tmp_ids[tid]  : 0;
  __syncthreads();
  for (int st = 32; st > 0; st >>= 1) {
    if (tid < st) {
      float ov = sv[tid + st];
      int   oi = si[tid + st];
      if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
        sv[tid] = ov;
        si[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_id[0] = si[0];
}

// ---------- Q8_1 quantization + Q8_0 / BF16 / F32 GEMV ----------
__global__ void k_quantize_q8_1(const float* __restrict__ x, BlockQ8_1* __restrict__ out, int total_blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= total_blocks) return;
  const float* src = x + static_cast<size_t>(b) * 32;
  float amax = 0.0f;
  float vals[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    vals[i] = src[i];
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  float d = amax / 127.0f;
  float id = d != 0.0f ? 1.0f / d : 0.0f;
  BlockQ8_1 q;
  int sum_q = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int qi = max(-127, min(127, __float2int_rn(vals[i] * id)));
    q.qs[i] = static_cast<int8_t>(qi);
    sum_q += qi;
  }
  q.d = d_f32_to_f16(d);
  q.s = d_f32_to_f16(d * static_cast<float>(sum_q));
  out[b] = q;
}

__global__ void k_dequant_q8_0_to_bf16(const BlockQ8_0* __restrict__ src, uint16_t* __restrict__ dst,
                                       int total_blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= total_blocks) return;
  const BlockQ8_0 blk = src[b];
  float d = d_f16_to_f32(blk.d);
  uint16_t* out = dst + static_cast<size_t>(b) * 32;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    out[i] = d_f32_to_bf16(static_cast<float>(blk.qs[i]) * d);
  }
}

__global__ void k_dequant_q6_k_to_bf16(const BlockQ6_K* __restrict__ src, uint16_t* __restrict__ dst,
                                       int total_blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= total_blocks) return;
  const BlockQ6_K& blk = src[b];
  float d = d_f16_to_f32(blk.d);
  uint16_t* out = dst + static_cast<size_t>(b) * 256;
  for (int h = 0; h < 2; ++h) {
    for (int l = 0; l < 32; ++l) {
      uint8_t ql0 = blk.ql[h * 64 + l];
      uint8_t ql1 = blk.ql[h * 64 + 32 + l];
      uint8_t qh  = blk.qh[h * 32 + l];
      int is = l >> 4;
      float s0 = d * static_cast<float>(blk.scales[h * 8 + is + 0]);
      float s1 = d * static_cast<float>(blk.scales[h * 8 + is + 2]);
      float s2 = d * static_cast<float>(blk.scales[h * 8 + is + 4]);
      float s3 = d * static_cast<float>(blk.scales[h * 8 + is + 6]);
      int q0 = static_cast<int>((ql0 & 0x0Fu) | ((qh & 3u) << 4)) - 32;
      int q1 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
      int q2 = static_cast<int>((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32;
      int q3 = static_cast<int>((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32;
      out[h * 128 + 0 * 32 + l] = d_f32_to_bf16(s0 * static_cast<float>(q0));
      out[h * 128 + 1 * 32 + l] = d_f32_to_bf16(s1 * static_cast<float>(q1));
      out[h * 128 + 2 * 32 + l] = d_f32_to_bf16(s2 * static_cast<float>(q2));
      out[h * 128 + 3 * 32 + l] = d_f32_to_bf16(s3 * static_cast<float>(q3));
    }
  }
}

__global__ void k_dequant_iq4_nl_to_bf16(const BlockIq4Nl* __restrict__ src, uint16_t* __restrict__ dst,
                                         int total_blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= total_blocks) return;
  const BlockIq4Nl blk = src[b];
  float d = d_f16_to_f32(blk.d);
  uint16_t* out = dst + static_cast<size_t>(b) * 32;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    uint8_t byte = blk.qs[i];
    out[i]      = d_f32_to_bf16(static_cast<float>(d_kvalues_iq4nl[byte & 0x0Fu]) * d);
    out[i + 16] = d_f32_to_bf16(static_cast<float>(d_kvalues_iq4nl[byte >> 4]) * d);
  }
}

__global__ void __launch_bounds__(128)
k_lmhead_rescore_bf16(const uint16_t* __restrict__ w_bf16,
                      const float* __restrict__ x_f32,
                      const int32_t* __restrict__ topk_ids,
                      float* __restrict__ logits_inout,
                      int top_k, int vocab, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int ki   = blockIdx.x * 4 + wave;
  int tok  = blockIdx.y;
  if (ki >= top_k) return;
  int row = topk_ids[static_cast<size_t>(tok) * top_k + ki];
  if (row < 0 || row >= vocab) return;

  const uint2*  w4 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * K);
  int k4 = K >> 2;
  float acc = 0.0f;
  for (int i = lane; i < k4; i += 32) {
    uint2 wv = w4[i];
    float4 xv = x4[i];
    acc += d_bf16_to_f32(wv.x & 0xFFFFu) * xv.x;
    acc += d_bf16_to_f32(wv.x >> 16)     * xv.y;
    acc += d_bf16_to_f32(wv.y & 0xFFFFu) * xv.z;
    acc += d_bf16_to_f32(wv.y >> 16)     * xv.w;
  }
  acc = warp_reduce_sum32(acc);
  if (lane == 0) logits_inout[static_cast<size_t>(tok) * vocab + row] = acc;
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = d_f32_to_bf16(src[i]);
}

using i32x4_t  = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using i32x8_t  = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using f16x16_t = __attribute__((ext_vector_type(16))) _Float16;
using f32x8_t  = __attribute__((ext_vector_type(8))) float;

#if defined(__gfx1200__) || defined(__gfx1201__)
using f16x8_t  = __attribute__((ext_vector_type(8))) _Float16;
using bf16x8_t = __attribute__((ext_vector_type(8))) short;
using i32x2_t  = __attribute__((__vector_size__(2 * sizeof(int)))) int;

__device__ __forceinline__ int d_wmma_row(int m, int half) {
  return half * 8 + m;
}
__device__ __forceinline__ f32x8_t d_wmma_f16(const f16x16_t& a, const f16x16_t& b, f32x8_t c, int half) {
  f16x8_t ah, bh;
  if (half) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { ah[i] = a[8 + i]; bh[i] = b[8 + i]; }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) { ah[i] = a[i]; bh[i] = b[i]; }
  }
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, c);
}
__device__ __forceinline__ i32x8_t d_wmma_i8(const i32x4_t& a, const i32x4_t& b, i32x8_t c, int half) {
  i32x2_t ah = half ? i32x2_t{a[2], a[3]} : i32x2_t{a[0], a[1]};
  i32x2_t bh = half ? i32x2_t{b[2], b[3]} : i32x2_t{b[0], b[1]};
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ah, true, bh, c, false);
}
#else
__device__ __forceinline__ int d_wmma_row(int m, int half) {
  return 2 * m + half;
}
__device__ __forceinline__ f32x8_t d_wmma_f16(const f16x16_t& a, const f16x16_t& b, f32x8_t c, int /*half*/) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ i32x8_t d_wmma_i8(const i32x4_t& a, const i32x4_t& b, i32x8_t c, int /*half*/) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#endif

// Double-Buffered Direct Q8_0 x Q8_1 iu8 WMMA GEMM for gfx1151 prefill!
// BM=128, BN=128, BK=64 (2 Q8 blocks/stage), 8 waves (4x2 -> 32M x 64N/wave), ~44 KB LDS, 1 barrier/64-K!
// Computes out[N, M] = act?(X[N, K] * W[M, K]^T) using native RDNA3 v_wmma_i32_16x16x16_iu8_w32.
__global__ void __launch_bounds__(256)
k_gemm_q8_0_q8_1_wmma(const BlockQ8_0* __restrict__ W,
                      const BlockQ8_1* __restrict__ X,
                      float* __restrict__ out,
                      int M, int N, int K,
                      bool apply_act, float relu_clamp) {
  int tid    = threadIdx.x;
  int wave   = tid >> 5;   // 0..7
  int lane   = tid & 31;   // 0..31
  int lane16 = lane & 15;  // 0..15
  int half   = lane >> 4;  // 0..1
  int wm     = wave >> 1;  // 0..3 (32 M-rows per wave -> 128 M-rows/block)
  int wn     = wave & 1;   // 0..1 (64 N-cols per wave -> 128 N-cols/block!)

  int m_base = blockIdx.x * 128;
  int n_base = blockIdx.y * 128;
  int nb     = K >> 5;

  // Double-buffered uint4 LDS (5 uint4s/row = 80B -> 64B data + 16B pad, zero bank conflicts!)
  __shared__ uint4 sh_w[2][128][5];
  __shared__ float sh_wd[2][2][128];
  __shared__ uint4 sh_x[2][128][5];
  __shared__ float sh_xd[2][2][128];

  float acc[2][4][8];
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int in = 0; in < 4; ++in)
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[im][in][k] = 0.0f;

  // Each of 256 threads owns 1 W-block (idx = tid&127, ks = tid>>7) AND 1 X-block (idx = tid&127, ks = tid>>7)!
  int idx = tid & 127;
  int ks  = tid >> 7;
  int r_g = m_base + idx;
  int c_g = n_base + idx;

  auto load_wx = [&](int kb0, uint4& w0, uint4& w1, float& wd, uint4& x0, uint4& x1, float& xd) {
    int kb = kb0 + ks;
    if (r_g < M && kb < nb) {
      const BlockQ8_0& wb = W[static_cast<size_t>(r_g) * nb + kb];
      const int* wp = reinterpret_cast<const int*>(wb.qs);
      w0 = make_uint4(wp[0], wp[1], wp[2], wp[3]);
      w1 = make_uint4(wp[4], wp[5], wp[6], wp[7]);
      wd = d_f16_to_f32(wb.d);
    } else {
      w0 = make_uint4(0, 0, 0, 0);
      w1 = make_uint4(0, 0, 0, 0);
      wd = 0.0f;
    }
    if (c_g < N && kb < nb) {
      const BlockQ8_1& xb = X[static_cast<size_t>(c_g) * nb + kb];
      const int* xp = reinterpret_cast<const int*>(xb.qs);
      x0 = make_uint4(xp[0], xp[1], xp[2], xp[3]);
      x1 = make_uint4(xp[4], xp[5], xp[6], xp[7]);
      xd = d_f16_to_f32(xb.d);
    } else {
      x0 = make_uint4(0, 0, 0, 0);
      x1 = make_uint4(0, 0, 0, 0);
      xd = 0.0f;
    }
  };

  uint4 pw0, pw1, px0, px1;
  float pwd, pxd;
  load_wx(0, pw0, pw1, pwd, px0, px1, pxd);
  sh_w[0][idx][ks * 2 + 0] = pw0;
  sh_w[0][idx][ks * 2 + 1] = pw1;
  sh_wd[0][ks][idx]        = pwd;
  sh_x[0][idx][ks * 2 + 0] = px0;
  sh_x[0][idx][ks * 2 + 1] = px1;
  sh_xd[0][ks][idx]        = pxd;
  __syncthreads();

  int buf = 0;
  for (int kb0 = 0; kb0 < nb; kb0 += 2) {
    bool has_next = (kb0 + 2 < nb);
    if (has_next) {
      load_wx(kb0 + 2, pw0, pw1, pwd, px0, px1, pxd);
    }

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      i32x4_t a_lo[2], a_hi[2], b_lo[4], b_hi[4];
      float wd_v[2][8];
      float xd_v[4];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        int rl = wm * 32 + im * 16 + lane16;
        uint4 u0 = sh_w[buf][rl][s * 2 + 0];
        uint4 u1 = sh_w[buf][rl][s * 2 + 1];
        a_lo[im] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        a_hi[im] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        int rb = wm * 32 + im * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) wd_v[im][k] = sh_wd[buf][s][rb + d_wmma_row(k, half)];
      }
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        int cl = wn * 64 + in * 16 + lane16;
        uint4 u0 = sh_x[buf][cl][s * 2 + 0];
        uint4 u1 = sh_x[buf][cl][s * 2 + 1];
        b_lo[in] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        b_hi[in] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        xd_v[in] = sh_xd[buf][s][cl];
      }

#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          i32x8_t isum = {0, 0, 0, 0, 0, 0, 0, 0};
          isum = d_wmma_i8(a_lo[im], b_lo[in], isum, half);
          isum = d_wmma_i8(a_hi[im], b_hi[in], isum, half);
          float xd = xd_v[in];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[im][in][k] += static_cast<float>(isum[k]) * (wd_v[im][k] * xd);
          }
        }
      }
    }

    if (has_next) {
      int nbuf = buf ^ 1;
      sh_w[nbuf][idx][ks * 2 + 0] = pw0;
      sh_w[nbuf][idx][ks * 2 + 1] = pw1;
      sh_wd[nbuf][ks][idx]        = pwd;
      sh_x[nbuf][idx][ks * 2 + 0] = px0;
      sh_x[nbuf][idx][ks * 2 + 1] = px1;
      sh_xd[nbuf][ks][idx]        = pxd;
      __syncthreads();
      buf = nbuf;
    }
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
    int r_base = m_base + wm * 32 + im * 16;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      int col = n_base + wn * 64 + in * 16 + lane16;
      if (col < N) {
        float* dst_col = out + static_cast<size_t>(col) * M;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          int row = r_base + d_wmma_row(k, half);
          if (row < M) {
            float v = acc[im][in][k];
            if (apply_act) v = d_relu_tanh_sqr(v, relu_clamp);
            dst_col[row] = v;
          }
        }
      }
    }
  }
}

// Double-Buffered Direct IQ4_NL x Q8_1 iu8 WMMA GEMM (BM=128, BN=128, BK=64, 44 KB LDS, 1 barrier/64-K!)
__global__ void __launch_bounds__(256)
k_gemm_iq4_nl_q8_1_wmma(const BlockIq4Nl* __restrict__ W,
                        const BlockQ8_1* __restrict__ X,
                        float* __restrict__ out,
                        int M, int N, int K,
                        bool apply_act, float relu_clamp) {
  int tid    = threadIdx.x;
  int wave   = tid >> 5;
  int lane   = tid & 31;
  int lane16 = lane & 15;
  int half   = lane >> 4;
  int wm     = wave >> 1;
  int wn     = wave & 1;

  int m_base = blockIdx.x * 128;
  int n_base = blockIdx.y * 128;
  int nb     = K >> 5;

  __shared__ uint4 sh_w[2][128][5];
  __shared__ float sh_wd[2][2][128];
  __shared__ uint4 sh_x[2][128][5];
  __shared__ float sh_xd[2][2][128];

  float acc[2][4][8];
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int in = 0; in < 4; ++in)
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[im][in][k] = 0.0f;

  int idx = tid & 127;
  int ks  = tid >> 7;
  int r_g = m_base + idx;
  int c_g = n_base + idx;

  auto load_wx = [&](int kb0, uint4& w0, uint4& w1, float& wd, uint4& x0, uint4& x1, float& xd) {
    int kb = kb0 + ks;
    if (r_g < M && kb < nb) {
      const BlockIq4Nl wb = W[static_cast<size_t>(r_g) * nb + kb];
      wd = d_f16_to_f32(wb.d);
      uint32_t lo[4], hi[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint8_t b0 = wb.qs[4 * i + 0], b1 = wb.qs[4 * i + 1], b2 = wb.qs[4 * i + 2], b3 = wb.qs[4 * i + 3];
        lo[i] = static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b0 & 0xF])) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b1 & 0xF])) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b2 & 0xF])) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b3 & 0xF])) << 24);
        hi[i] = static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b0 >> 4])) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b1 >> 4])) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b2 >> 4])) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[b3 >> 4])) << 24);
      }
      w0 = make_uint4(lo[0], lo[1], lo[2], lo[3]);
      w1 = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    } else {
      w0 = make_uint4(0, 0, 0, 0);
      w1 = make_uint4(0, 0, 0, 0);
      wd = 0.0f;
    }
    if (c_g < N && kb < nb) {
      const BlockQ8_1& xb = X[static_cast<size_t>(c_g) * nb + kb];
      const int* xp = reinterpret_cast<const int*>(xb.qs);
      x0 = make_uint4(xp[0], xp[1], xp[2], xp[3]);
      x1 = make_uint4(xp[4], xp[5], xp[6], xp[7]);
      xd = d_f16_to_f32(xb.d);
    } else {
      x0 = make_uint4(0, 0, 0, 0);
      x1 = make_uint4(0, 0, 0, 0);
      xd = 0.0f;
    }
  };

  uint4 pw0, pw1, px0, px1;
  float pwd, pxd;
  load_wx(0, pw0, pw1, pwd, px0, px1, pxd);
  sh_w[0][idx][ks * 2 + 0] = pw0;
  sh_w[0][idx][ks * 2 + 1] = pw1;
  sh_wd[0][ks][idx]        = pwd;
  sh_x[0][idx][ks * 2 + 0] = px0;
  sh_x[0][idx][ks * 2 + 1] = px1;
  sh_xd[0][ks][idx]        = pxd;
  __syncthreads();

  int buf = 0;
  for (int kb0 = 0; kb0 < nb; kb0 += 2) {
    bool has_next = (kb0 + 2 < nb);
    if (has_next) {
      load_wx(kb0 + 2, pw0, pw1, pwd, px0, px1, pxd);
    }

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      i32x4_t a_lo[2], a_hi[2], b_lo[4], b_hi[4];
      float wd_v[2][8];
      float xd_v[4];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        int rl = wm * 32 + im * 16 + lane16;
        uint4 u0 = sh_w[buf][rl][s * 2 + 0];
        uint4 u1 = sh_w[buf][rl][s * 2 + 1];
        a_lo[im] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        a_hi[im] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        int rb = wm * 32 + im * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) wd_v[im][k] = sh_wd[buf][s][rb + d_wmma_row(k, half)];
      }
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        int cl = wn * 64 + in * 16 + lane16;
        uint4 u0 = sh_x[buf][cl][s * 2 + 0];
        uint4 u1 = sh_x[buf][cl][s * 2 + 1];
        b_lo[in] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        b_hi[in] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        xd_v[in] = sh_xd[buf][s][cl];
      }

#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          i32x8_t isum = {0, 0, 0, 0, 0, 0, 0, 0};
          isum = d_wmma_i8(a_lo[im], b_lo[in], isum, half);
          isum = d_wmma_i8(a_hi[im], b_hi[in], isum, half);
          float xd = xd_v[in];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[im][in][k] += static_cast<float>(isum[k]) * (wd_v[im][k] * xd);
          }
        }
      }
    }

    if (has_next) {
      int nbuf = buf ^ 1;
      sh_w[nbuf][idx][ks * 2 + 0] = pw0;
      sh_w[nbuf][idx][ks * 2 + 1] = pw1;
      sh_wd[nbuf][ks][idx]        = pwd;
      sh_x[nbuf][idx][ks * 2 + 0] = px0;
      sh_x[nbuf][idx][ks * 2 + 1] = px1;
      sh_xd[nbuf][ks][idx]        = pxd;
      __syncthreads();
      buf = nbuf;
    }
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
    int r_base = m_base + wm * 32 + im * 16;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      int col = n_base + wn * 64 + in * 16 + lane16;
      if (col < N) {
        float* dst_col = out + static_cast<size_t>(col) * M;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          int row = r_base + d_wmma_row(k, half);
          if (row < M) {
            float v = acc[im][in][k];
            if (apply_act) v = d_relu_tanh_sqr(v, relu_clamp);
            dst_col[row] = v;
          }
        }
      }
    }
  }
}

// Multi-column Q8_0 x Q8_1 GEMV: reads each weight row ONCE for all NT=1..4 tokens (2-4x less BW for MTP!)
template <int NT>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_q8_1_mc(const BlockQ8_0* __restrict__ W,
                    const BlockQ8_1* __restrict__ X,
                    float* __restrict__ out,
                    int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  if (row >= M) return;

  int nb = K >> 5;
  const BlockQ8_0* w_row = W + static_cast<size_t>(row) * nb;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const BlockQ8_0& wb = w_row[b];
    const int* wq = reinterpret_cast<const int*>(wb.qs);
    float wd = d_f16_to_f32(wb.d);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const BlockQ8_1& xb = X[static_cast<size_t>(t) * nb + b];
      const int* xq = reinterpret_cast<const int*>(xb.qs);
      int isum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        isum = d_sdot4(wq[i], xq[i], isum);
      }
      acc[t] += static_cast<float>(isum) * (wd * d_f16_to_f32(xb.d));
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = warp_reduce_sum32(acc[t]);
    if (lane == 0) out[static_cast<size_t>(t) * M + row] = v;
  }
}

// Multi-column IQ4_NL x Q8_1 GEMV: reads each 18-byte block ONCE for all NT=1..4 tokens, hardware sudot4!
template <int NT>
__global__ void __launch_bounds__(128)
k_gemv_iq4_nl_q8_1_mc(const BlockIq4Nl* __restrict__ W,
                      const BlockQ8_1* __restrict__ X,
                      float* __restrict__ out,
                      int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  if (row >= M) return;

  int nb = K >> 5;
  const BlockIq4Nl* w_row = W + static_cast<size_t>(row) * nb;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const BlockIq4Nl wb = w_row[b];
    float wd = d_f16_to_f32(wb.d);
    int wlo[4], whi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint8_t b0 = wb.qs[4 * i + 0];
      uint8_t b1 = wb.qs[4 * i + 1];
      uint8_t b2 = wb.qs[4 * i + 2];
      uint8_t b3 = wb.qs[4 * i + 3];
      wlo[i] = (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b0 & 0xF]))) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b1 & 0xF])) << 8) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b2 & 0xF])) << 16) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b3 & 0xF])) << 24);
      whi[i] = (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b0 >> 4]))) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b1 >> 4])) << 8) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b2 >> 4])) << 16) |
               (static_cast<int>(static_cast<uint8_t>(d_kvalues_iq4nl[b3 >> 4])) << 24);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const BlockQ8_1& xb = X[static_cast<size_t>(t) * nb + b];
      const int* xq = reinterpret_cast<const int*>(xb.qs);
      int isum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        isum = d_sdot4(wlo[i], xq[i],     isum);
        isum = d_sdot4(whi[i], xq[i + 4], isum);
      }
      acc[t] += static_cast<float>(isum) * (wd * d_f16_to_f32(xb.d));
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = warp_reduce_sum32(acc[t]);
    if (lane == 0) out[static_cast<size_t>(t) * M + row] = v;
  }
}

// Multi-column BF16 x F32 GEMV: 8B streaming loads (aux=6, 256B/wave = 2 cache lines),
// COLS=2 activation reuse, NT=1..8, 100% bit-exact FP32 reduction order vs scalar BF16 GEMV!
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
template <int NT, int COLS = 1>
__global__ void __launch_bounds__(128)
k_gemv_bf16_f32_mc(const uint16_t* __restrict__ W,
                   const float* __restrict__ X,
                   float* __restrict__ out,
                   int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * COLS;
  if (row0 >= M) return;

  float acc[COLS][NT];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[c][t] = 0.0f;
  }

  int k4 = K >> 2;
  const size_t row_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * row_bytes));
  uint32_t row_off[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = min(row0 + c, M - 1);
    row_off[c] = static_cast<uint32_t>(static_cast<size_t>(r) * row_bytes);
  }
#else
  const uint2* w4[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = min(row0 + c, M - 1);
    w4[c] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(r) * K);
  }
#endif
  for (int i = lane; i < k4; i += 32) {
    uint2 wv[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      auto raw = __builtin_amdgcn_raw_buffer_load_b64(wr, row_off[c] + static_cast<uint32_t>(i << 3), 0, 6);
      wv[c] = __builtin_bit_cast(uint2, raw);
#else
      wv[c] = w4[c][i];
#endif
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(t) * K)[i];
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        float f0 = d_bf16_to_f32(wv[c].x & 0xFFFFu);
        float f1 = d_bf16_to_f32(wv[c].x >> 16);
        float f2 = d_bf16_to_f32(wv[c].y & 0xFFFFu);
        float f3 = d_bf16_to_f32(wv[c].y >> 16);
        acc[c][t] += f0 * xv.x + f1 * xv.y + f2 * xv.z + f3 * xv.w;
      }
    }
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    if (row0 + c < M) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        float v = warp_reduce_sum32(acc[c][t]);
        if (lane == 0) out[static_cast<size_t>(t) * M + (row0 + c)] = v;
      }
    }
  }
}

// Fused BF16 pair GEMV (ssm_alpha + ssm_beta in 1 launch, N=1..8, streaming aux=6, bit-exact k4 order!)
template <int NT>
__global__ void __launch_bounds__(128)
k_gemv_bf16_pair_mc(const uint16_t* __restrict__ Wa, int Ma, float* __restrict__ out_a,
                    const uint16_t* __restrict__ Wb, int Mb, float* __restrict__ out_b,
                    const float* __restrict__ X, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
  if (g_row >= Ma + Mb) return;

  const bool is_b = (g_row >= Ma);
  const uint16_t* W   = is_b ? Wb : Wa;
  float*          out = is_b ? out_b : out_a;
  const int       M   = is_b ? Mb : Ma;
  const int       row = is_b ? (g_row - Ma) : g_row;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  const int k4 = K >> 2;
  const size_t row_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * row_bytes));
  const uint32_t row_off = static_cast<uint32_t>(static_cast<size_t>(row) * row_bytes);
#else
  const uint2* w4 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * K);
#endif
  for (int i = lane; i < k4; i += 32) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw = __builtin_amdgcn_raw_buffer_load_b64(wr, row_off + static_cast<uint32_t>(i << 3), 0, 6);
    uint2 wv = __builtin_bit_cast(uint2, raw);
#else
    uint2 wv = w4[i];
#endif
    float f0 = d_bf16_to_f32(wv.x & 0xFFFFu);
    float f1 = d_bf16_to_f32(wv.x >> 16);
    float f2 = d_bf16_to_f32(wv.y & 0xFFFFu);
    float f3 = d_bf16_to_f32(wv.y >> 16);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(t) * K)[i];
      acc[t] += f0 * xv.x + f1 * xv.y + f2 * xv.z + f3 * xv.w;
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = warp_reduce_sum32(acc[t]);
    if (lane == 0) out[static_cast<size_t>(t) * M + row] = v;
  }
}

// Multi-column Q6_K x Q8_1 GEMV: reads each weight block ONCE for all NT=1..4 tokens, hardware sudot4!
template <int NT>
__global__ void __launch_bounds__(128)
k_gemv_q6_k_q8_1_mc(const BlockQ6_K* __restrict__ W,
                    const BlockQ8_1* __restrict__ X,
                    float* __restrict__ out,
                    int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  if (row >= M) return;

  int nb = K >> 8;  // K / 256
  const BlockQ6_K* w_row = W + static_cast<size_t>(row) * nb;

  int seg = lane >> 3;
  int g   = lane & 7;
  int ql_off = (seg & 1) * 32 + g * 4;
  int ql_sh  = (seg >> 1) * 4;
  int qh_sh  = seg * 2;
  int sc_in_half = (g >> 2) + seg * 2;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    const BlockQ6_K& wb = w_row[b];
    float wd = d_f16_to_f32(wb.d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* qlp = wb.ql + h * 64 + ql_off;
      const uint8_t* qhp = wb.qh + h * 32 + g * 4;
      int w0 = static_cast<int>(((qlp[0] >> ql_sh) & 0x0Fu) | (((qhp[0] >> qh_sh) & 3u) << 4)) - 32;
      int w1 = static_cast<int>(((qlp[1] >> ql_sh) & 0x0Fu) | (((qhp[1] >> qh_sh) & 3u) << 4)) - 32;
      int w2 = static_cast<int>(((qlp[2] >> ql_sh) & 0x0Fu) | (((qhp[2] >> qh_sh) & 3u) << 4)) - 32;
      int w3 = static_cast<int>(((qlp[3] >> ql_sh) & 0x0Fu) | (((qhp[3] >> qh_sh) & 3u) << 4)) - 32;
      int w4 = (w0 & 0xFF) | ((w1 & 0xFF) << 8) | ((w2 & 0xFF) << 16) | ((w3 & 0xFF) << 24);
      float sc_wd = static_cast<float>(wb.scales[h * 8 + sc_in_half]) * wd;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const BlockQ8_1& xb = X[static_cast<size_t>(t) * (nb * 8) + b * 8 + h * 4 + seg];
        int x4 = reinterpret_cast<const int*>(xb.qs)[g];
        int isum = d_sdot4(w4, x4, 0);
        acc[t] += static_cast<float>(isum) * (sc_wd * d_f16_to_f32(xb.d));
      }
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = warp_reduce_sum32(acc[t]);
    if (lane == 0) out[static_cast<size_t>(t) * M + row] = v;
  }
}

template <int NT>
__global__ void __launch_bounds__(128)
k_gemv_f32_f32_mc(const float* __restrict__ W,
                  const float* __restrict__ X,
                  float* __restrict__ out,
                  int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  if (row >= M) return;
  const float* w_row = W + static_cast<size_t>(row) * K;
  int k4 = K >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w_row);

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  for (int i = lane; i < k4; i += 32) {
    float4 wv = w4[i];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(t) * K)[i];
      acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
  }
  for (int i = (k4 << 2) + lane; i < K; i += 32) {
    float wv = w_row[i];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] += wv * X[static_cast<size_t>(t) * K + i];
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = warp_reduce_sum32(acc[t]);
    if (lane == 0) out[static_cast<size_t>(t) * M + row] = v;
  }
}

// ---------- GDP Conv1d(k=4) + SiLU ----------
__global__ void k_gdp_conv1d_silu(const float* __restrict__ q_in,
                                  const float* __restrict__ k_in,
                                  const float* __restrict__ v_in,
                                  float* __restrict__ conv_state,
                                  const float* __restrict__ conv_w,
                                  float* __restrict__ out_mixed,
                                  int n_tokens, int dq, int dk, int dv, int C,
                                  float* __restrict__ rb_conv_out,
                                  size_t rb_conv_stride) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;

  // conv_w has GGUF shape [k=4, C] -> 4 contiguous floats per channel c
  float w0 = conv_w[c * 4 + 0];
  float w1 = conv_w[c * 4 + 1];
  float w2 = conv_w[c * 4 + 2];
  float w3 = conv_w[c * 4 + 3];

  // conv_state[3, C]: s0 = t-3, s1 = t-2, s2 = t-1
  float s0 = conv_state[0 * C + c];
  float s1 = conv_state[1 * C + c];
  float s2 = conv_state[2 * C + c];

  for (int t = 0; t < n_tokens; ++t) {
    float x;
    if (c < dq) {
      x = q_in[static_cast<size_t>(t) * dq + c];
    } else if (c < dq + dk) {
      x = k_in[static_cast<size_t>(t) * dk + (c - dq)];
    } else {
      x = v_in[static_cast<size_t>(t) * dv + (c - dq - dk)];
    }
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    out_mixed[static_cast<size_t>(t) * C + c] = d_silu(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (rb_conv_out != nullptr && t < n_tokens - 1) {
      float* dst_rb = rb_conv_out + static_cast<size_t>(t) * rb_conv_stride;
      dst_rb[0 * C + c] = s0;
      dst_rb[1 * C + c] = s1;
      dst_rb[2 * C + c] = s2;
    }
  }

  conv_state[0 * C + c] = s0;
  conv_state[1 * C + c] = s1;
  conv_state[2 * C + c] = s2;
}

// 2D Parallel non-recurrent GDP Conv1d(k=4) + SiLU for prefill (n_tokens > 4, 8192 blocks across 40 CUs!)
__global__ void __launch_bounds__(256)
k_gdp_conv1d_silu_prefill(const float* __restrict__ q_in,
                          const float* __restrict__ k_in,
                          const float* __restrict__ v_in,
                          const float* __restrict__ conv_state,
                          const float* __restrict__ conv_w,
                          float* __restrict__ out_mixed,
                          int n_tokens, int dq, int dk, int dv, int C) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int t0 = blockIdx.y * 64;
  int t1 = min(n_tokens, t0 + 64);

  float w0 = conv_w[c * 4 + 0];
  float w1 = conv_w[c * 4 + 1];
  float w2 = conv_w[c * 4 + 2];
  float w3 = conv_w[c * 4 + 3];

  const float* src;
  int stride, col;
  if (c < dq) {
    src = q_in; stride = dq; col = c;
  } else if (c < dq + dk) {
    src = k_in; stride = dk; col = c - dq;
  } else {
    src = v_in; stride = dv; col = c - dq - dk;
  }
  auto load_x = [&](int t) -> float {
    if (t < 0) return conv_state[(3 + t) * C + c];
    return src[static_cast<size_t>(t) * stride + col];
  };

  float s0 = load_x(t0 - 3);
  float s1 = load_x(t0 - 2);
  float s2 = load_x(t0 - 1);
  for (int t = t0; t < t1; ++t) {
    float x = src[static_cast<size_t>(t) * stride + col];
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    out_mixed[static_cast<size_t>(t) * C + c] = d_silu(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
}

__global__ void __launch_bounds__(256)
k_gdp_conv1d_update_state(const float* __restrict__ q_in,
                          const float* __restrict__ k_in,
                          const float* __restrict__ v_in,
                          float* __restrict__ conv_state,
                          int n_tokens, int dq, int dk, int dv, int C) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  const float* src;
  int stride, col;
  if (c < dq) {
    src = q_in; stride = dq; col = c;
  } else if (c < dq + dk) {
    src = k_in; stride = dk; col = c - dq;
  } else {
    src = v_in; stride = dv; col = c - dq - dk;
  }
  conv_state[0 * C + c] = src[static_cast<size_t>(n_tokens - 3) * stride + col];
  conv_state[1 * C + c] = src[static_cast<size_t>(n_tokens - 2) * stride + col];
  conv_state[2 * C + c] = src[static_cast<size_t>(n_tokens - 1) * stride + col];
}

// ---------- Fused 3-Householder Rectangular GDP (S[h=24, v=64, d=128]) in VGPRs! ----------
// 4 blocks per head (gridDim.x = h * 4 = 96 -> saturates all 40 CUs!), blockDim.x = 128 (4 waves).
// Each block owns 16 rows of V (4 rows/wave -> 16 VGPRs for s_reg) and stages TB=8 tokens in LDS
// (all 4 waves busy normalizing q, k0, k1, k2 in parallel, 8x fewer __syncthreads()!).
__global__ void __launch_bounds__(128, 2)
k_gdp_step_r3(const float* __restrict__ mixed,
              const float* __restrict__ alpha_raw,
              const float* __restrict__ beta_raw,
              const float* __restrict__ ssm_a,
              const float* __restrict__ ssm_dt_b,
              float decay_min,
              float* __restrict__ state,
              float* __restrict__ out_gdp,
              int n_tokens, int h, int C,
              float* __restrict__ rb_state_out,
              size_t rb_state_stride) {
  constexpr int D  = 128;
  constexpr int V  = 64;
  constexpr int R  = 3;
  constexpr int TB = 8;

  int hi      = blockIdx.x >> 2;        // 0..23
  int v_chunk = (blockIdx.x & 3) * 16;  // 0, 16, 32, 48
  int tid     = threadIdx.x;
  int wave    = tid >> 5;               // 0..3
  int lane    = tid & 31;               // 0..31
  int v_local = wave * 4;               // 0, 4, 8, 12 within v_chunk
  int v_base  = v_chunk + v_local;      // 0..63
  int d_base  = lane * 4;               // 0..124

  float* S_head = state + static_cast<size_t>(hi) * V * D;

  float s_reg[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = *reinterpret_cast<const float4*>(S_head + (v_base + j) * D + d_base);
    s_reg[j][0] = s4.x; s_reg[j][1] = s4.y; s_reg[j][2] = s4.z; s_reg[j][3] = s4.w;
  }

  const float a_val = ssm_a[hi];
  const float dt_b  = ssm_dt_b[hi];
  const float scale = rsqrtf(static_cast<float>(D));

  __shared__ float sh_q[TB][D];
  __shared__ float sh_k[TB][R][D];
  __shared__ float sh_v[TB][R][16];
  __shared__ float sh_beta[TB][R];
  __shared__ float sh_decay[TB];

  for (int t0 = 0; t0 < n_tokens; t0 += TB) {
    int tb = min(TB, n_tokens - t0);

    // Stage tb tokens in parallel: wave 0 -> q, waves 1..3 -> k[0..2]; all 4 waves split v/alpha/beta
#pragma nounroll
    for (int u = 0; u < tb; ++u) {
      int t = t0 + u;
      const float* m = mixed + static_cast<size_t>(t) * C;
      if (wave == 0) {
        const float* q_ptr = m + hi * D + d_base;
        float4 q4 = *reinterpret_cast<const float4*>(q_ptr);
        float sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
        sh_q[u][d_base + 0] = q4.x * inv;
        sh_q[u][d_base + 1] = q4.y * inv;
        sh_q[u][d_base + 2] = q4.z * inv;
        sh_q[u][d_base + 3] = q4.w * inv;
      } else {
        int r = wave - 1;
        const float* k_ptr = m + h * D + (r * h + hi) * D + d_base;
        float4 k4 = *reinterpret_cast<const float4*>(k_ptr);
        float sq = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
        float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
        sh_k[u][r][d_base + 0] = k4.x * inv;
        sh_k[u][r][d_base + 1] = k4.y * inv;
        sh_k[u][r][d_base + 2] = k4.z * inv;
        sh_k[u][r][d_base + 3] = k4.w * inv;
      }
    }
    for (int u = wave; u < tb; u += 4) {
      int t = t0 + u;
      const float* v_base_ptr = mixed + static_cast<size_t>(t) * C + h * D * (1 + R);
      if (lane < 16) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          sh_v[u][r][lane] = v_base_ptr[(r * h + hi) * V + v_chunk + lane];
        }
      }
      if (lane == 0) {
        float g = d_softplus(alpha_raw[t * h + hi] + dt_b) * a_val;
        if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
        sh_decay[u] = __expf(g);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float b_raw = beta_raw[t * (h * R) + r * h + hi];
          sh_beta[u][r] = 1.0f / (1.0f + __expf(-b_raw));
        }
      }
    }
    __syncthreads();

#pragma nounroll
    for (int u = 0; u < tb; ++u) {
      int t = t0 + u;
      float decay = sh_decay[u];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s_reg[j][0] *= decay; s_reg[j][1] *= decay; s_reg[j][2] *= decay; s_reg[j][3] *= decay;
      }

#pragma unroll
      for (int r = 0; r < R; ++r) {
        float k0 = sh_k[u][r][d_base + 0];
        float k1 = sh_k[u][r][d_base + 1];
        float k2 = sh_k[u][r][d_base + 2];
        float k3 = sh_k[u][r][d_base + 3];
        float beta = sh_beta[u][r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float dot = s_reg[j][0] * k0 + s_reg[j][1] * k1 + s_reg[j][2] * k2 + s_reg[j][3] * k3;
          dot = warp_reduce_sum32(dot);
          float delta = (sh_v[u][r][v_local + j] - dot) * beta;
          s_reg[j][0] += delta * k0;
          s_reg[j][1] += delta * k1;
          s_reg[j][2] += delta * k2;
          s_reg[j][3] += delta * k3;
        }
      }

      float q0 = sh_q[u][d_base + 0];
      float q1 = sh_q[u][d_base + 1];
      float q2 = sh_q[u][d_base + 2];
      float q3 = sh_q[u][d_base + 3];
      float* dst = out_gdp + (static_cast<size_t>(t) * h + hi) * V;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float dot = s_reg[j][0] * q0 + s_reg[j][1] * q1 + s_reg[j][2] * q2 + s_reg[j][3] * q3;
        dot = warp_reduce_sum32(dot);
        if (lane == 0) dst[v_base + j] = dot * scale;
      }

      if (rb_state_out != nullptr && t < n_tokens - 1) {
        float* S_rb = rb_state_out + static_cast<size_t>(t) * rb_state_stride + static_cast<size_t>(hi) * V * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 s4 = make_float4(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3]);
          *reinterpret_cast<float4*>(S_rb + (v_base + j) * D + d_base) = s4;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = make_float4(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3]);
    *reinterpret_cast<float4*>(S_head + (v_base + j) * D + d_base) = s4;
  }
}

// ---------- 8-Lane/Row Compact-BF16 FusedScan GDP Prefill (values=2 key reuse, 3-step DPP, BF16-panel wo output) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// 8 active waves (threads 0..255) own 2 rows x 16 cols each (8 lanes/row -> only 3 DPP ops, 0 permlanex16!).
// Directly consumes compact BF16 q/k/v/gate (halving DRAM traffic) and writes BF16 panel for l.wo.
template <bool COMPACT_IN, bool FULL8>
__global__ void __launch_bounds__(512)
k_gdp_fused_prefill_8lane(const void* __restrict__ q_in_raw,
                          const void* __restrict__ k_in_raw,
                          const void* __restrict__ v_in_raw,
                          const void* __restrict__ gate_raw,
                          const float* __restrict__ alpha_raw,
                          const float* __restrict__ beta_raw,
                          const float* __restrict__ conv_w,
                          const float* __restrict__ ssm_a,
                          const float* __restrict__ ssm_dt_b,
                          const float* __restrict__ ssm_norm,
                          float decay_min, float eps,
                          float* __restrict__ conv_state,
                          float* __restrict__ state,
                          float* __restrict__ out_f32,
                          uint16_t* __restrict__ out_bf16_panel,
                          int t_offset, int n_tokens, int h) {
  constexpr int D  = 128;
  constexpr int V  = 64;
  constexpr int R  = 3;
  constexpr int TB = 8;

  const int hi       = static_cast<int>(blockIdx.x);
  const int tid      = threadIdx.x;    // 0..511
  const int wave     = tid >> 5;       // 0..15
  const int lane     = tid & 31;       // 0..31
  const int v0       = (tid >> 3) * 2; // 0, 2, ..., 62 for tid < 256; >= 64 idle in recurrence
  const int key_lane = tid & 7;        // 0..7

  const int dq = h * D;
  const int dk = h * R * D;
  const int dv = h * R * V;
  const int C  = dq + dk + dv;

  // Persistent recurrent matrix S[64, 128] in 32 VGPRs per lane across waves 0..7 (8 lanes/row, values=2)
  float* S_head = state + static_cast<size_t>(hi) * V * D;
  float s_reg[2][4][4];
  if (v0 < V) {
#pragma unroll
    for (int vv = 0; vv < 2; ++vv) {
      const float* srow = S_head + static_cast<size_t>(v0 + vv) * D;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        float4 s4 = *reinterpret_cast<const float4*>(srow + st * 32 + key_lane * 4);
        s_reg[vv][st][0] = s4.x; s_reg[vv][st][1] = s4.y;
        s_reg[vv][st][2] = s4.z; s_reg[vv][st][3] = s4.w;
      }
    }
  }

  auto read_elem = [](const void* base, size_t idx) -> float {
    if constexpr (COMPACT_IN) {
      return d_bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    } else {
      return static_cast<const float*>(base)[idx];
    }
  };

  // Q/K conv1d filter state (1 channel per thread for all 512 threads)
  const void* src_qk;
  int stride_qk, col_qk, c_qk;
  if (tid < D) {
    src_qk    = q_in_raw;
    stride_qk = dq;
    col_qk    = hi * D + tid;
    c_qk      = col_qk;
  } else {
    int rk    = (tid - D) >> 7;
    int dc    = tid & 127;
    src_qk    = k_in_raw;
    stride_qk = dk;
    col_qk    = (rk * h + hi) * D + dc;
    c_qk      = dq + col_qk;
  }
  const float wq0 = conv_w[c_qk * 4 + 0];
  const float wq1 = conv_w[c_qk * 4 + 1];
  const float wq2 = conv_w[c_qk * 4 + 2];
  const float wq3 = conv_w[c_qk * 4 + 3];
  float sq0 = conv_state[0 * C + c_qk];
  float sq1 = conv_state[1 * C + c_qk];
  float sq2 = conv_state[2 * C + c_qk];

  // V conv1d filter state (192 channels = waves 0..5)
  float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f;
  int col_v = 0, c_v = 0;
  if (tid < R * V) {
    int rv = tid >> 6;
    int vi = tid & 63;
    col_v  = (rv * h + hi) * V + vi;
    c_v    = dq + dk + col_v;
    wv0 = conv_w[c_v * 4 + 0];
    wv1 = conv_w[c_v * 4 + 1];
    wv2 = conv_w[c_v * 4 + 2];
    wv3 = conv_w[c_v * 4 + 3];
    sv0 = conv_state[0 * C + c_v];
    sv1 = conv_state[1 * C + c_v];
    sv2 = conv_state[2 * C + c_v];
  }

  const int g_wave = wave - 8;
  float norm0 = 0.0f, norm1 = 0.0f;
  if (g_wave >= 0) {
    norm0 = ssm_norm[hi * V + lane];
    norm1 = ssm_norm[hi * V + lane + 32];
  }

  const float a_val = ssm_a[hi];
  const float dt_b  = ssm_dt_b[hi];
  const float scale = rsqrtf(static_cast<float>(D));

  alignas(16) __shared__ float sh_qk[TB][4][D];
  alignas(16) __shared__ float sh_v[TB][R][V];
  alignas(16) __shared__ float sh_out[TB][V];
  __shared__ float sh_decay[TB];
  __shared__ float sh_beta[TB][R];

  float raw_qk[TB];
  float raw_v[TB];
  float raw_a = 0.0f, raw_b0 = 0.0f, raw_b1 = 0.0f, raw_b2 = 0.0f;
  float raw_g0 = 0.0f, raw_g1 = 0.0f;

  auto load_tile = [&](int t_start) {
    if constexpr (FULL8) {
#pragma unroll
      for (int u = 0; u < TB; ++u) {
        raw_qk[u] = read_elem(src_qk, static_cast<size_t>(t_start + u) * stride_qk + col_qk);
      }
      if (tid < R * V) {
#pragma unroll
        for (int u = 0; u < TB; ++u) {
          raw_v[u] = read_elem(v_in_raw, static_cast<size_t>(t_start + u) * dv + col_v);
        }
      }
      if (wave == 6 && lane < TB) {
        int tt = t_start + lane;
        raw_a  = alpha_raw[static_cast<size_t>(tt) * h + hi];
        raw_b0 = beta_raw[static_cast<size_t>(tt) * (h * R) + 0 * h + hi];
        raw_b1 = beta_raw[static_cast<size_t>(tt) * (h * R) + 1 * h + hi];
        raw_b2 = beta_raw[static_cast<size_t>(tt) * (h * R) + 2 * h + hi];
      } else if (g_wave >= 0) {
        size_t gbase = (static_cast<size_t>(t_start + g_wave) * h + hi) * V;
        raw_g0 = read_elem(gate_raw, gbase + lane);
        raw_g1 = read_elem(gate_raw, gbase + lane + 32);
      }
    } else {
      int tb_l = min(TB, (t_offset + n_tokens) - t_start);
#pragma unroll
      for (int u = 0; u < TB; ++u) {
        if (u < tb_l) raw_qk[u] = read_elem(src_qk, static_cast<size_t>(t_start + u) * stride_qk + col_qk);
      }
      if (tid < R * V) {
#pragma unroll
        for (int u = 0; u < TB; ++u) {
          if (u < tb_l) raw_v[u] = read_elem(v_in_raw, static_cast<size_t>(t_start + u) * dv + col_v);
        }
      }
      if (wave == 6 && lane < tb_l) {
        int tt = t_start + lane;
        raw_a  = alpha_raw[static_cast<size_t>(tt) * h + hi];
        raw_b0 = beta_raw[static_cast<size_t>(tt) * (h * R) + 0 * h + hi];
        raw_b1 = beta_raw[static_cast<size_t>(tt) * (h * R) + 1 * h + hi];
        raw_b2 = beta_raw[static_cast<size_t>(tt) * (h * R) + 2 * h + hi];
      } else if (g_wave >= 0 && g_wave < tb_l) {
        size_t gbase = (static_cast<size_t>(t_start + g_wave) * h + hi) * V;
        raw_g0 = read_elem(gate_raw, gbase + lane);
        raw_g1 = read_elem(gate_raw, gbase + lane + 32);
      }
    }
  };

  load_tile(t_offset);

  const int t_end = t_offset + n_tokens;
#pragma unroll 1
  for (int t0 = t_offset; t0 < t_end; t0 += TB) {
    const int tb = FULL8 ? TB : min(TB, t_end - t0);

    // Step A: Conv1d + SiLU -> LDS, alpha/beta -> LDS, gate SiLU -> regs
    const int qk_slot = tid >> 7;
    const int qk_d    = tid & 127;
    if constexpr (FULL8) {
#pragma unroll
      for (int u = 0; u < TB; ++u) {
        float x = raw_qk[u];
        float y = fmaf(wq3, x, fmaf(wq2, sq2, fmaf(wq1, sq1, wq0 * sq0)));
        sh_qk[u][qk_slot][qk_d] = d_silu(y);
        sq0 = sq1; sq1 = sq2; sq2 = x;
      }
      if (tid < R * V) {
        const int rv = tid >> 6;
        const int vi = tid & 63;
#pragma unroll
        for (int u = 0; u < TB; ++u) {
          float x = raw_v[u];
          float y = fmaf(wv3, x, fmaf(wv2, sv2, fmaf(wv1, sv1, wv0 * sv0)));
          sh_v[u][rv][vi] = d_silu(y);
          sv0 = sv1; sv1 = sv2; sv2 = x;
        }
      }
    } else {
#pragma nounroll
      for (int u = 0; u < tb; ++u) {
        float x = raw_qk[u];
        float y = fmaf(wq3, x, fmaf(wq2, sq2, fmaf(wq1, sq1, wq0 * sq0)));
        sh_qk[u][qk_slot][qk_d] = d_silu(y);
        sq0 = sq1; sq1 = sq2; sq2 = x;
      }
      if (tid < R * V) {
        const int rv = tid >> 6;
        const int vi = tid & 63;
#pragma nounroll
        for (int u = 0; u < tb; ++u) {
          float x = raw_v[u];
          float y = fmaf(wv3, x, fmaf(wv2, sv2, fmaf(wv1, sv1, wv0 * sv0)));
          sh_v[u][rv][vi] = d_silu(y);
          sv0 = sv1; sv1 = sv2; sv2 = x;
        }
      }
    }
    float gate0 = 0.0f, gate1 = 0.0f;
    if (wave == 6 && lane < tb) {
      float g = d_softplus(raw_a + dt_b) * a_val;
      if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
      sh_decay[lane]   = __expf(g);
      sh_beta[lane][0] = 1.0f / (1.0f + __expf(-raw_b0));
      sh_beta[lane][1] = 1.0f / (1.0f + __expf(-raw_b1));
      sh_beta[lane][2] = 1.0f / (1.0f + __expf(-raw_b2));
    } else if (g_wave >= 0 && (FULL8 || g_wave < tb)) {
      gate0 = d_silu(raw_g0);
      gate1 = d_silu(raw_g1);
    }
    d_local_sync();

    // Step B: Parallel L2-norm of all tb*4 vectors across all 16 waves (pre-scale Q by 1/sqrt(D)!)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      int vec = wave + pass * 16;
      int u   = vec >> 2;
      int j   = vec & 3;
      if (FULL8 || u < tb) {
        float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[u][j][lane * 4]);
        float sq  = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
        if (j == 0) inv *= scale;
        *reinterpret_cast<float4*>(&sh_qk[u][j][lane * 4]) =
            make_float4(q4.x * inv, q4.y * inv, q4.z * inv, q4.w * inv);
      }
    }
    d_local_sync();

    // Overlap next tile's global reads with the LDS-only 8-lane recurrence!
    if (t0 + TB < t_end) load_tile(t0 + TB);

    // Step C: 8-lane/row r=3 Householder recurrence (8 active waves, values=2 key reuse, 3 fused DPP ops!)
    if (v0 < V) {
#pragma unroll 1
      for (int u = 0; u < (FULL8 ? TB : tb); ++u) {
        const float decay = sh_decay[u];
#pragma unroll
        for (int vv = 0; vv < 2; ++vv)
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int p = 0; p < 4; ++p) s_reg[vv][st][p] *= decay;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float k_vec[4][4];
          const float* k_src = sh_qk[u][(j + 1) & 3];
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            float4 k4 = *reinterpret_cast<const float4*>(k_src + st * 32 + key_lane * 4);
            k_vec[st][0] = k4.x; k_vec[st][1] = k4.y; k_vec[st][2] = k4.z; k_vec[st][3] = k4.w;
          }
          const float beta = (j < 3) ? sh_beta[u][j] : 0.0f;
#pragma unroll
          for (int vv = 0; vv < 2; ++vv) {
            float xp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
              xp[0] = fmaf(s_reg[vv][st][0], k_vec[st][0], xp[0]);
              xp[1] = fmaf(s_reg[vv][st][1], k_vec[st][1], xp[1]);
              xp[2] = fmaf(s_reg[vv][st][2], k_vec[st][2], xp[2]);
              xp[3] = fmaf(s_reg[vv][st][3], k_vec[st][3], xp[3]);
            }
            float dot = (xp[0] + xp[1]) + (xp[2] + xp[3]);
            dot += d_row_peer<1>(dot);
            dot += d_row_peer<2>(dot);
            dot += d_row_peer<4>(dot);
            if (j == 3) {
              if (key_lane == 0) sh_out[u][v0 + vv] = dot;
            } else {
              const float delta = (sh_v[u][j][v0 + vv] - dot) * beta;
#pragma unroll
              for (int st = 0; st < 4; ++st) {
                s_reg[vv][st][0] = fmaf(delta, k_vec[st][0], s_reg[vv][st][0]);
                s_reg[vv][st][1] = fmaf(delta, k_vec[st][1], s_reg[vv][st][1]);
                s_reg[vv][st][2] = fmaf(delta, k_vec[st][2], s_reg[vv][st][2]);
                s_reg[vv][st][3] = fmaf(delta, k_vec[st][3], s_reg[vv][st][3]);
              }
            }
          }
        }
      }
    }
    d_local_sync();

    // Step D: Output Gate + Per-Head RMSNorm -> optional FP32 and/or direct BF16 panel for l.wo!
    if (g_wave >= 0 && (FULL8 || g_wave < tb)) {
      float x0 = sh_out[g_wave][lane]      * gate0;
      float x1 = sh_out[g_wave][lane + 32] * gate1;
      float ss = warp_reduce_sum32(x0 * x0 + x1 * x1);
      float inv = rsqrtf(ss / static_cast<float>(V) + eps);
      float y0 = x0 * inv * norm0;
      float y1 = x1 * inv * norm1;
      const int t_abs = t0 + g_wave;
      if (out_f32 != nullptr) {
        size_t base = (static_cast<size_t>(t_abs) * h + hi) * V;
        out_f32[base + lane]      = y0;
        out_f32[base + lane + 32] = y1;
      }
      if (out_bf16_panel != nullptr) {
        const int strip = t_abs >> 7;
        const int r_loc = t_abs & 127;
        const int col0  = hi * V + lane;
        const int col1  = col0 + 32;
        const size_t strip_off = static_cast<size_t>(strip) * ((h * V) >> 3) * 128;
        out_bf16_panel[(strip_off + static_cast<size_t>(col0 >> 3) * 128 + r_loc) * 8 + (col0 & 7)] = d_f32_to_bf16(y0);
        out_bf16_panel[(strip_off + static_cast<size_t>(col1 >> 3) * 128 + r_loc) * 8 + (col1 & 7)] = d_f32_to_bf16(y1);
      }
    }
  }

  conv_state[0 * C + c_qk] = sq0;
  conv_state[1 * C + c_qk] = sq1;
  conv_state[2 * C + c_qk] = sq2;
  if (tid < R * V) {
    conv_state[0 * C + c_v] = sv0;
    conv_state[1 * C + c_v] = sv1;
    conv_state[2 * C + c_v] = sv2;
  }
  if (v0 < V) {
#pragma unroll
    for (int vv = 0; vv < 2; ++vv) {
      float* srow = S_head + static_cast<size_t>(v0 + vv) * D;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        *reinterpret_cast<float4*>(srow + st * 32 + key_lane * 4) =
            make_float4(s_reg[vv][st][0], s_reg[vv][st][1], s_reg[vv][st][2], s_reg[vv][st][3]);
      }
    }
  }
}

// ---------- Bit-Exact Single-Kernel Fused GDP Prefill (16 waves/head, 0 DRAM intermediate!) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// Preserves exact FP32 arithmetic order of k_gdp_conv1d_silu + k_gdp_step_r3 + k_gdp_gate_rmsnorm + k_quant_planar_q8.
__global__ void __launch_bounds__(512)
k_gdp_fused_prefill(const float* __restrict__ q_in,
                    const float* __restrict__ k_in,
                    const float* __restrict__ v_in,
                    const float* __restrict__ gate,
                    const float* __restrict__ alpha_raw,
                    const float* __restrict__ beta_raw,
                    const float* __restrict__ conv_w,
                    const float* __restrict__ ssm_a,
                    const float* __restrict__ ssm_dt_b,
                    const float* __restrict__ ssm_norm,
                    float decay_min, float eps,
                    float* __restrict__ conv_state,
                    float* __restrict__ state,
                    float* __restrict__ out_f32,
                    int8_t* __restrict__ out_pq8_i8,
                    float* __restrict__ out_pq8_sc,
                    int n_tokens, int h) {
  constexpr int D  = 128;
  constexpr int V  = 64;
  constexpr int R  = 3;
  constexpr int TB = 8;

  const int hi     = blockIdx.x;        // 0..h-1
  const int tid    = threadIdx.x;       // 0..511
  const int wave   = tid >> 5;          // 0..15
  const int lane   = tid & 31;          // 0..31
  const int v_base = wave * 4;          // 0..60 (all 16 waves active in recurrence!)
  const int d_base = lane * 4;          // 0..124

  const int dq = h * D;
  const int dk = h * R * D;
  const int dv = h * R * V;
  const int C  = dq + dk + dv;

  // Persistent recurrent matrix S[64, 128] in 16 VGPRs per thread across ALL 16 waves
  float* S_head = state + static_cast<size_t>(hi) * V * D;
  float s_reg[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = *reinterpret_cast<const float4*>(S_head + (v_base + j) * D + d_base);
    s_reg[j][0] = s4.x; s_reg[j][1] = s4.y; s_reg[j][2] = s4.z; s_reg[j][3] = s4.w;
  }

  // Q/K conv1d filter state (1 channel per thread for all 512 threads)
  const float* src_qk;
  int stride_qk, col_qk, c_qk;
  if (tid < D) {
    src_qk    = q_in;
    stride_qk = dq;
    col_qk    = hi * D + tid;
    c_qk      = col_qk;
  } else {
    int rk    = (tid - D) >> 7;  // 0..2
    int dc    = tid & 127;
    src_qk    = k_in;
    stride_qk = dk;
    col_qk    = (rk * h + hi) * D + dc;
    c_qk      = dq + col_qk;
  }
  const float wq0 = conv_w[c_qk * 4 + 0];
  const float wq1 = conv_w[c_qk * 4 + 1];
  const float wq2 = conv_w[c_qk * 4 + 2];
  const float wq3 = conv_w[c_qk * 4 + 3];
  float sq0 = conv_state[0 * C + c_qk];
  float sq1 = conv_state[1 * C + c_qk];
  float sq2 = conv_state[2 * C + c_qk];

  // V conv1d filter state (192 channels = waves 0..5)
  float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f;
  int col_v = 0, c_v = 0;
  if (tid < R * V) {
    int rv = tid >> 6;  // 0..2
    int vi = tid & 63;
    col_v  = (rv * h + hi) * V + vi;
    c_v    = dq + dk + col_v;
    wv0 = conv_w[c_v * 4 + 0];
    wv1 = conv_w[c_v * 4 + 1];
    wv2 = conv_w[c_v * 4 + 2];
    wv3 = conv_w[c_v * 4 + 3];
    sv0 = conv_state[0 * C + c_v];
    sv1 = conv_state[1 * C + c_v];
    sv2 = conv_state[2 * C + c_v];
  }

  // Output norm weights for waves 8..15 (g = wave - 8)
  const int g_wave = wave - 8;
  float norm0 = 0.0f, norm1 = 0.0f;
  if (g_wave >= 0) {
    norm0 = ssm_norm[hi * V + lane];
    norm1 = ssm_norm[hi * V + lane + 32];
  }

  const float a_val = ssm_a[hi];
  const float dt_b  = ssm_dt_b[hi];
  const float scale = rsqrtf(static_cast<float>(D));

  __shared__ float sh_qk[TB][4][D];
  __shared__ float sh_v[TB][R][V];
  __shared__ float sh_out[TB][V];
  __shared__ float sh_decay[TB];
  __shared__ float sh_beta[TB][R];

  float raw_qk[TB];
  float raw_v[TB];
  float raw_a = 0.0f, raw_b0 = 0.0f, raw_b1 = 0.0f, raw_b2 = 0.0f;
  float raw_g0 = 0.0f, raw_g1 = 0.0f;

  auto load_tile = [&](int t_start) {
    int tb_l = min(TB, n_tokens - t_start);
#pragma unroll
    for (int u = 0; u < TB; ++u) {
      if (u < tb_l) raw_qk[u] = src_qk[static_cast<size_t>(t_start + u) * stride_qk + col_qk];
    }
    if (tid < R * V) {
#pragma unroll
      for (int u = 0; u < TB; ++u) {
        if (u < tb_l) raw_v[u] = v_in[static_cast<size_t>(t_start + u) * dv + col_v];
      }
    }
    if (wave == 6 && lane < tb_l) {
      int tt = t_start + lane;
      raw_a  = alpha_raw[static_cast<size_t>(tt) * h + hi];
      raw_b0 = beta_raw[static_cast<size_t>(tt) * (h * R) + 0 * h + hi];
      raw_b1 = beta_raw[static_cast<size_t>(tt) * (h * R) + 1 * h + hi];
      raw_b2 = beta_raw[static_cast<size_t>(tt) * (h * R) + 2 * h + hi];
    } else if (g_wave >= 0 && g_wave < tb_l) {
      size_t gbase = (static_cast<size_t>(t_start + g_wave) * h + hi) * V;
      raw_g0 = gate[gbase + lane];
      raw_g1 = gate[gbase + lane + 32];
    }
  };

  load_tile(0);

#pragma unroll 1
  for (int t0 = 0; t0 < n_tokens; t0 += TB) {
    const int tb = min(TB, n_tokens - t0);

    // Step A: Conv1d + SiLU -> LDS, alpha/beta -> LDS, gate SiLU -> regs
    const int qk_slot = tid >> 7;
    const int qk_d    = tid & 127;
#pragma nounroll
    for (int u = 0; u < tb; ++u) {
      float x = raw_qk[u];
      float y = wq0 * sq0 + wq1 * sq1 + wq2 * sq2 + wq3 * x;
      sh_qk[u][qk_slot][qk_d] = d_silu(y);
      sq0 = sq1; sq1 = sq2; sq2 = x;
    }
    if (tid < R * V) {
      const int rv = tid >> 6;
      const int vi = tid & 63;
#pragma nounroll
      for (int u = 0; u < tb; ++u) {
        float x = raw_v[u];
        float y = wv0 * sv0 + wv1 * sv1 + wv2 * sv2 + wv3 * x;
        sh_v[u][rv][vi] = d_silu(y);
        sv0 = sv1; sv1 = sv2; sv2 = x;
      }
    }
    float gate0 = 0.0f, gate1 = 0.0f;
    if (wave == 6 && lane < tb) {
      float g = d_softplus(raw_a + dt_b) * a_val;
      if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
      sh_decay[lane]   = __expf(g);
      sh_beta[lane][0] = 1.0f / (1.0f + __expf(-raw_b0));
      sh_beta[lane][1] = 1.0f / (1.0f + __expf(-raw_b1));
      sh_beta[lane][2] = 1.0f / (1.0f + __expf(-raw_b2));
    } else if (g_wave >= 0 && g_wave < tb) {
      gate0 = d_silu(raw_g0);
      gate1 = d_silu(raw_g1);
    }
    __syncthreads();

    // Step B: Parallel L2-norm of all tb*4 vectors (Q, K0..K2) across all 16 waves (exact k_gdp_step_r3 order)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      int vec = wave + pass * 16;
      int u   = vec >> 2;
      int j   = vec & 3;
      if (u < tb) {
        float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[u][j][d_base]);
        float sq  = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
        *reinterpret_cast<float4*>(&sh_qk[u][j][d_base]) =
            make_float4(q4.x * inv, q4.y * inv, q4.z * inv, q4.w * inv);
      }
    }
    __syncthreads();

    // Overlap next tile's global reads with the LDS-only recurrence!
    if (t0 + TB < n_tokens) load_tile(t0 + TB);

    // Step C: Exact r=3 Householder recurrence across ALL 16 waves (0 ULP diff vs k_gdp_step_r3)
#pragma nounroll
    for (int u = 0; u < tb; ++u) {
      float decay = sh_decay[u];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s_reg[j][0] *= decay; s_reg[j][1] *= decay; s_reg[j][2] *= decay; s_reg[j][3] *= decay;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float4 k4 = *reinterpret_cast<const float4*>(&sh_qk[u][1 + r][d_base]);
        float beta = sh_beta[u][r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float dot = s_reg[j][0] * k4.x + s_reg[j][1] * k4.y + s_reg[j][2] * k4.z + s_reg[j][3] * k4.w;
          dot = warp_reduce_sum32(dot);
          float delta = (sh_v[u][r][v_base + j] - dot) * beta;
          s_reg[j][0] += delta * k4.x;
          s_reg[j][1] += delta * k4.y;
          s_reg[j][2] += delta * k4.z;
          s_reg[j][3] += delta * k4.w;
        }
      }
      float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[u][0][d_base]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float dot = s_reg[j][0] * q4.x + s_reg[j][1] * q4.y + s_reg[j][2] * q4.z + s_reg[j][3] * q4.w;
        dot = warp_reduce_sum32(dot);
        if (lane == 0) sh_out[u][v_base + j] = dot * scale;
      }
    }
    __syncthreads();

    // Step D: Output Gate + Per-Head RMSNorm + optional fused PlanarActQ8 (exact k_gdp_gate_rmsnorm + k_quant_planar_q8)
    if (g_wave >= 0 && g_wave < tb) {
      float x0 = sh_out[g_wave][lane]      * gate0;
      float x1 = sh_out[g_wave][lane + 32] * gate1;
      float ss = warp_reduce_sum32(x0 * x0 + x1 * x1);
      float inv = rsqrtf(ss / static_cast<float>(V) + eps);
      float y0 = x0 * inv * norm0;
      float y1 = x1 * inv * norm1;
      size_t base = (static_cast<size_t>(t0 + g_wave) * h + hi) * V;
      if (out_f32 != nullptr) {
        out_f32[base + lane]      = y0;
        out_f32[base + lane + 32] = y1;
      }
      if (out_pq8_i8 != nullptr) {
        float amax0 = warp_reduce_max32(fabsf(y0));
        float d0    = amax0 / 127.0f;
        float id0   = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
        int   q0    = max(-127, min(127, __float2int_rn(y0 * id0)));
        out_pq8_i8[base + lane] = static_cast<int8_t>(q0);

        float amax1 = warp_reduce_max32(fabsf(y1));
        float d1    = amax1 / 127.0f;
        float id1   = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        int   q1    = max(-127, min(127, __float2int_rn(y1 * id1)));
        out_pq8_i8[base + lane + 32] = static_cast<int8_t>(q1);

        if (lane == 0) {
          size_t sc_base = (static_cast<size_t>(t0 + g_wave) * h + hi) * 2;
          out_pq8_sc[sc_base + 0] = d0;
          out_pq8_sc[sc_base + 1] = d1;
        }
      }
    }
  }

  // Save final conv1d history & recurrent matrix S back to global memory ONCE
  conv_state[0 * C + c_qk] = sq0;
  conv_state[1 * C + c_qk] = sq1;
  conv_state[2 * C + c_qk] = sq2;
  if (tid < R * V) {
    conv_state[0 * C + c_v] = sv0;
    conv_state[1 * C + c_v] = sv1;
    conv_state[2 * C + c_v] = sv2;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = make_float4(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3]);
    *reinterpret_cast<float4*>(S_head + (v_base + j) * D + d_base) = s4;
  }
}

// ---------- Bit-Exact Single-Kernel Fused GDP Decode (n=1..8, Zero-Copy GdpBankMap, TreeFork-ready!) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// Collapses conv1d+SiLU + L2-norm + r=3 recurrence + gate+RMSNorm + PlanarActQ8 into 1 kernel/layer (3.1 KiB LDS)
// and writes rollback snapshots directly into the zero-copy bank (0 B hipMemcpy on commit/rollback!).
__device__ __forceinline__ float* d_gdp_bank_mat(float* live_mat_base, float* snap_mat_base,
                                                 int layer, int n_gdp_layers, size_t mat_elems, int idx) {
  if (idx == kGdpWindowRows) {
    return live_mat_base + static_cast<size_t>(layer) * mat_elems;
  }
  return snap_mat_base + (static_cast<size_t>(idx) * n_gdp_layers + layer) * mat_elems;
}

__device__ __forceinline__ float* d_gdp_bank_hist(float* live_conv_base, float* snap_conv_base,
                                                  int layer, int n_gdp_layers, int C, int idx) {
  if (idx >= kGdpWindowRows + 2) {
    return live_conv_base + (static_cast<size_t>(layer) * 3 + (idx - (kGdpWindowRows + 2))) * C;
  }
  return snap_conv_base + (static_cast<size_t>(idx) * n_gdp_layers + layer) * C;
}

template <bool SNAPSHOTS, bool TREE>
__global__ void __launch_bounds__(512)
k_gdp_fused_decode(const float* __restrict__ q_in,
                   const float* __restrict__ k_in,
                   const float* __restrict__ v_in,
                   const float* __restrict__ gate,
                   const float* __restrict__ alpha_raw,
                   const float* __restrict__ beta_raw,
                   const float* __restrict__ conv_w,
                   const float* __restrict__ ssm_a,
                   const float* __restrict__ ssm_dt_b,
                   const float* __restrict__ ssm_norm,
                   float decay_min, float eps,
                   float* __restrict__ live_conv_base,
                   float* __restrict__ live_mat_base,
                   float* __restrict__ snap_conv_base,
                   float* __restrict__ snap_mat_base,
                   int gdp_layer, int n_gdp_layers,
                   GdpBankMap map, TreeFork fork,
                   float* __restrict__ out_f32,
                   int8_t* __restrict__ out_pq8_i8,
                   float* __restrict__ out_pq8_sc,
                   int n_tokens, int h) {
  constexpr int D = 128;
  constexpr int V = 64;
  constexpr int R = 3;

  const int hi     = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;       // 0..511
  const int wave   = tid >> 5;          // 0..15
  const int lane   = tid & 31;          // 0..31
  const int v_base = wave * 4;          // 0..60
  const int d_base = lane * 4;          // 0..124

  const int dq = h * D;
  const int dk = h * R * D;
  const int dv = h * R * V;
  const int C  = dq + dk + dv;
  const size_t mat_elems = static_cast<size_t>(h) * V * D;
  const size_t head_mat_off = static_cast<size_t>(hi) * V * D;

  // Load initial S[64, 128] from mapped live matrix slot
  const float* init_mat = d_gdp_bank_mat(live_mat_base, snap_mat_base, gdp_layer, n_gdp_layers, mat_elems, map.live_mat) + head_mat_off;
  float s_reg[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = *reinterpret_cast<const float4*>(init_mat + (v_base + j) * D + d_base);
    s_reg[j][0] = s4.x; s_reg[j][1] = s4.y; s_reg[j][2] = s4.z; s_reg[j][3] = s4.w;
  }

  // Q/K conv1d filter state (1 channel per thread for all 512 threads)
  const float* src_qk;
  int stride_qk, col_qk, c_qk;
  if (tid < D) {
    src_qk    = q_in;
    stride_qk = dq;
    col_qk    = hi * D + tid;
    c_qk      = col_qk;
  } else {
    int rk    = (tid - D) >> 7;
    int dc    = tid & 127;
    src_qk    = k_in;
    stride_qk = dk;
    col_qk    = (rk * h + hi) * D + dc;
    c_qk      = dq + col_qk;
  }
  const float wq0 = conv_w[c_qk * 4 + 0];
  const float wq1 = conv_w[c_qk * 4 + 1];
  const float wq2 = conv_w[c_qk * 4 + 2];
  const float wq3 = conv_w[c_qk * 4 + 3];
  const float* lh0 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[0]);
  const float* lh1 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[1]);
  const float* lh2 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[2]);
  float sq0 = lh0[c_qk];
  float sq1 = lh1[c_qk];
  float sq2 = lh2[c_qk];

  // V conv1d filter state (192 channels = waves 0..5)
  float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f;
  int col_v = 0, c_v = 0;
  if (tid < R * V) {
    int rv = tid >> 6;
    int vi = tid & 63;
    col_v  = (rv * h + hi) * V + vi;
    c_v    = dq + dk + col_v;
    wv0 = conv_w[c_v * 4 + 0];
    wv1 = conv_w[c_v * 4 + 1];
    wv2 = conv_w[c_v * 4 + 2];
    wv3 = conv_w[c_v * 4 + 3];
    sv0 = lh0[c_v];
    sv1 = lh1[c_v];
    sv2 = lh2[c_v];
  }

  float norm0 = 0.0f, norm1 = 0.0f;
  if (wave == 7) {
    norm0 = ssm_norm[hi * V + lane];
    norm1 = ssm_norm[hi * V + lane + 32];
  }

  const float a_val = ssm_a[hi];
  const float dt_b  = ssm_dt_b[hi];
  const float scale = rsqrtf(static_cast<float>(D));
  const int qk_slot = tid >> 7;
  const int qk_d    = tid & 127;

  alignas(16) __shared__ float sh_qk[4][D];
  alignas(16) __shared__ float sh_v[R][V];
  alignas(16) __shared__ float sh_out[V];
  __shared__ float sh_decay;
  __shared__ float sh_beta[R];

  for (int t = 0; t < n_tokens; ++t) {
    // Tree branch reload: when parent != t - 1, reload S and conv history from parent's snapshot slot!
    if constexpr (TREE) {
      const int parent = fork.Parent(t);
      if (t > 0 && parent != t - 1) {
        const float* src_mat = d_gdp_bank_mat(live_mat_base, snap_mat_base, gdp_layer, n_gdp_layers,
                                              mat_elems, map.PhysMat(parent)) + head_mat_off;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 s4 = *reinterpret_cast<const float4*>(src_mat + (v_base + j) * D + d_base);
          s_reg[j][0] = s4.x; s_reg[j][1] = s4.y; s_reg[j][2] = s4.z; s_reg[j][3] = s4.w;
        }
        int s0 = 0, s1 = 1, s2 = 2;
        fork.HistorySlots(parent, s0, s1, s2);
        const float* ph0 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[s0]);
        const float* ph1 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[s1]);
        const float* ph2 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[s2]);
        sq0 = ph0[c_qk]; sq1 = ph1[c_qk]; sq2 = ph2[c_qk];
        if (tid < R * V) {
          sv0 = ph0[c_v]; sv1 = ph1[c_v]; sv2 = ph2[c_v];
        }
      }
    }

    // Step A: Conv1d + SiLU -> LDS, snapshot conv history, decay/beta -> LDS, gate SiLU -> regs
    {
      float x = src_qk[static_cast<size_t>(t) * stride_qk + col_qk];
      float y = wq0 * sq0 + wq1 * sq1 + wq2 * sq2 + wq3 * x;
      sh_qk[qk_slot][qk_d] = d_silu(y);
      sq0 = sq1; sq1 = sq2; sq2 = x;
      if constexpr (SNAPSHOTS) {
        if (t == 0) {
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[0])[c_qk] = sq0;
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[1])[c_qk] = sq1;
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[2])[c_qk] = sq2;
        } else {
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[t + 2])[c_qk] = sq2;
        }
      }
    }
    if (tid < R * V) {
      const int rv = tid >> 6;
      const int vi = tid & 63;
      float x = v_in[static_cast<size_t>(t) * dv + col_v];
      float y = wv0 * sv0 + wv1 * sv1 + wv2 * sv2 + wv3 * x;
      sh_v[rv][vi] = d_silu(y);
      sv0 = sv1; sv1 = sv2; sv2 = x;
      if constexpr (SNAPSHOTS) {
        if (t == 0) {
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[0])[c_v] = sv0;
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[1])[c_v] = sv1;
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[2])[c_v] = sv2;
        } else {
          d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.snap_hist[t + 2])[c_v] = sv2;
        }
      }
    }
    if (wave == 6 && lane == 0) {
      float raw_a  = alpha_raw[static_cast<size_t>(t) * h + hi];
      float g = d_softplus(raw_a + dt_b) * a_val;
      if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
      sh_decay   = __expf(g);
      sh_beta[0] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(t) * (h * R) + 0 * h + hi]));
      sh_beta[1] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(t) * (h * R) + 1 * h + hi]));
      sh_beta[2] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(t) * (h * R) + 2 * h + hi]));
    }
    float gate0 = 0.0f, gate1 = 0.0f;
    if (wave == 7) {
      size_t gbase = (static_cast<size_t>(t) * h + hi) * V;
      gate0 = d_silu(gate[gbase + lane]);
      gate1 = d_silu(gate[gbase + lane + 32]);
    }
    d_local_sync();

    // Step B: Parallel L2-norm of Q, K0, K1, K2 across waves 0..3 (exact k_gdp_step_r3 order)
    if (wave < 4) {
      float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[wave][d_base]);
      float sq  = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
      float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
      *reinterpret_cast<float4*>(&sh_qk[wave][d_base]) =
          make_float4(q4.x * inv, q4.y * inv, q4.z * inv, q4.w * inv);
    }
    d_local_sync();

    // Step C: Exact r=3 Householder recurrence across all 16 waves
    const float decay = sh_decay;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s_reg[j][0] *= decay; s_reg[j][1] *= decay; s_reg[j][2] *= decay; s_reg[j][3] *= decay;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float4 k4 = *reinterpret_cast<const float4*>(&sh_qk[1 + r][d_base]);
      float beta = sh_beta[r];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float dot = s_reg[j][0] * k4.x + s_reg[j][1] * k4.y + s_reg[j][2] * k4.z + s_reg[j][3] * k4.w;
        dot = warp_reduce_sum32(dot);
        float delta = (sh_v[r][v_base + j] - dot) * beta;
        s_reg[j][0] += delta * k4.x;
        s_reg[j][1] += delta * k4.y;
        s_reg[j][2] += delta * k4.z;
        s_reg[j][3] += delta * k4.w;
      }
    }
    {
      float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[0][d_base]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float dot = s_reg[j][0] * q4.x + s_reg[j][1] * q4.y + s_reg[j][2] * q4.z + s_reg[j][3] * q4.w;
        dot = warp_reduce_sum32(dot);
        if (lane == 0) sh_out[v_base + j] = dot * scale;
      }
    }
    // Store recurrent matrix snapshot (keep normal cached store so winning slot stays warm in 32 MiB Infinity Cache!)
    if (SNAPSHOTS || t + 1 == n_tokens) {
      int dst_idx = SNAPSHOTS ? map.PhysMat(t) : static_cast<int>(map.live_mat);
      float* dst_mat = d_gdp_bank_mat(live_mat_base, snap_mat_base, gdp_layer, n_gdp_layers,
                                      mat_elems, dst_idx) + head_mat_off;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float4*>(dst_mat + (v_base + j) * D + d_base) =
            make_float4(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3]);
      }
    }
    d_local_sync();

    // Step D: Output Gate + Per-Head RMSNorm + direct fused PlanarActQ8 for l.wo
    if (wave == 7) {
      float x0 = sh_out[lane]      * gate0;
      float x1 = sh_out[lane + 32] * gate1;
      float ss = warp_reduce_sum32(x0 * x0 + x1 * x1);
      float inv = rsqrtf(ss / static_cast<float>(V) + eps);
      float y0 = x0 * inv * norm0;
      float y1 = x1 * inv * norm1;
      size_t base = (static_cast<size_t>(t) * h + hi) * V;
      if (out_f32 != nullptr) {
        out_f32[base + lane]      = y0;
        out_f32[base + lane + 32] = y1;
      }
      if (out_pq8_i8 != nullptr) {
        float amax0 = warp_reduce_max32(fabsf(y0));
        float d0    = amax0 / 127.0f;
        float id0   = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
        int   q0    = max(-127, min(127, __float2int_rn(y0 * id0)));
        out_pq8_i8[base + lane] = static_cast<int8_t>(q0);

        float amax1 = warp_reduce_max32(fabsf(y1));
        float d1    = amax1 / 127.0f;
        float id1   = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        int   q1    = max(-127, min(127, __float2int_rn(y1 * id1)));
        out_pq8_i8[base + lane + 32] = static_cast<int8_t>(q1);

        if (lane == 0) {
          size_t sc_base = (static_cast<size_t>(t) * h + hi) * 2;
          out_pq8_sc[sc_base + 0] = d0;
          out_pq8_sc[sc_base + 1] = d1;
        }
      }
    }
  }

  if constexpr (!SNAPSHOTS) {
    float* dh0 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[0]);
    float* dh1 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[1]);
    float* dh2 = d_gdp_bank_hist(live_conv_base, snap_conv_base, gdp_layer, n_gdp_layers, C, map.live_hist[2]);
    dh0[c_qk] = sq0; dh1[c_qk] = sq1; dh2[c_qk] = sq2;
    if (tid < R * V) {
      dh0[c_v] = sv0; dh1[c_v] = sv1; dh2[c_v] = sv2;
    }
  }
}

// Batched multi-slot Fused GDP Decode (grid = dim3(h, count), 0-ULP bit-exact vs serial n_tokens=1 loop!)
__global__ void __launch_bounds__(512)
k_gdp_fused_decode_batched(const float* __restrict__ q_in,
                           const float* __restrict__ k_in,
                           const float* __restrict__ v_in,
                           const float* __restrict__ gate,
                           const float* __restrict__ alpha_raw,
                           const float* __restrict__ beta_raw,
                           const float* __restrict__ conv_w,
                           const float* __restrict__ ssm_a,
                           const float* __restrict__ ssm_dt_b,
                           const float* __restrict__ ssm_norm,
                           float decay_min, float eps,
                           BatchGdpArgs args, int gdp_layer,
                           float* __restrict__ out_f32,
                           int8_t* __restrict__ out_pq8_i8,
                           float* __restrict__ out_pq8_sc,
                           int h) {
  constexpr int D = 128;
  constexpr int V = 64;
  constexpr int R = 3;

  const int hi     = static_cast<int>(blockIdx.x);
  const int bi     = static_cast<int>(blockIdx.y);
  const int tid    = threadIdx.x;
  const int wave   = tid >> 5;
  const int lane   = tid & 31;
  const int v_base = wave * 4;
  const int d_base = lane * 4;

  const int dq = h * D;
  const int dk = h * R * D;
  const int dv = h * R * V;
  const int C  = dq + dk + dv;
  const size_t mat_elems = static_cast<size_t>(h) * V * D;
  const size_t head_mat_off = static_cast<size_t>(hi) * V * D;

  float* live_conv_base = args.conv_base[bi];
  float* live_mat_base  = args.state_base[bi];
  float* S_head = live_mat_base + static_cast<size_t>(gdp_layer) * mat_elems + head_mat_off;

  float s_reg[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 s4 = *reinterpret_cast<const float4*>(S_head + (v_base + j) * D + d_base);
    s_reg[j][0] = s4.x; s_reg[j][1] = s4.y; s_reg[j][2] = s4.z; s_reg[j][3] = s4.w;
  }

  const float* src_qk;
  int stride_qk, col_qk, c_qk;
  if (tid < D) {
    src_qk    = q_in;
    stride_qk = dq;
    col_qk    = hi * D + tid;
    c_qk      = col_qk;
  } else {
    int rk    = (tid - D) >> 7;
    int dc    = tid & 127;
    src_qk    = k_in;
    stride_qk = dk;
    col_qk    = (rk * h + hi) * D + dc;
    c_qk      = dq + col_qk;
  }
  const float wq0 = conv_w[c_qk * 4 + 0];
  const float wq1 = conv_w[c_qk * 4 + 1];
  const float wq2 = conv_w[c_qk * 4 + 2];
  const float wq3 = conv_w[c_qk * 4 + 3];
  float* lh0 = live_conv_base + (static_cast<size_t>(gdp_layer) * 3 + 0) * C;
  float* lh1 = live_conv_base + (static_cast<size_t>(gdp_layer) * 3 + 1) * C;
  float* lh2 = live_conv_base + (static_cast<size_t>(gdp_layer) * 3 + 2) * C;
  float sq0 = lh0[c_qk];
  float sq1 = lh1[c_qk];
  float sq2 = lh2[c_qk];

  float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f;
  int col_v = 0, c_v = 0;
  if (tid < R * V) {
    int rv = tid >> 6;
    int vi = tid & 63;
    col_v  = (rv * h + hi) * V + vi;
    c_v    = dq + dk + col_v;
    wv0 = conv_w[c_v * 4 + 0];
    wv1 = conv_w[c_v * 4 + 1];
    wv2 = conv_w[c_v * 4 + 2];
    wv3 = conv_w[c_v * 4 + 3];
    sv0 = lh0[c_v];
    sv1 = lh1[c_v];
    sv2 = lh2[c_v];
  }

  float norm0 = 0.0f, norm1 = 0.0f;
  if (wave == 7) {
    norm0 = ssm_norm[hi * V + lane];
    norm1 = ssm_norm[hi * V + lane + 32];
  }

  const float a_val = ssm_a[hi];
  const float dt_b  = ssm_dt_b[hi];
  const float scale = rsqrtf(static_cast<float>(D));
  const int qk_slot = tid >> 7;
  const int qk_d    = tid & 127;

  alignas(16) __shared__ float sh_qk[4][D];
  alignas(16) __shared__ float sh_v[R][V];
  alignas(16) __shared__ float sh_out[V];
  __shared__ float sh_decay;
  __shared__ float sh_beta[R];

  {
    float x = src_qk[static_cast<size_t>(bi) * stride_qk + col_qk];
    float y = wq0 * sq0 + wq1 * sq1 + wq2 * sq2 + wq3 * x;
    sh_qk[qk_slot][qk_d] = d_silu(y);
    sq0 = sq1; sq1 = sq2; sq2 = x;
  }
  if (tid < R * V) {
    const int rv = tid >> 6;
    const int vi = tid & 63;
    float x = v_in[static_cast<size_t>(bi) * dv + col_v];
    float y = wv0 * sv0 + wv1 * sv1 + wv2 * sv2 + wv3 * x;
    sh_v[rv][vi] = d_silu(y);
    sv0 = sv1; sv1 = sv2; sv2 = x;
  }
  if (wave == 6 && lane == 0) {
    float raw_a = alpha_raw[static_cast<size_t>(bi) * h + hi];
    float g = d_softplus(raw_a + dt_b) * a_val;
    if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
    sh_decay   = __expf(g);
    sh_beta[0] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(bi) * (h * R) + 0 * h + hi]));
    sh_beta[1] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(bi) * (h * R) + 1 * h + hi]));
    sh_beta[2] = 1.0f / (1.0f + __expf(-beta_raw[static_cast<size_t>(bi) * (h * R) + 2 * h + hi]));
  }
  float gate0 = 0.0f, gate1 = 0.0f;
  if (wave == 7) {
    size_t gbase = (static_cast<size_t>(bi) * h + hi) * V;
    gate0 = d_silu(gate[gbase + lane]);
    gate1 = d_silu(gate[gbase + lane + 32]);
  }
  d_local_sync();

  if (wave < 4) {
    float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[wave][d_base]);
    float sq  = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
    float inv = rsqrtf(warp_reduce_sum32(sq) + 1e-6f);
    *reinterpret_cast<float4*>(&sh_qk[wave][d_base]) =
        make_float4(q4.x * inv, q4.y * inv, q4.z * inv, q4.w * inv);
  }
  d_local_sync();

  const float decay = sh_decay;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    s_reg[j][0] *= decay; s_reg[j][1] *= decay; s_reg[j][2] *= decay; s_reg[j][3] *= decay;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float4 k4 = *reinterpret_cast<const float4*>(&sh_qk[1 + r][d_base]);
    float beta = sh_beta[r];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float dot = s_reg[j][0] * k4.x + s_reg[j][1] * k4.y + s_reg[j][2] * k4.z + s_reg[j][3] * k4.w;
      dot = warp_reduce_sum32(dot);
      float delta = (sh_v[r][v_base + j] - dot) * beta;
      s_reg[j][0] += delta * k4.x;
      s_reg[j][1] += delta * k4.y;
      s_reg[j][2] += delta * k4.z;
      s_reg[j][3] += delta * k4.w;
    }
  }
  {
    float4 q4 = *reinterpret_cast<const float4*>(&sh_qk[0][d_base]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float dot = s_reg[j][0] * q4.x + s_reg[j][1] * q4.y + s_reg[j][2] * q4.z + s_reg[j][3] * q4.w;
      dot = warp_reduce_sum32(dot);
      if (lane == 0) sh_out[v_base + j] = dot * scale;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    *reinterpret_cast<float4*>(S_head + (v_base + j) * D + d_base) =
        make_float4(s_reg[j][0], s_reg[j][1], s_reg[j][2], s_reg[j][3]);
  }
  d_local_sync();

  if (wave == 7) {
    float x0 = sh_out[lane]      * gate0;
    float x1 = sh_out[lane + 32] * gate1;
    float ss = warp_reduce_sum32(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss / static_cast<float>(V) + eps);
    float y0 = x0 * inv * norm0;
    float y1 = x1 * inv * norm1;
    size_t base = (static_cast<size_t>(bi) * h + hi) * V;
    if (out_f32 != nullptr) {
      out_f32[base + lane]      = y0;
      out_f32[base + lane + 32] = y1;
    }
    if (out_pq8_i8 != nullptr) {
      float amax0 = warp_reduce_max32(fabsf(y0));
      float d0    = amax0 / 127.0f;
      float id0   = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
      int   q0    = max(-127, min(127, __float2int_rn(y0 * id0)));
      out_pq8_i8[base + lane] = static_cast<int8_t>(q0);

      float amax1 = warp_reduce_max32(fabsf(y1));
      float d1    = amax1 / 127.0f;
      float id1   = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
      int   q1    = max(-127, min(127, __float2int_rn(y1 * id1)));
      out_pq8_i8[base + lane + 32] = static_cast<int8_t>(q1);

      if (lane == 0) {
        size_t sc_base = (static_cast<size_t>(bi) * h + hi) * 2;
        out_pq8_sc[sc_base + 0] = d0;
        out_pq8_sc[sc_base + 1] = d1;
      }
    }
  }

  lh0[c_qk] = sq0; lh1[c_qk] = sq1; lh2[c_qk] = sq2;
  if (tid < R * V) {
    lh0[c_v] = sv0; lh1[c_v] = sv1; lh2[c_v] = sv2;
  }
}

__global__ void __launch_bounds__(256)
k_gdp_canonicalize_conv(float* __restrict__ live_conv_base,
                        const float* __restrict__ snap_conv_base,
                        int n_gdp_layers, int C, GdpBankMap map) {
  int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  int layer = static_cast<int>(blockIdx.y);
  if (c >= C || layer >= n_gdp_layers) return;
  auto src_ptr = [&](int idx) -> const float* {
    if (idx >= kGdpWindowRows + 2) {
      return live_conv_base + (static_cast<size_t>(layer) * 3 + (idx - (kGdpWindowRows + 2))) * C;
    }
    return snap_conv_base + (static_cast<size_t>(idx) * n_gdp_layers + layer) * C;
  };
  float v0 = src_ptr(map.live_hist[0])[c];
  float v1 = src_ptr(map.live_hist[1])[c];
  float v2 = src_ptr(map.live_hist[2])[c];
  float* dst = live_conv_base + static_cast<size_t>(layer) * 3 * C;
  dst[0 * C + c] = v0;
  dst[1 * C + c] = v1;
  dst[2 * C + c] = v2;
}

// ---------- GDP Output Gate + Per-Head RMSNorm * ssm_norm ----------
__global__ void k_gdp_gate_rmsnorm(const float* __restrict__ gdp_out,
                                   const float* __restrict__ gate,
                                   const float* __restrict__ ssm_norm,
                                   float* __restrict__ out,
                                   int h, int v, float eps) {
  // 1 wave32 per (token, head), v=64 -> 2 elements per lane
  int hi = blockIdx.x;
  int t  = blockIdx.y;
  int lane = threadIdx.x;  // 0..31
  int base = (t * h + hi) * v;
  int wbase = hi * v;
  float x0 = gdp_out[base + lane]      * d_silu(gate[base + lane]);
  float x1 = gdp_out[base + lane + 32] * d_silu(gate[base + lane + 32]);
  float ss = warp_reduce_sum32(x0 * x0 + x1 * x1);
  float inv = rsqrtf(ss / static_cast<float>(v) + eps);
  out[base + lane]      = x0 * inv * ssm_norm[wbase + lane];
  out[base + lane + 32] = x1 * inv * ssm_norm[wbase + lane + 32];
}

__device__ __forceinline__ int kv_phys_pos(const int32_t* __restrict__ page_table, int logical_pos) {
  return (page_table != nullptr)
      ? ((page_table[logical_pos >> kKvPageShift] << kKvPageShift) | (logical_pos & kKvPageMask))
      : logical_pos;
}

// ---------- KV + Indexer Cache Append ----------
__global__ void k_kv_append(const float* __restrict__ k_in, const float* __restrict__ v_in,
                            const float* __restrict__ idx_k_in,
                            uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                            uint16_t* __restrict__ idx_k_cache,
                            int n_tokens, int pos_start, int head_dim, int idx_dim,
                            const int32_t* __restrict__ page_table) {
  int t = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int pos = kv_phys_pos(page_table, pos_start + t);
  if (j < head_dim) {
    k_cache[static_cast<size_t>(pos) * head_dim + j] = d_f32_to_f16(k_in[static_cast<size_t>(t) * head_dim + j]);
    v_cache[static_cast<size_t>(pos) * head_dim + j] = d_f32_to_f16(v_in[static_cast<size_t>(t) * head_dim + j]);
  }
  if (j < idx_dim) {
    idx_k_cache[static_cast<size_t>(pos) * idx_dim + j] = d_f32_to_f16(idx_k_in[static_cast<size_t>(t) * idx_dim + j]);
  }
}

__global__ void k_kv_append_batched(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                    const float* __restrict__ idx_k_in,
                                    uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                    uint16_t* __restrict__ idx_k_cache,
                                    BatchKvArgs args, int head_dim, int idx_dim) {
  int bi = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int pos = kv_phys_pos(args.page_table[bi], args.pos[bi]);
  if (j < head_dim) {
    k_cache[static_cast<size_t>(pos) * head_dim + j] = d_f32_to_f16(k_in[static_cast<size_t>(bi) * head_dim + j]);
    v_cache[static_cast<size_t>(pos) * head_dim + j] = d_f32_to_f16(v_in[static_cast<size_t>(bi) * head_dim + j]);
  }
  if (j < idx_dim) {
    idx_k_cache[static_cast<size_t>(pos) * idx_dim + j] = d_f32_to_f16(idx_k_in[static_cast<size_t>(bi) * idx_dim + j]);
  }
}

__global__ void __launch_bounds__(256)
k_kv_copy_row(uint16_t* __restrict__ k_cache,
              uint16_t* __restrict__ v_cache,
              uint16_t* __restrict__ idx_k_cache,
              int dst_pos, int src_pos, int head_dim, int idx_dim,
              const int32_t* __restrict__ page_table) {
  int j = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  int dp = kv_phys_pos(page_table, dst_pos);
  int sp = kv_phys_pos(page_table, src_pos);
  if (j < head_dim) {
    k_cache[static_cast<size_t>(dp) * head_dim + j] = k_cache[static_cast<size_t>(sp) * head_dim + j];
    v_cache[static_cast<size_t>(dp) * head_dim + j] = v_cache[static_cast<size_t>(sp) * head_dim + j];
  }
  if (j < idx_dim) {
    idx_k_cache[static_cast<size_t>(dp) * idx_dim + j] = idx_k_cache[static_cast<size_t>(sp) * idx_dim + j];
  }
}

// ---------- Vectorized Wave32-per-Key DSA Lightning Indexer (idx_dim=128, n_heads=4) ----------
// 1 wave32 per key ik, 4 waves (4 keys) per workgroup -> 100% coalesced 64-bit K loads, shared across all 4 Q heads!
__global__ void __launch_bounds__(128)
k_lightning_indexer_w32(const float* __restrict__ idx_q,
                        const uint16_t* __restrict__ idx_k_cache,
                        const float* __restrict__ idx_w,
                        float* __restrict__ scores,
                        int pos_start, int n_kv, int n_heads, int idx_dim, float w_scale) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int ik = blockIdx.x * 4 + wave;
  int t  = blockIdx.y;
  if (ik >= n_kv) return;
  int q_pos = pos_start + t;
  if (ik > q_pos) {
    if (lane == 0) scores[static_cast<size_t>(t) * n_kv + ik] = -INFINITY;
    return;
  }

  // idx_dim = 128 -> each lane owns 4 contiguous elements [lane*4 .. lane*4+3]
  const uint2 k4u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(ik) * idx_dim)[lane];
  float k0 = d_f16_to_f32(k4u.x & 0xFFFFu);
  float k1 = d_f16_to_f32(k4u.x >> 16);
  float k2 = d_f16_to_f32(k4u.y & 0xFFFFu);
  float k3 = d_f16_to_f32(k4u.y >> 16);

  const float* q_tok = idx_q + static_cast<size_t>(t) * n_heads * idx_dim;
  const float* w_tok = idx_w + static_cast<size_t>(t) * n_heads;

  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float4 q4 = reinterpret_cast<const float4*>(q_tok + h * idx_dim)[lane];
    float dot = warp_reduce_sum32(q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3);
    if (dot > 0.0f) total += dot * (w_tok[h] * w_scale);
  }
  if (lane == 0) scores[static_cast<size_t>(t) * n_kv + ik] = total;
}

// Slice variant for blockwise streaming DSA indexer: scores keys [k_beg .. k_beg + k_len - 1] into scores[t, 0..k_len-1]
__global__ void __launch_bounds__(128)
k_lightning_indexer_w32_slice(const float* __restrict__ idx_q,
                              const uint16_t* __restrict__ idx_k_cache,
                              const float* __restrict__ idx_w,
                              float* __restrict__ scores,
                              int pos_start, int k_beg, int k_len, int n_heads, int idx_dim, float w_scale,
                              const int32_t* __restrict__ page_table) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int kl = blockIdx.x * 4 + wave;
  int t  = blockIdx.y;
  if (kl >= k_len) return;
  int ik = k_beg + kl;
  int q_pos = pos_start + t;
  if (ik > q_pos) {
    if (lane == 0) scores[static_cast<size_t>(t) * k_len + kl] = -INFINITY;
    return;
  }

  int phys_ik = kv_phys_pos(page_table, ik);
  const uint2 k4u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(phys_ik) * idx_dim)[lane];
  float k0 = d_f16_to_f32(k4u.x & 0xFFFFu);
  float k1 = d_f16_to_f32(k4u.x >> 16);
  float k2 = d_f16_to_f32(k4u.y & 0xFFFFu);
  float k3 = d_f16_to_f32(k4u.y >> 16);

  const float* q_tok = idx_q + static_cast<size_t>(t) * n_heads * idx_dim;
  const float* w_tok = idx_w + static_cast<size_t>(t) * n_heads;

  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float4 q4 = reinterpret_cast<const float4*>(q_tok + h * idx_dim)[lane];
    float dot = warp_reduce_sum32(q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3);
    if (dot > 0.0f) total += dot * (w_tok[h] * w_scale);
  }
  if (lane == 0) scores[static_cast<size_t>(t) * k_len + kl] = total;
}

// Multi-token Wave32-per-Key DSA Lightning Indexer (NT=1..8): loads idx_k_cache ONCE across all NT tokens,
// caches Q in bank-conflict-free LDS (NT>=2, 64 keys/WG) + coalesced score stores, and applies exact
// TreeFork ancestor masking! (100% 0-ULP bit-exact vs k_lightning_indexer_w32_slice)
template <int NT>
__global__ void __launch_bounds__(128)
k_lightning_indexer_w32_slice_mc(const float* __restrict__ idx_q,
                                 const uint16_t* __restrict__ idx_k_cache,
                                 const float* __restrict__ idx_w,
                                 float* __restrict__ scores,
                                 int pos_start, int k_beg, int k_len,
                                 int n_heads, int idx_dim, float w_scale,
                                 TreeFork fork,
                                 const int32_t* __restrict__ page_table) {
  int tid  = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;

  if constexpr (NT == 1) {
    int kl = static_cast<int>(blockIdx.x) * 4 + wave;
    if (kl >= k_len) return;
    int ik = k_beg + kl;
    if (ik > pos_start) {
      if (lane == 0) scores[kl] = -INFINITY;
      return;
    }
    int phys_ik = kv_phys_pos(page_table, ik);
    const uint2 k4u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(phys_ik) * idx_dim)[lane];
    float k0 = d_f16_to_f32(k4u.x & 0xFFFFu);
    float k1 = d_f16_to_f32(k4u.x >> 16);
    float k2 = d_f16_to_f32(k4u.y & 0xFFFFu);
    float k3 = d_f16_to_f32(k4u.y >> 16);
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float4 q4 = reinterpret_cast<const float4*>(idx_q + h * idx_dim)[lane];
      float dot = warp_reduce_sum32(q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3);
      if (dot > 0.0f) total += dot * (idx_w[h] * w_scale);
    }
    if (lane == 0) scores[kl] = total;
    return;
  }

  // NT = 2..8: 64 keys/WG (16 keys/wave), zero-bank-conflict LDS Q cache + coalesced global score writes!
  __shared__ float sh_q[NT][4][4][32];
  __shared__ float sh_w[NT][4];
  __shared__ float sh_out[NT][64];

  // Cooperative load of all NT x 4 heads x 128 floats into transposed bank-conflict-free LDS
  for (int th = wave; th < NT * 4; th += 4) {
    int t = th >> 2;
    int h = th & 3;
    float4 q4 = reinterpret_cast<const float4*>(idx_q + (static_cast<size_t>(t) * 4 + h) * 128)[lane];
    sh_q[t][h][0][lane] = q4.x;
    sh_q[t][h][1][lane] = q4.y;
    sh_q[t][h][2][lane] = q4.z;
    sh_q[t][h][3][lane] = q4.w;
    if (lane == 0) {
      sh_w[t][h] = idx_w[static_cast<size_t>(t) * 4 + h] * w_scale;
    }
  }
  d_local_sync();

  const int kl_base = static_cast<int>(blockIdx.x) * 64;
  for (int j = 0; j < 16; ++j) {
    int kl_loc = j * 4 + wave;
    int kl     = kl_base + kl_loc;
    if (kl >= k_len) break;
    int ik = k_beg + kl;

    if (ik > pos_start + (NT - 1)) {
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) sh_out[t][kl_loc] = -INFINITY;
      }
      continue;
    }

    int phys_ik = kv_phys_pos(page_table, ik);
    const uint2 k4u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(phys_ik) * idx_dim)[lane];
    float k0 = d_f16_to_f32(k4u.x & 0xFFFFu);
    float k1 = d_f16_to_f32(k4u.x >> 16);
    float k2 = d_f16_to_f32(k4u.y & 0xFFFFu);
    float k3 = d_f16_to_f32(k4u.y >> 16);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      int q_pos = pos_start + t;
      if (ik > q_pos || (fork.branched && ik >= pos_start && !fork.IsAncestor(ik - pos_start, t))) {
        if (lane == 0) sh_out[t][kl_loc] = -INFINITY;
        continue;
      }
      float total = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float q0 = sh_q[t][h][0][lane];
        float q1 = sh_q[t][h][1][lane];
        float q2 = sh_q[t][h][2][lane];
        float q3 = sh_q[t][h][3][lane];
        float dot = warp_reduce_sum32(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        if (dot > 0.0f) total += dot * sh_w[t][h];
      }
      if (lane == 0) sh_out[t][kl_loc] = total;
    }
  }
  d_local_sync();

  // Coalesced global stores (64 contiguous floats per query row)
  for (int idx = tid; idx < NT * 64; idx += 128) {
    int t      = idx >> 6;
    int kl_loc = idx & 63;
    int col    = kl_base + kl_loc;
    if (col < k_len) {
      scores[static_cast<size_t>(t) * k_len + col] = sh_out[t][kl_loc];
    }
  }
}

// Multi-slot batched Wave32-per-Key DSA Lightning Indexer (grid = dim3((max_n_kv+3)/4, count)):
// Scores all sparse slots in a single launch with per-slot n_kv and page_table, 0-ULP bit-exact
// vs k_lightning_indexer_w32_slice_mc<1>. Optionally pads [n_kv_b .. max_n_kv-1] with -INFINITY
// when feeding uniform-width k_topk_select_merge_row<true>.
__global__ void __launch_bounds__(128)
k_lightning_indexer_batched(const float* __restrict__ idx_q,
                            const uint16_t* __restrict__ idx_k_cache,
                            const float* __restrict__ idx_w,
                            float* __restrict__ scores,
                            BatchKvArgs args, int top_k,
                            int max_n_kv, int score_stride, bool pad_neg_inf,
                            int n_heads, int idx_dim, float w_scale) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int ik   = static_cast<int>(blockIdx.x) * 4 + wave;
  int bi   = static_cast<int>(blockIdx.y);
  if (ik >= max_n_kv) return;

  int n_kv_b = args.pos[bi] + 1;
  if (n_kv_b <= top_k || ik >= n_kv_b) {
    if (pad_neg_inf && lane == 0) {
      scores[static_cast<size_t>(bi) * score_stride + ik] = -INFINITY;
    }
    return;
  }

  int phys_ik = kv_phys_pos(args.page_table[bi], ik);
  const uint2 k4u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(phys_ik) * idx_dim)[lane];
  float k0 = d_f16_to_f32(k4u.x & 0xFFFFu);
  float k1 = d_f16_to_f32(k4u.x >> 16);
  float k2 = d_f16_to_f32(k4u.y & 0xFFFFu);
  float k3 = d_f16_to_f32(k4u.y >> 16);

  const float* q_tok = idx_q + static_cast<size_t>(bi) * n_heads * idx_dim;
  const float* w_tok = idx_w + static_cast<size_t>(bi) * n_heads;
  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float4 q4 = reinterpret_cast<const float4*>(q_tok + h * idx_dim)[lane];
    float dot = warp_reduce_sum32(q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3);
    if (dot > 0.0f) total += dot * (w_tok[h] * w_scale);
  }
  if (lane == 0) scores[static_cast<size_t>(bi) * score_stride + ik] = total;
}

// ---------- FP16 WMMA DSA Lightning Indexer for Prefill (16 query tokens x 64 keys per block!) ----------
// 4 waves (128 threads): each wave handles 16 query tokens x 16 keys using v_wmma_f32_16x16x16_f16_w32!
__global__ void __launch_bounds__(128)
k_lightning_indexer_wmma(const float* __restrict__ idx_q,
                         const uint16_t* __restrict__ idx_k_cache,
                         const float* __restrict__ idx_w,
                         float* __restrict__ scores,
                         int n_tokens, int pos_start, int n_kv, float w_scale) {
  constexpr int D = 128;
  int tid    = threadIdx.x;
  int wave   = tid >> 5;   // 0..3 (each wave = 16 keys -> 64 keys/block)
  int lane   = tid & 31;
  int lane16 = lane & 15;
  int half   = lane >> 4;

  int k_base = blockIdx.x * 64;
  int t_base = blockIdx.y * 16;

  // Skip completely future blocks (causal!)
  if (k_base > pos_start + min(t_base + 15, n_tokens - 1)) {
    for (int t_loc = wave; t_loc < 16; t_loc += 4) {
      int t = t_base + t_loc;
      if (t < n_tokens) {
        for (int kl = lane; kl < 64; kl += 32) {
          int ik = k_base + kl;
          if (ik < n_kv) scores[static_cast<size_t>(t) * n_kv + ik] = -INFINITY;
        }
      }
    }
    return;
  }

  // Load K[64][128] FP16 into LDS once (16 KB) + Q[4][16][128] FP16 (16 KB) + w[16][4] (256 B)
  __shared__ _Float16 sh_k[64][D + 8];
  __shared__ _Float16 sh_q[4][16][D + 8];
  __shared__ float    sh_w[16][4];

  // Cooperative load K[64][128]: 128 threads x 64 elems each -> 64*128
  for (int idx = tid; idx < 64 * (D / 4); idx += 128) {
    int kl = idx / (D / 4);
    int d4 = (idx % (D / 4)) * 4;
    int ik = k_base + kl;
    if (ik < n_kv) {
      const uint2 u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(ik) * D + d4)[0];
      const _Float16* fp = reinterpret_cast<const _Float16*>(&u);
      sh_k[kl][d4 + 0] = fp[0]; sh_k[kl][d4 + 1] = fp[1];
      sh_k[kl][d4 + 2] = fp[2]; sh_k[kl][d4 + 3] = fp[3];
    } else {
      sh_k[kl][d4 + 0] = (_Float16)0.0f; sh_k[kl][d4 + 1] = (_Float16)0.0f;
      sh_k[kl][d4 + 2] = (_Float16)0.0f; sh_k[kl][d4 + 3] = (_Float16)0.0f;
    }
  }
  // Cooperative load Q[4][16][128]
  for (int idx = tid; idx < 64 * (D / 4); idx += 128) {
    int row = idx / (D / 4);   // 0..63 = t_loc*4 + h
    int d4  = (idx % (D / 4)) * 4;
    int tl  = row >> 2;
    int h   = row & 3;
    int t   = t_base + tl;
    if (t < n_tokens) {
      float4 q4 = reinterpret_cast<const float4*>(idx_q + (static_cast<size_t>(t) * 4 + h) * D + d4)[0];
      sh_q[h][tl][d4 + 0] = (_Float16)q4.x; sh_q[h][tl][d4 + 1] = (_Float16)q4.y;
      sh_q[h][tl][d4 + 2] = (_Float16)q4.z; sh_q[h][tl][d4 + 3] = (_Float16)q4.w;
    } else {
      sh_q[h][tl][d4 + 0] = (_Float16)0.0f; sh_q[h][tl][d4 + 1] = (_Float16)0.0f;
      sh_q[h][tl][d4 + 2] = (_Float16)0.0f; sh_q[h][tl][d4 + 3] = (_Float16)0.0f;
    }
  }
  if (tid < 64) {
    int tl = tid >> 2;
    int h  = tid & 3;
    int t  = t_base + tl;
    sh_w[tl][h] = (t < n_tokens) ? (idx_w[static_cast<size_t>(t) * 4 + h] * w_scale) : 0.0f;
  }
  __syncthreads();

  float total[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int kl_lane = wave * 16 + lane16;

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    f32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d0 = 0; d0 < D; d0 += 16) {
      f16x16_t a_vec, b_vec;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        a_vec[i] = sh_q[h][lane16][d0 + i];
        b_vec[i] = sh_k[kl_lane][d0 + i];
      }
      dot = d_wmma_f16(a_vec, b_vec, dot, half);
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      int tl = d_wmma_row(m, half);
      float v = dot[m];
      if (v > 0.0f) total[m] += v * sh_w[tl][h];
    }
  }

  int ik = k_base + kl_lane;
  if (ik < n_kv) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      int t = t_base + d_wmma_row(m, half);
      if (t < n_tokens) {
        scores[static_cast<size_t>(t) * n_kv + ik] = (ik <= pos_start + t) ? total[m] : -INFINITY;
      }
    }
  }
}

// Slice variant of FP16 WMMA DSA Lightning Indexer: scores keys [k_beg .. k_beg + k_len - 1] into scores[t, 0..k_len-1]
// Q_TILES (1..8): number of consecutive 16-query tiles processed per WG while reusing sh_k[64][D+8] in LDS!
// At Q_TILES=8 (128 queries/WG), idx_k_cache DRAM traffic drops 8x with 0-ULP bit-exact output!
template <int Q_TILES = 1>
__global__ void __launch_bounds__(128)
k_lightning_indexer_wmma_slice(const float* __restrict__ idx_q,
                               const uint16_t* __restrict__ idx_k_cache,
                               const float* __restrict__ idx_w,
                               float* __restrict__ scores,
                               int n_tokens, int pos_start, int k_beg, int k_len, float w_scale,
                               const int32_t* __restrict__ page_table) {
  constexpr int D = 128;
  int tid    = threadIdx.x;
  int wave   = tid >> 5;
  int lane   = tid & 31;
  int lane16 = lane & 15;
  int half   = lane >> 4;

  int kl_base    = blockIdx.x * 64;
  int k_base     = k_beg + kl_base;
  int t_grp_base = blockIdx.y * (16 * Q_TILES);
  int t_grp_last = min(t_grp_base + 16 * Q_TILES - 1, n_tokens - 1);

  if (k_base > pos_start + t_grp_last) {
    for (int t_loc = wave; t_loc < 16 * Q_TILES; t_loc += 4) {
      int t = t_grp_base + t_loc;
      if (t < n_tokens) {
        for (int kl = lane; kl < 64; kl += 32) {
          int col = kl_base + kl;
          if (col < k_len) scores[static_cast<size_t>(t) * k_len + col] = -INFINITY;
        }
      }
    }
    return;
  }

  __shared__ _Float16 sh_k[64][D + 8];
  __shared__ _Float16 sh_q[4][16][D + 8];
  __shared__ float    sh_w[16][4];

  // Load the 64 FP16 indexer keys ONCE and reuse across all Q_TILES x 16 queries!
  for (int idx = tid; idx < 64 * (D / 4); idx += 128) {
    int kl = idx / (D / 4);
    int d4 = (idx % (D / 4)) * 4;
    int col = kl_base + kl;
    if (col < k_len) {
      int ik = kv_phys_pos(page_table, k_beg + col);
      const uint2 u = reinterpret_cast<const uint2*>(idx_k_cache + static_cast<size_t>(ik) * D + d4)[0];
      const _Float16* fp = reinterpret_cast<const _Float16*>(&u);
      sh_k[kl][d4 + 0] = fp[0]; sh_k[kl][d4 + 1] = fp[1];
      sh_k[kl][d4 + 2] = fp[2]; sh_k[kl][d4 + 3] = fp[3];
    } else {
      sh_k[kl][d4 + 0] = (_Float16)0.0f; sh_k[kl][d4 + 1] = (_Float16)0.0f;
      sh_k[kl][d4 + 2] = (_Float16)0.0f; sh_k[kl][d4 + 3] = (_Float16)0.0f;
    }
  }

  int kl_lane = wave * 16 + lane16;
  int col = kl_base + kl_lane;
  int ik  = k_beg + col;

  for (int qs = 0; qs < Q_TILES; ++qs) {
    int t_base = t_grp_base + qs * 16;
    if (t_base >= n_tokens) break;

    if (k_base > pos_start + min(t_base + 15, n_tokens - 1)) {
      for (int t_loc = wave; t_loc < 16; t_loc += 4) {
        int t = t_base + t_loc;
        if (t < n_tokens) {
          for (int kl = lane; kl < 64; kl += 32) {
            int c2 = kl_base + kl;
            if (c2 < k_len) scores[static_cast<size_t>(t) * k_len + c2] = -INFINITY;
          }
        }
      }
      continue;
    }

    if constexpr (Q_TILES > 1) {
      if (qs > 0) __syncthreads();  // ensure prior tile finished reading sh_q/sh_w before overwrite
    }
    for (int idx = tid; idx < 64 * (D / 4); idx += 128) {
      int row = idx / (D / 4);
      int d4  = (idx % (D / 4)) * 4;
      int tl  = row >> 2;
      int h   = row & 3;
      int t   = t_base + tl;
      if (t < n_tokens) {
        float4 q4 = reinterpret_cast<const float4*>(idx_q + (static_cast<size_t>(t) * 4 + h) * D + d4)[0];
        sh_q[h][tl][d4 + 0] = (_Float16)q4.x; sh_q[h][tl][d4 + 1] = (_Float16)q4.y;
        sh_q[h][tl][d4 + 2] = (_Float16)q4.z; sh_q[h][tl][d4 + 3] = (_Float16)q4.w;
      } else {
        sh_q[h][tl][d4 + 0] = (_Float16)0.0f; sh_q[h][tl][d4 + 1] = (_Float16)0.0f;
        sh_q[h][tl][d4 + 2] = (_Float16)0.0f; sh_q[h][tl][d4 + 3] = (_Float16)0.0f;
      }
    }
    if (tid < 64) {
      int tl = tid >> 2;
      int h  = tid & 3;
      int t  = t_base + tl;
      sh_w[tl][h] = (t < n_tokens) ? (idx_w[static_cast<size_t>(t) * 4 + h] * w_scale) : 0.0f;
    }
    __syncthreads();

    float total[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
    for (int h = 0; h < 4; ++h) {
      f32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int d0 = 0; d0 < D; d0 += 16) {
        f16x16_t a_vec, b_vec;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          a_vec[i] = sh_q[h][lane16][d0 + i];
          b_vec[i] = sh_k[kl_lane][d0 + i];
        }
        dot = d_wmma_f16(a_vec, b_vec, dot, half);
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int tl = d_wmma_row(m, half);
        float v = dot[m];
        if (v > 0.0f) total[m] += v * sh_w[tl][h];
      }
    }

    if (col < k_len) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int t = t_base + d_wmma_row(m, half);
        if (t < n_tokens) {
          scores[static_cast<size_t>(t) * k_len + col] = (ik <= pos_start + t) ? total[m] : -INFINITY;
        }
      }
    }
  }
}

__device__ __forceinline__ uint32_t d_float_to_ordered_u32(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;  // canonicalize -0.0f -> +0.0f (immune to -ffast-math!)
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Deterministic, bit-exact Top-K selection per query row (4-pass 8-bit radix threshold + ascending gather).
// Guarantees identical index sets AND identical ascending order across runs and MTP draft depths!
__global__ void __launch_bounds__(256)
k_topk_select_row(const float* __restrict__ scores,
                  int32_t* __restrict__ out_idx,
                  int n_kv, int top_k) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;
  const float* s = scores + static_cast<size_t>(t) * n_kv;
  int32_t* dst = out_idx + static_cast<size_t>(t) * top_k;

  __shared__ uint32_t hist[256];
  __shared__ uint32_t sh_prefix;
  __shared__ uint32_t sh_rem;
  __shared__ uint32_t sh_total_finite;
  __shared__ uint32_t sh_wsum[8];
  __shared__ uint32_t sh_woff[8];
  __shared__ uint32_t sh_written;

  if (tid == 0) {
    sh_prefix = 0u;
    sh_rem = static_cast<uint32_t>(top_k);
    sh_total_finite = 0u;
  }
  __syncthreads();

  // 4-pass 8-bit MSB radix selection -> exact 32-bit sortable key of the top_k-th largest finite score
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
    uint32_t cur_prefix = sh_prefix;
    hist[tid] = 0u;
    __syncthreads();

    for (int i = tid; i < n_kv; i += 256) {
      float v = s[i];
      if (!isfinite(v)) continue;
      uint32_t k = d_float_to_ordered_u32(v);
      if ((k & mask) == cur_prefix) {
        atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      if (pass == 0) {
        uint32_t tot = 0u;
        for (int b = 0; b < 256; ++b) tot += hist[b];
        sh_total_finite = tot;
      }
      if (sh_total_finite > static_cast<uint32_t>(top_k)) {
        uint32_t rem = sh_rem;
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
          uint32_t c = hist[b];
          if (rem > c) {
            rem -= c;
          } else {
            chosen = static_cast<uint32_t>(b);
            break;
          }
        }
        sh_rem = rem;
        sh_prefix = cur_prefix | (chosen << shift);
      }
    }
    __syncthreads();
    if (sh_total_finite <= static_cast<uint32_t>(top_k)) break;
  }

  // Edge case: fewer than or equal to top_k finite keys (e.g. early positions in a prefill chunk)
  if (sh_total_finite <= static_cast<uint32_t>(top_k)) {
    if (tid == 0) sh_written = 0u;
    __syncthreads();
    for (int base = 0; base < n_kv; base += 256) {
      int i = base + tid;
      bool take = (i < n_kv) && isfinite(s[i]);
      uint32_t m = static_cast<uint32_t>(__ballot(take));
      uint32_t lane_off = __popc(m & ((1u << lane) - 1u));
      if (lane == 0) sh_wsum[wave] = __popc(m);
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = sh_written;
        for (int w = 0; w < 8; ++w) {
          sh_woff[w] = acc;
          acc += sh_wsum[w];
        }
        sh_written = acc;
      }
      __syncthreads();
      if (take) {
        uint32_t pos = sh_woff[wave] + lane_off;
        if (pos < static_cast<uint32_t>(top_k)) dst[pos] = i;
      }
      __syncthreads();
    }
    for (int p = static_cast<int>(sh_written) + tid; p < top_k; p += 256) {
      dst[p] = -1;
    }
    return;
  }

  uint32_t thresh = sh_prefix;
  if (tid == 0) sh_written = 0u;
  __syncthreads();

  // Pass 1: deterministically gather all i with key(s[i]) > thresh in ascending index order
  for (int base = 0; base < n_kv; base += 256) {
    int i = base + tid;
    bool take = false;
    if (i < n_kv) {
      float v = s[i];
      if (isfinite(v) && d_float_to_ordered_u32(v) > thresh) take = true;
    }
    uint32_t m = static_cast<uint32_t>(__ballot(take));
    uint32_t lane_off = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) sh_wsum[wave] = __popc(m);
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = sh_written;
      for (int w = 0; w < 8; ++w) {
        sh_woff[w] = acc;
        acc += sh_wsum[w];
      }
      sh_written = acc;
    }
    __syncthreads();
    if (take) {
      uint32_t pos = sh_woff[wave] + lane_off;
      if (pos < static_cast<uint32_t>(top_k)) dst[pos] = i;
    }
    __syncthreads();
  }

  // Pass 2: deterministically gather ties with key(s[i]) == thresh in ascending index order up to top_k
  for (int base = 0; base < n_kv && sh_written < static_cast<uint32_t>(top_k); base += 256) {
    int i = base + tid;
    bool take = false;
    if (i < n_kv) {
      float v = s[i];
      if (isfinite(v) && d_float_to_ordered_u32(v) == thresh) take = true;
    }
    uint32_t m = static_cast<uint32_t>(__ballot(take));
    uint32_t lane_off = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) sh_wsum[wave] = __popc(m);
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = sh_written;
      for (int w = 0; w < 8; ++w) {
        sh_woff[w] = acc;
        acc += sh_wsum[w];
      }
      sh_written = acc;
    }
    __syncthreads();
    if (take) {
      uint32_t pos = sh_woff[wave] + lane_off;
      if (pos < static_cast<uint32_t>(top_k)) dst[pos] = i;
    }
    __syncthreads();
  }
}

// Fast-path when all causal keys in a query tile fit within top_k (pos_start + qt <= top_k)
__global__ void __launch_bounds__(256)
k_topk_fill_all_causal(int32_t* __restrict__ out_ids, int pos_start, int top_k, TreeFork fork) {
  int t = blockIdx.x;
  int q_pos = pos_start + t;
  int32_t* dst = out_ids + static_cast<size_t>(t) * top_k;
  for (int j = threadIdx.x; j < top_k; j += 256) {
    if (!fork.branched) {
      dst[j] = (j <= q_pos) ? j : -1;
    } else if (j < pos_start) {
      dst[j] = j;
    } else {
      int key = fork.Key(t, j - pos_start);
      dst[j] = (key < 0) ? -1 : (pos_start + key);
    }
  }
}

// Streaming Blockwise Top-K Merge: merges running top-K (keep_scores/keep_ids, ascending key_idx < k_beg)
// with new slice new_scores[0..k_len-1] (key_idx = k_beg + j). Uses parallel wave scan + d_local_sync() +
// register-cached ordered keys (1 global pass instead of 5 for n_total <= 8192!), 100% bit-exact!
template <bool CACHED>
__global__ void __launch_bounds__(256)
k_topk_select_merge_row(const float* __restrict__ keep_scores,
                        const int32_t* __restrict__ keep_ids,
                        int n_kept,
                        const float* __restrict__ new_scores,
                        int k_beg, int k_len,
                        float* __restrict__ out_scores,
                        int32_t* __restrict__ out_ids,
                        int top_k) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;

  const float*   ks = (n_kept > 0) ? (keep_scores + static_cast<size_t>(t) * n_kept) : nullptr;
  const int32_t* ki = (n_kept > 0) ? (keep_ids    + static_cast<size_t>(t) * n_kept) : nullptr;
  const float*   ns = new_scores + static_cast<size_t>(t) * k_len;
  float*   dst_s = out_scores ? (out_scores + static_cast<size_t>(t) * top_k) : nullptr;
  int32_t* dst_i = out_ids + static_cast<size_t>(t) * top_k;
  const int n_total = n_kept + k_len;

  constexpr int kHistBins = CACHED ? 256 : 2048;
  __shared__ uint32_t hist[kHistBins];
  __shared__ uint32_t sh_prefix;
  __shared__ uint32_t sh_rem;
  __shared__ uint32_t sh_total_finite;
  __shared__ uint32_t sh_wsum[8];
  __shared__ uint32_t sh_woff[8];
  __shared__ uint32_t sh_eq_wsum[8];
  __shared__ uint32_t sh_eq_woff[8];
  __shared__ uint32_t sh_written;
  __shared__ uint32_t sh_eq_written;

  if (tid == 0) {
    sh_prefix = 0u;
    sh_rem = static_cast<uint32_t>(top_k);
    sh_total_finite = 0u;
  }
  d_local_sync();

  auto load_score = [&](int idx) -> float {
    return (idx < n_kept) ? ks[idx] : ns[idx - n_kept];
  };
  auto load_id = [&](int idx) -> int32_t {
    return (idx < n_kept) ? ki[idx] : (k_beg + (idx - n_kept));
  };

  constexpr int kMaxReg = CACHED ? 32 : 1;
  uint32_t reg_k[kMaxReg];
  if constexpr (CACHED) {
    const int n_u = (n_total + 255) >> 8;
    for (int u = 0; u < n_u; ++u) {
      int i = u * 256 + tid;
      uint32_t k = 0u;
      if (i < n_total) {
        float v = load_score(i);
        if (isfinite(v)) k = d_float_to_ordered_u32(v);
      }
      reg_k[u] = k;
    }
  }

  // Parallel descending prefix scan helper (8 waves, zero WAR race on sh_rem!).
  // CACHED uses 4x 8-bit passes (256 bins); uncached uses 3x 11+11+10-bit passes (2048/1024 bins,
  // saving 1 full global-memory scan and 8x LDS atomic contention at 300K+ prefill!).
  auto select_bin_parallel = [&](int pass, int shift, int nbins, uint32_t cur_prefix, uint32_t cur_rem) {
    const int K = nbins >> 8;  // 1 (256), 4 (1024), or 8 (2048) contiguous descending bins per thread
    uint32_t t_sum = 0u;
    for (int j = 0; j < K; ++j) {
      int b = (nbins - 1) - (tid * K + j);
      t_sum += hist[b];
    }
    uint32_t incl = t_sum;
    uint32_t up;
    up = __shfl_up(incl, 1, 32);  if (lane >= 1)  incl += up;
    up = __shfl_up(incl, 2, 32);  if (lane >= 2)  incl += up;
    up = __shfl_up(incl, 4, 32);  if (lane >= 4)  incl += up;
    up = __shfl_up(incl, 8, 32);  if (lane >= 8)  incl += up;
    up = __shfl_up(incl, 16, 32); if (lane >= 16) incl += up;
    if (lane == 31) sh_wsum[wave] = incl;
    d_local_sync();
    if (tid == 0) {
      uint32_t acc = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sh_woff[w] = acc;
        acc += sh_wsum[w];
      }
      if (pass == 0) sh_total_finite = acc;
    }
    d_local_sync();
    if (sh_total_finite > static_cast<uint32_t>(top_k)) {
      const uint32_t p_incl = sh_woff[wave] + incl;
      const uint32_t p_excl = p_incl - t_sum;
      if (t_sum > 0u && cur_rem > p_excl && cur_rem <= p_incl) {
        uint32_t run = p_excl;
        for (int j = 0; j < K; ++j) {
          uint32_t b = static_cast<uint32_t>((nbins - 1) - (tid * K + j));
          uint32_t c = hist[b];
          uint32_t nxt = run + c;
          if (c > 0u && cur_rem > run && cur_rem <= nxt) {
            sh_rem = cur_rem - run;
            sh_prefix = cur_prefix | (b << shift);
            break;
          }
          run = nxt;
        }
      }
    }
    d_local_sync();
  };

  if constexpr (CACHED) {
    for (int pass = 0; pass < 4; ++pass) {
      int shift = 24 - pass * 8;
      uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
      uint32_t cur_prefix = sh_prefix;
      uint32_t cur_rem = sh_rem;
      hist[tid] = 0u;
      d_local_sync();

      const int n_u = (n_total + 255) >> 8;
      for (int u = 0; u < n_u; ++u) {
        uint32_t k = reg_k[u];
        if (k != 0u && (k & mask) == cur_prefix) {
          atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
        }
      }
      d_local_sync();
      select_bin_parallel(pass, shift, 256, cur_prefix, cur_rem);
      if (sh_total_finite <= static_cast<uint32_t>(top_k)) break;
    }
  } else {
    // 3-pass 11+11+10-bit radix (2048 -> 2048 -> 1024 bins): 1 fewer global scan & 8x fewer LDS atomics!
    constexpr int kShifts[3]      = {21, 10, 0};
    constexpr int kNbins[3]       = {2048, 2048, 1024};
    constexpr uint32_t kBinM[3]   = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr uint32_t kPrefM[3]  = {0u, 0xFFE00000u, 0xFFFFFC00u};
    for (int pass = 0; pass < 3; ++pass) {
      int shift = kShifts[pass];
      int nbins = kNbins[pass];
      uint32_t bmask = kBinM[pass];
      uint32_t mask  = kPrefM[pass];
      uint32_t cur_prefix = sh_prefix;
      uint32_t cur_rem = sh_rem;
      for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
      d_local_sync();

      for (int i = tid; i < n_total; i += 256) {
        float v = load_score(i);
        if (!isfinite(v)) continue;
        uint32_t k = d_float_to_ordered_u32(v);
        if (pass == 0 || (k & mask) == cur_prefix) {
          atomicAdd(&hist[(k >> shift) & bmask], 1u);
        }
      }
      d_local_sync();
      select_bin_parallel(pass, shift, nbins, cur_prefix, cur_rem);
      if (sh_total_finite <= static_cast<uint32_t>(top_k)) break;
    }
  }

  if (sh_total_finite <= static_cast<uint32_t>(top_k)) {
    if (tid == 0) sh_written = 0u;
    d_local_sync();
    for (int base = 0; base < n_total; base += 256) {
      int i = base + tid;
      float v = -INFINITY;
      bool take = false;
      if (i < n_total) {
        if constexpr (CACHED) {
          if (dst_s == nullptr) {
            take = (reg_k[base >> 8] != 0u);
          } else {
            v = load_score(i);
            take = isfinite(v);
          }
        } else {
          v = load_score(i);
          take = isfinite(v);
        }
      }
      uint32_t m = static_cast<uint32_t>(__ballot(take));
      uint32_t lane_off = __popc(m & ((1u << lane) - 1u));
      if (lane == 0) sh_wsum[wave] = __popc(m);
      d_local_sync();
      if (tid == 0) {
        uint32_t acc = sh_written;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sh_woff[w] = acc;
          acc += sh_wsum[w];
        }
        sh_written = acc;
      }
      d_local_sync();
      if (take) {
        uint32_t pos = sh_woff[wave] + lane_off;
        if (pos < static_cast<uint32_t>(top_k)) {
          dst_i[pos] = load_id(i);
          if (dst_s) dst_s[pos] = v;
        }
      }
      d_local_sync();
    }
    for (int p = static_cast<int>(sh_written) + tid; p < top_k; p += 256) {
      dst_i[p] = -1;
      if (dst_s) dst_s[p] = -INFINITY;
    }
    return;
  }

  uint32_t thresh = sh_prefix;
  uint32_t eq_budget = sh_rem;
  if (tid == 0) {
    sh_written = 0u;
    sh_eq_written = 0u;
  }
  d_local_sync();

  for (int base = 0; base < n_total && sh_written < static_cast<uint32_t>(top_k); base += 256) {
    int i = base + tid;
    float v = -INFINITY;
    bool is_gt = false;
    bool is_eq = false;
    if (i < n_total) {
      if constexpr (CACHED) {
        if (dst_s == nullptr) {
          uint32_t k = reg_k[base >> 8];
          if (k != 0u) {
            is_gt = (k > thresh);
            is_eq = (k == thresh);
          }
        } else {
          v = load_score(i);
          if (isfinite(v)) {
            uint32_t k = d_float_to_ordered_u32(v);
            is_gt = (k > thresh);
            is_eq = (k == thresh);
          }
        }
      } else {
        v = load_score(i);
        if (isfinite(v)) {
          uint32_t k = d_float_to_ordered_u32(v);
          is_gt = (k > thresh);
          is_eq = (k == thresh);
        }
      }
    }

    uint32_t m_eq = static_cast<uint32_t>(__ballot(is_eq));
    uint32_t lane_eq = __popc(m_eq & ((1u << lane) - 1u));
    if (lane == 0) sh_eq_wsum[wave] = __popc(m_eq);
    d_local_sync();
    if (tid == 0) {
      uint32_t acc = sh_eq_written;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sh_eq_woff[w] = acc;
        acc += sh_eq_wsum[w];
      }
      sh_eq_written = acc;
    }
    d_local_sync();

    uint32_t eq_rank = sh_eq_woff[wave] + lane_eq;
    bool take = is_gt || (is_eq && eq_rank < eq_budget);

    uint32_t m_tk = static_cast<uint32_t>(__ballot(take));
    uint32_t lane_tk = __popc(m_tk & ((1u << lane) - 1u));
    if (lane == 0) sh_wsum[wave] = __popc(m_tk);
    d_local_sync();
    if (tid == 0) {
      uint32_t acc = sh_written;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sh_woff[w] = acc;
        acc += sh_wsum[w];
      }
      sh_written = acc;
    }
    d_local_sync();

    if (take) {
      uint32_t pos = sh_woff[wave] + lane_tk;
      if (pos < static_cast<uint32_t>(top_k)) {
        dst_i[pos] = load_id(i);
        if (dst_s) dst_s[pos] = v;
      }
    }
    d_local_sync();
  }
}

// ---------- Multi-WG Parallel 3-Pass Radix Top-K (11+11+10 bits, 1..8 rows x up to 32 WGs/row) ----------
// Eliminates the 1-CU bottleneck of k_topk_select_merge_row<false> at 10K..512K context across both
// single-slot and multi-slot batched decode. 0-ULP bit-exact (same set AND exact ascending index order!).
struct TopKMultiWgArgs {
  int n_kv[kTreeMaxRows]{};  // per-row key count (<= top_k means skip/dense row)
};

template <int PASS>
__global__ void __launch_bounds__(256)
k_topk_split_hist(const float* __restrict__ scores,
                  int score_stride,
                  TopKMultiWgArgs args,
                  int n_splits, int top_k,
                  const uint32_t* __restrict__ split_state,
                  uint32_t* __restrict__ split_hist) {
  constexpr int SHIFT = (PASS == 0) ? 21 : ((PASS == 1) ? 10 : 0);
  constexpr int NBINS = (PASS < 2) ? 2048 : 1024;
  constexpr uint32_t BIN_MASK    = static_cast<uint32_t>(NBINS - 1);
  constexpr uint32_t PREFIX_MASK = (PASS == 0) ? 0u : ((PASS == 1) ? 0xFFE00000u : 0xFFFFFC00u);

  const int s   = static_cast<int>(blockIdx.x);
  const int bi  = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int n_kv = args.n_kv[bi];
  if (n_kv <= top_k) return;
  if constexpr (PASS > 0) {
    if (split_state[bi * 4 + 2] <= static_cast<uint32_t>(top_k)) return;
  }
  const uint32_t cur_prefix = (PASS == 0) ? 0u : split_state[bi * 4 + 0];

  __shared__ uint32_t sh_hist[NBINS];
  for (int b = tid; b < NBINS; b += 256) sh_hist[b] = 0u;
  d_local_sync();

  const int chunk = (n_kv + n_splits - 1) / n_splits;
  const int beg   = s * chunk;
  const int end   = min(n_kv, beg + chunk);
  const float* row_s = scores + static_cast<size_t>(bi) * score_stride;

  for (int i = beg + tid; i < end; i += 256) {
    float v = row_s[i];
    if (!isfinite(v)) continue;
    uint32_t k = d_float_to_ordered_u32(v);
    if constexpr (PASS == 0) {
      atomicAdd(&sh_hist[(k >> SHIFT) & BIN_MASK], 1u);
    } else if ((k & PREFIX_MASK) == cur_prefix) {
      atomicAdd(&sh_hist[(k >> SHIFT) & BIN_MASK], 1u);
    }
  }
  d_local_sync();

  uint32_t* dst = split_hist + (static_cast<size_t>(bi) * n_splits + s) * NBINS;
  for (int b = tid; b < NBINS; b += 256) dst[b] = sh_hist[b];
}

template <int PASS>
__global__ void __launch_bounds__(256)
k_topk_split_select(TopKMultiWgArgs args,
                    int n_splits, int top_k,
                    const uint32_t* __restrict__ split_hist,
                    uint32_t* __restrict__ split_state) {
  constexpr int SHIFT = (PASS == 0) ? 21 : ((PASS == 1) ? 10 : 0);
  constexpr int NBINS = (PASS < 2) ? 2048 : 1024;
  constexpr int K     = NBINS / 256;  // 8 or 4 contiguous descending bins per thread

  const int bi   = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_kv = args.n_kv[bi];
  if (n_kv <= top_k) return;
  if constexpr (PASS > 0) {
    if (split_state[bi * 4 + 2] <= static_cast<uint32_t>(top_k)) return;
  }

  // Read cur_prefix and cur_rem into VGPRs before any barriers/writes (zero WAR race possible!)
  const uint32_t cur_prefix = (PASS == 0) ? 0u : split_state[bi * 4 + 0];
  const uint32_t cur_rem    = (PASS == 0) ? static_cast<uint32_t>(top_k) : split_state[bi * 4 + 1];

  uint32_t c[K];
  uint32_t t_sum = 0u;
#pragma unroll
  for (int j = 0; j < K; ++j) c[j] = 0u;

  const uint32_t* row_h = split_hist + static_cast<size_t>(bi) * n_splits * NBINS;
  for (int s = 0; s < n_splits; ++s) {
    const uint32_t* sh = row_h + static_cast<size_t>(s) * NBINS;
#pragma unroll
    for (int j = 0; j < K; ++j) {
      int b = (NBINS - 1) - (tid * K + j);
      c[j] += sh[b];
    }
  }
#pragma unroll
  for (int j = 0; j < K; ++j) t_sum += c[j];

  uint32_t incl = t_sum;
  uint32_t up;
  up = __shfl_up(incl, 1, 32);  if (lane >= 1)  incl += up;
  up = __shfl_up(incl, 2, 32);  if (lane >= 2)  incl += up;
  up = __shfl_up(incl, 4, 32);  if (lane >= 4)  incl += up;
  up = __shfl_up(incl, 8, 32);  if (lane >= 8)  incl += up;
  up = __shfl_up(incl, 16, 32); if (lane >= 16) incl += up;

  __shared__ uint32_t sh_wsum[8];
  __shared__ uint32_t sh_woff[8];
  __shared__ uint32_t sh_tot;
  if (lane == 31) sh_wsum[wave] = incl;
  d_local_sync();
  if (tid == 0) {
    uint32_t acc = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sh_woff[w] = acc;
      acc += sh_wsum[w];
    }
    sh_tot = acc;
    if constexpr (PASS == 0) {
      split_state[bi * 4 + 2] = acc;
      if (acc <= static_cast<uint32_t>(top_k)) {
        split_state[bi * 4 + 0] = 0u;
        split_state[bi * 4 + 1] = 0u;
      }
    }
  }
  d_local_sync();
  if constexpr (PASS == 0) {
    if (sh_tot <= static_cast<uint32_t>(top_k)) return;
  }

  const uint32_t t_incl = sh_woff[wave] + incl;
  const uint32_t t_excl = t_incl - t_sum;
  if (t_sum > 0u && cur_rem > t_excl && cur_rem <= t_incl) {
    uint32_t run = t_excl;
#pragma unroll
    for (int j = 0; j < K; ++j) {
      uint32_t nxt = run + c[j];
      if (c[j] > 0u && cur_rem > run && cur_rem <= nxt) {
        uint32_t chosen_b = static_cast<uint32_t>((NBINS - 1) - (tid * K + j));
        split_state[bi * 4 + 0] = cur_prefix | (chosen_b << SHIFT);
        split_state[bi * 4 + 1] = cur_rem - run;
        break;
      }
      run = nxt;
    }
  }
}

__global__ void __launch_bounds__(256)
k_topk_split_count(const float* __restrict__ scores,
                   int score_stride,
                   TopKMultiWgArgs args,
                   int n_splits, int top_k,
                   const uint32_t* __restrict__ split_state,
                   uint32_t* __restrict__ split_cnt) {
  const int s    = static_cast<int>(blockIdx.x);
  const int bi   = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_kv = args.n_kv[bi];
  if (n_kv <= top_k) return;

  const uint32_t thresh       = split_state[bi * 4 + 0];
  const uint32_t total_finite = split_state[bi * 4 + 2];
  const bool take_all         = (total_finite <= static_cast<uint32_t>(top_k));

  const int chunk = (n_kv + n_splits - 1) / n_splits;
  const int beg   = s * chunk;
  const int end   = min(n_kv, beg + chunk);
  const float* row_s = scores + static_cast<size_t>(bi) * score_stride;

  uint32_t my_gt = 0u;
  uint32_t my_eq = 0u;
  for (int i = beg + tid; i < end; i += 256) {
    float v = row_s[i];
    if (!isfinite(v)) continue;
    if (take_all) {
      ++my_gt;
    } else {
      uint32_t k = d_float_to_ordered_u32(v);
      if (k > thresh) ++my_gt;
      else if (k == thresh) ++my_eq;
    }
  }
  my_gt = warp_reduce_sum32_u32(my_gt);
  my_eq = warp_reduce_sum32_u32(my_eq);
  __shared__ uint32_t sh_gt[8];
  __shared__ uint32_t sh_eq[8];
  if (lane == 0) {
    sh_gt[wave] = my_gt;
    sh_eq[wave] = my_eq;
  }
  d_local_sync();
  if (tid == 0) {
    uint32_t sg = 0u, se = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sg += sh_gt[w];
      se += sh_eq[w];
    }
    split_cnt[(static_cast<size_t>(bi) * n_splits + s) * 2 + 0] = sg;
    split_cnt[(static_cast<size_t>(bi) * n_splits + s) * 2 + 1] = se;
  }
}

__global__ void __launch_bounds__(256)
k_topk_split_gather(const float* __restrict__ scores,
                    int score_stride,
                    TopKMultiWgArgs args,
                    int n_splits, int top_k,
                    const uint32_t* __restrict__ split_state,
                    const uint32_t* __restrict__ split_cnt,
                    int32_t* __restrict__ out_ids) {
  const int s    = static_cast<int>(blockIdx.x);
  const int bi   = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_kv = args.n_kv[bi];
  if (n_kv <= top_k) return;

  const uint32_t thresh       = split_state[bi * 4 + 0];
  const uint32_t eq_budget    = split_state[bi * 4 + 1];
  const uint32_t total_finite = split_state[bi * 4 + 2];
  const bool take_all         = (total_finite <= static_cast<uint32_t>(top_k));

  __shared__ uint32_t sh_base_gt;
  __shared__ uint32_t sh_base_eq;
  __shared__ uint32_t sh_tot_gt;
  __shared__ uint32_t sh_my_gt;
  __shared__ uint32_t sh_my_eq;
  __shared__ uint32_t sh_written;
  __shared__ uint32_t sh_eq_written;
  __shared__ uint32_t sh_wsum[8];
  __shared__ uint32_t sh_woff[8];
  __shared__ uint32_t sh_eq_wsum[8];
  __shared__ uint32_t sh_eq_woff[8];

  if (wave == 0) {
    uint32_t g_pre = 0u, e_pre = 0u, g_all = 0u;
    for (int k = lane; k < n_splits; k += 32) {
      uint32_t g_l = split_cnt[(static_cast<size_t>(bi) * n_splits + k) * 2 + 0];
      uint32_t e_l = split_cnt[(static_cast<size_t>(bi) * n_splits + k) * 2 + 1];
      g_all += g_l;
      if (k < s) {
        g_pre += g_l;
        e_pre += e_l;
      }
    }
    uint32_t sg = warp_reduce_sum32_u32(g_pre);
    uint32_t se = warp_reduce_sum32_u32(e_pre);
    uint32_t tg = warp_reduce_sum32_u32(g_all);
    if (lane == 0) {
      sh_base_gt    = sg;
      sh_base_eq    = se;
      sh_tot_gt     = tg;
      sh_my_gt      = split_cnt[(static_cast<size_t>(bi) * n_splits + s) * 2 + 0];
      sh_my_eq      = split_cnt[(static_cast<size_t>(bi) * n_splits + s) * 2 + 1];
      sh_written    = sg + (take_all ? 0u : min(se, eq_budget));
      sh_eq_written = se;
    }
  }
  d_local_sync();

  int32_t* dst_i = out_ids + static_cast<size_t>(bi) * top_k;
  if (!take_all && sh_my_gt == 0u && (sh_my_eq == 0u || sh_base_eq >= eq_budget)) {
    return;
  }

  const int chunk = (n_kv + n_splits - 1) / n_splits;
  const int beg   = s * chunk;
  const int end   = min(n_kv, beg + chunk);
  const float* row_s = scores + static_cast<size_t>(bi) * score_stride;

  for (int base = beg; base < end && sh_written < static_cast<uint32_t>(top_k); base += 256) {
    int i = base + tid;
    bool is_gt = false;
    bool is_eq = false;
    if (i < end) {
      float v = row_s[i];
      if (isfinite(v)) {
        if (take_all) {
          is_gt = true;
        } else {
          uint32_t k = d_float_to_ordered_u32(v);
          is_gt = (k > thresh);
          is_eq = (k == thresh);
        }
      }
    }

    uint32_t eq_rank = 0u;
    if (!take_all) {
      uint32_t m_eq = static_cast<uint32_t>(__ballot(is_eq));
      uint32_t lane_eq = __popc(m_eq & ((1u << lane) - 1u));
      if (lane == 0) sh_eq_wsum[wave] = __popc(m_eq);
      d_local_sync();
      if (tid == 0) {
        uint32_t acc = sh_eq_written;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sh_eq_woff[w] = acc;
          acc += sh_eq_wsum[w];
        }
        sh_eq_written = acc;
      }
      d_local_sync();
      eq_rank = sh_eq_woff[wave] + lane_eq;
    }

    bool take = is_gt || (!take_all && is_eq && eq_rank < eq_budget);
    uint32_t m_tk = static_cast<uint32_t>(__ballot(take));
    uint32_t lane_tk = __popc(m_tk & ((1u << lane) - 1u));
    if (lane == 0) sh_wsum[wave] = __popc(m_tk);
    d_local_sync();
    if (tid == 0) {
      uint32_t acc = sh_written;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sh_woff[w] = acc;
        acc += sh_wsum[w];
      }
      sh_written = acc;
    }
    d_local_sync();

    if (take) {
      uint32_t pos = sh_woff[wave] + lane_tk;
      if (pos < static_cast<uint32_t>(top_k)) {
        dst_i[pos] = i;
      }
    }
    d_local_sync();
  }

  if (take_all && s == n_splits - 1) {
    for (int p = static_cast<int>(sh_tot_gt) + tid; p < top_k; p += 256) {
      dst_i[p] = -1;
    }
  }
}

// ---------- MQA NoPE Online-Softmax Attention (16 Q / 1 KV, d=256) ----------
// 8 Q heads per block -> 8x fewer K/V reads & 8x fewer barriers!
// Mode 1 (n_splits == 1, prefill or short ctx): writes final out directly.
// Mode 2 (n_splits > 1, decode long ctx): Split-K FlashDecoding fills all 40 CUs -> 70x faster!
__global__ void __launch_bounds__(256)
k_mqa_attn_8h(const float* __restrict__ q,
              const uint16_t* __restrict__ k_cache,
              const uint16_t* __restrict__ v_cache,
              const int32_t* __restrict__ topk_idx,
              float* __restrict__ out,
              float* __restrict__ splitk_buf,
              int pos_start, int n_kv, int top_k, int n_heads, int n_splits,
              TreeFork fork,
              const int32_t* __restrict__ page_table) {
  constexpr int D = 256;
  constexpr int H_BLK = 8;
  int hg    = blockIdx.x;  // 0..1 (8 Q heads each -> 16 Q heads total)
  int split = blockIdx.y;  // 0..n_splits-1
  int t     = blockIdx.z;  // 0..n_tokens-1
  int tid   = threadIdx.x; // 0..255 (exact head_dim element!)
  int wave  = tid >> 5;    // 0..7
  int lane  = tid & 31;    // 0..31

  int q_pos = pos_start + t;
  int h_base = hg * H_BLK;
  const float scale = rsqrtf(static_cast<float>(D));

  float qv[H_BLK];
  float m_max[H_BLK];
  float l_sum[H_BLK];
  float o_acc[H_BLK];
#pragma unroll
  for (int i = 0; i < H_BLK; ++i) {
    qv[i]    = q[(static_cast<size_t>(t) * n_heads + h_base + i) * D + tid];
    m_max[i] = -INFINITY;
    l_sum[i] = 0.0f;
    o_acc[i] = 0.0f;
  }

  const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
  const int logical_end = pos_start + (fork.branched ? fork.Depth(t) : t) + 1;
  const int n_attend = (idx_row != nullptr) ? top_k : logical_end;
  const bool row_use_splitk = (n_splits > 1) && ((idx_row != nullptr) || (logical_end > 256));
  const int chunk = !row_use_splitk ? n_attend : ((idx_row != nullptr) ? ((top_k + n_splits - 1) / n_splits) : 64);
  const int s_beg = row_use_splitk ? (split * chunk) : ((split == 0) ? 0 : n_attend);
  const int s_end = row_use_splitk ? min(n_attend, s_beg + chunk) : n_attend;

  __shared__ float smem[H_BLK][8];
  __shared__ float sh_scores[H_BLK];

  for (int step = s_beg; step < s_end; ++step) {
    int ik = idx_row ? idx_row[step]
                     : ((fork.branched && step >= pos_start) ? (pos_start + fork.Key(t, step - pos_start)) : step);
    if (ik < 0 || ik > q_pos) continue;

    int phys_ik = kv_phys_pos(page_table, ik);
    float k_val = d_f16_to_f32(k_cache[static_cast<size_t>(phys_ik) * D + tid]);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float wsum = warp_reduce_sum32(qv[i] * k_val);
      if (lane == 0) smem[i][wave] = wsum;
    }
    __syncthreads();
    // Wave 0 reduces all 8 heads simultaneously (lanes 0..7 of wave i? No, tid < 64: wave_i = tid >> 3, sub = tid & 7!)
    if (tid < H_BLK * 8) {
      int hi = tid >> 3;
      int w  = tid & 7;
      float v = smem[hi][w];
      // 8-lane butterfly within 8 contiguous lanes of wave32
      v += __shfl_xor(v, 4, 32);
      v += __shfl_xor(v, 2, 32);
      v += __shfl_xor(v, 1, 32);
      if (w == 0) sh_scores[hi] = v * scale;
    }
    __syncthreads();

    float v_val = d_f16_to_f32(v_cache[static_cast<size_t>(phys_ik) * D + tid]);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float score = sh_scores[i];
      if (l_sum[i] == 0.0f) {
        m_max[i] = score;
        l_sum[i] = 1.0f;
        o_acc[i] = v_val;
      } else {
        float new_max = fmaxf(m_max[i], score);
        float exp_old = __expf(m_max[i] - new_max);
        float exp_cur = __expf(score - new_max);
        o_acc[i] = o_acc[i] * exp_old + exp_cur * v_val;
        l_sum[i] = l_sum[i] * exp_old + exp_cur;
        m_max[i] = new_max;
      }
    }
  }

  if (n_splits == 1) {
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      out[(static_cast<size_t>(t) * n_heads + h_base + i) * D + tid] =
          (l_sum[i] > 0.0f) ? (o_acc[i] / l_sum[i]) : 0.0f;
    }
  } else {
    // Store partial [t, head, split, D+2] where [0..255]=o_acc, [256]=m_max, [257]=l_sum
    // For rows with logical_end <= 256 inside a crossing batch, split 0 stores the pre-normalized
    // result with sentinel l_sum=-1.0f so k_mqa_splitk_reduce passes it through 0-ULP identically.
    constexpr int STRIDE = D + 2;
    const bool direct_row = !row_use_splitk && (split == 0);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float* dst = splitk_buf + ((static_cast<size_t>(t) * n_heads + h_base + i) * n_splits + split) * STRIDE;
      dst[tid] = direct_row ? ((l_sum[i] > 0.0f) ? (o_acc[i] / l_sum[i]) : 0.0f) : o_acc[i];
      if (tid == 0) {
        dst[D + 0] = m_max[i];
        dst[D + 1] = direct_row ? -1.0f : l_sum[i];
      }
    }
  }
}

__global__ void __launch_bounds__(256)
k_mqa_splitk_reduce(const float* __restrict__ splitk_buf,
                    float* __restrict__ out,
                    int n_heads, int n_splits) {
  constexpr int D = 256;
  constexpr int STRIDE = D + 2;
  int h   = blockIdx.x;
  int t   = blockIdx.y;
  int tid = threadIdx.x;

  const float* base = splitk_buf + (static_cast<size_t>(t) * n_heads + h) * n_splits * STRIDE;
  if (base[D + 1] < 0.0f) {
    out[(static_cast<size_t>(t) * n_heads + h) * D + tid] = base[tid];
    return;
  }

  float m_tot = -INFINITY;
  for (int s = 0; s < n_splits; ++s) {
    float ls = base[s * STRIDE + D + 1];
    if (ls > 0.0f) m_tot = fmaxf(m_tot, base[s * STRIDE + D + 0]);
  }

  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    float ls = base[s * STRIDE + D + 1];
    if (ls > 0.0f) {
      float w = __expf(base[s * STRIDE + D + 0] - m_tot);
      l_tot += ls * w;
      o_tot += base[s * STRIDE + tid] * w;
    }
  }
  out[(static_cast<size_t>(t) * n_heads + h) * D + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// ---------- Vectorized Zero-LDS Zero-Barrier MQA Decode Attention (16 Q / 1 KV, d=256, 4 waves = 128 thr!) ----------
// Each wave owns 4 Q heads across all 256 dims (8 FP16s = uint4 16B per lane): 0 LDS, 0 barriers, 2x fewer KV reads!
__global__ void __launch_bounds__(128)
k_mqa_attn_vec8(const float* __restrict__ q,
                const uint16_t* __restrict__ k_cache,
                const uint16_t* __restrict__ v_cache,
                const int32_t* __restrict__ topk_idx,
                float* __restrict__ out,
                float* __restrict__ splitk_buf,
                int pos_start, int n_kv, int top_k, int n_heads, int n_splits,
                TreeFork fork,
                const int32_t* __restrict__ page_table) {
  constexpr int D = 256;
  constexpr int H_W = 4;  // 4 waves x 4 heads = all 16 Q heads in 1 block!
  const int split  = static_cast<int>(blockIdx.x);
  const int t      = static_cast<int>(blockIdx.y);
  const int wave   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int h_base = wave * H_W;
  const int d0     = lane * 8;
  const int q_pos  = pos_start + t;
  const float scale = rsqrtf(static_cast<float>(D));

  float qv[H_W][8];
  float o_acc[H_W][8];
  float m_max[H_W];
  float l_sum[H_W];
#pragma unroll
  for (int i = 0; i < H_W; ++i) {
    const float4* qp = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * n_heads + h_base + i) * D + d0);
    float4 q0 = qp[0], q1 = qp[1];
    qv[i][0] = q0.x; qv[i][1] = q0.y; qv[i][2] = q0.z; qv[i][3] = q0.w;
    qv[i][4] = q1.x; qv[i][5] = q1.y; qv[i][6] = q1.z; qv[i][7] = q1.w;
    m_max[i] = -INFINITY;
    l_sum[i] = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[i][e] = 0.0f;
  }

  const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
  const int logical_end = pos_start + (fork.branched ? fork.Depth(t) : t) + 1;
  const int n_attend = (idx_row != nullptr) ? top_k : logical_end;
  // Per-row split selection: rows with logical_end <= 256 run sequential 1-split in split 0 (0-ULP
  // identical to n_splits==1), while rows with logical_end > 256 (or sparse top-K) use fixed 64-key
  // logical splits (0-ULP identical to d=0 AR across the pos=256 crossing cycle and 256..2048).
  const bool row_use_splitk = (n_splits > 1) && ((idx_row != nullptr) || (logical_end > 256));
  const int chunk = !row_use_splitk ? n_attend : ((idx_row != nullptr) ? ((top_k + n_splits - 1) / n_splits) : 64);
  const int s_beg = row_use_splitk ? (split * chunk) : ((split == 0) ? 0 : n_attend);
  const int s_end = row_use_splitk ? min(n_attend, s_beg + chunk) : n_attend;

  for (int step = s_beg; step < s_end; ++step) {
    int ik = idx_row ? idx_row[step]
                     : ((fork.branched && step >= pos_start) ? (pos_start + fork.Key(t, step - pos_start)) : step);
    if (ik < 0 || ik > q_pos) continue;

    int phys_ik = kv_phys_pos(page_table, ik);
    const uint4 ku = *reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys_ik) * D + d0);
    const uint4 vu = *reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys_ik) * D + d0);

    float k0 = d_f16_to_f32(ku.x & 0xFFFFu), k1 = d_f16_to_f32(ku.x >> 16);
    float k2 = d_f16_to_f32(ku.y & 0xFFFFu), k3 = d_f16_to_f32(ku.y >> 16);
    float k4 = d_f16_to_f32(ku.z & 0xFFFFu), k5 = d_f16_to_f32(ku.z >> 16);
    float k6 = d_f16_to_f32(ku.w & 0xFFFFu), k7 = d_f16_to_f32(ku.w >> 16);

    float v0 = d_f16_to_f32(vu.x & 0xFFFFu), v1 = d_f16_to_f32(vu.x >> 16);
    float v2 = d_f16_to_f32(vu.y & 0xFFFFu), v3 = d_f16_to_f32(vu.y >> 16);
    float v4 = d_f16_to_f32(vu.z & 0xFFFFu), v5 = d_f16_to_f32(vu.z >> 16);
    float v6 = d_f16_to_f32(vu.w & 0xFFFFu), v7 = d_f16_to_f32(vu.w >> 16);

#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float dot = qv[i][0] * k0 + qv[i][1] * k1 + qv[i][2] * k2 + qv[i][3] * k3 +
                  qv[i][4] * k4 + qv[i][5] * k5 + qv[i][6] * k6 + qv[i][7] * k7;
      float score = warp_reduce_sum32(dot) * scale;
      if (l_sum[i] == 0.0f) {
        m_max[i] = score;
        l_sum[i] = 1.0f;
        o_acc[i][0] = v0; o_acc[i][1] = v1; o_acc[i][2] = v2; o_acc[i][3] = v3;
        o_acc[i][4] = v4; o_acc[i][5] = v5; o_acc[i][6] = v6; o_acc[i][7] = v7;
      } else {
        float new_max = fmaxf(m_max[i], score);
        float exp_old = __expf(m_max[i] - new_max);
        float exp_cur = __expf(score - new_max);
        o_acc[i][0] = fmaf(exp_cur, v0, o_acc[i][0] * exp_old);
        o_acc[i][1] = fmaf(exp_cur, v1, o_acc[i][1] * exp_old);
        o_acc[i][2] = fmaf(exp_cur, v2, o_acc[i][2] * exp_old);
        o_acc[i][3] = fmaf(exp_cur, v3, o_acc[i][3] * exp_old);
        o_acc[i][4] = fmaf(exp_cur, v4, o_acc[i][4] * exp_old);
        o_acc[i][5] = fmaf(exp_cur, v5, o_acc[i][5] * exp_old);
        o_acc[i][6] = fmaf(exp_cur, v6, o_acc[i][6] * exp_old);
        o_acc[i][7] = fmaf(exp_cur, v7, o_acc[i][7] * exp_old);
        l_sum[i] = l_sum[i] * exp_old + exp_cur;
        m_max[i] = new_max;
      }
    }
  }

  if (n_splits == 1) {
#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float inv = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
      float4* dp = reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_heads + h_base + i) * D + d0);
      dp[0] = make_float4(o_acc[i][0] * inv, o_acc[i][1] * inv, o_acc[i][2] * inv, o_acc[i][3] * inv);
      dp[1] = make_float4(o_acc[i][4] * inv, o_acc[i][5] * inv, o_acc[i][6] * inv, o_acc[i][7] * inv);
    }
  } else {
    constexpr int STRIDE = D + 2;
    const bool direct_row = !row_use_splitk && (split == 0);
#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float* dst = splitk_buf + ((static_cast<size_t>(t) * n_heads + h_base + i) * n_splits + split) * STRIDE;
      float4* dp = reinterpret_cast<float4*>(dst + d0);
      if (direct_row) {
        float inv = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
        dp[0] = make_float4(o_acc[i][0] * inv, o_acc[i][1] * inv, o_acc[i][2] * inv, o_acc[i][3] * inv);
        dp[1] = make_float4(o_acc[i][4] * inv, o_acc[i][5] * inv, o_acc[i][6] * inv, o_acc[i][7] * inv);
      } else {
        dp[0] = make_float4(o_acc[i][0], o_acc[i][1], o_acc[i][2], o_acc[i][3]);
        dp[1] = make_float4(o_acc[i][4], o_acc[i][5], o_acc[i][6], o_acc[i][7]);
      }
      if (lane == 0) {
        dst[D + 0] = m_max[i];
        dst[D + 1] = direct_row ? -1.0f : l_sum[i];
      }
    }
  }
}

// Multi-slot batched MQA decode attention (8h fallback + vec8 primary): 1 launch across all B slots
// with independent per-slot pos, page_table, and dense/sparse mode (0-ULP vs serial n_tokens=1 loop!).
__global__ void __launch_bounds__(256)
k_mqa_attn_8h_batched(const float* __restrict__ q,
                      const uint16_t* __restrict__ k_cache,
                      const uint16_t* __restrict__ v_cache,
                      const int32_t* __restrict__ topk_idx,
                      float* __restrict__ out,
                      float* __restrict__ splitk_buf,
                      BatchMqaArgs args, int top_k, int n_heads, int n_splits) {
  constexpr int D = 256;
  constexpr int H_BLK = 8;
  int hg    = blockIdx.x;
  int split = blockIdx.y;
  int t     = blockIdx.z;
  int tid   = threadIdx.x;
  int wave  = tid >> 5;
  int lane  = tid & 31;

  int q_pos = args.pos[t];
  int h_base = hg * H_BLK;
  const float scale = rsqrtf(static_cast<float>(D));

  float qv[H_BLK], m_max[H_BLK], l_sum[H_BLK], o_acc[H_BLK];
#pragma unroll
  for (int i = 0; i < H_BLK; ++i) {
    qv[i]    = q[(static_cast<size_t>(t) * n_heads + h_base + i) * D + tid];
    m_max[i] = -INFINITY;
    l_sum[i] = 0.0f;
    o_acc[i] = 0.0f;
  }

  const int32_t* pt = args.page_table[t];
  const int32_t* idx_row = (args.use_topk[t] && topk_idx != nullptr) ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
  const int logical_end = q_pos + 1;
  const int n_attend = (idx_row != nullptr) ? top_k : logical_end;
  const bool row_use_splitk = (n_splits > 1) && ((idx_row != nullptr) || (logical_end > 256));
  const int chunk = !row_use_splitk ? n_attend : ((idx_row != nullptr) ? ((top_k + n_splits - 1) / n_splits) : 64);
  const int s_beg = row_use_splitk ? (split * chunk) : ((split == 0) ? 0 : n_attend);
  const int s_end = row_use_splitk ? min(n_attend, s_beg + chunk) : n_attend;

  __shared__ float smem[H_BLK][8];
  __shared__ float sh_scores[H_BLK];

  for (int step = s_beg; step < s_end; ++step) {
    int ik = idx_row ? idx_row[step] : step;
    if (ik < 0 || ik > q_pos) continue;

    int phys_ik = kv_phys_pos(pt, ik);
    float k_val = d_f16_to_f32(k_cache[static_cast<size_t>(phys_ik) * D + tid]);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float wsum = warp_reduce_sum32(qv[i] * k_val);
      if (lane == 0) smem[i][wave] = wsum;
    }
    __syncthreads();
    if (tid < H_BLK * 8) {
      int hi = tid >> 3;
      int w  = tid & 7;
      float v = smem[hi][w];
      v += __shfl_xor(v, 4, 32);
      v += __shfl_xor(v, 2, 32);
      v += __shfl_xor(v, 1, 32);
      if (w == 0) sh_scores[hi] = v * scale;
    }
    __syncthreads();

    float v_val = d_f16_to_f32(v_cache[static_cast<size_t>(phys_ik) * D + tid]);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float score = sh_scores[i];
      if (l_sum[i] == 0.0f) {
        m_max[i] = score;
        l_sum[i] = 1.0f;
        o_acc[i] = v_val;
      } else {
        float new_max = fmaxf(m_max[i], score);
        float exp_old = __expf(m_max[i] - new_max);
        float exp_cur = __expf(score - new_max);
        o_acc[i] = o_acc[i] * exp_old + exp_cur * v_val;
        l_sum[i] = l_sum[i] * exp_old + exp_cur;
        m_max[i] = new_max;
      }
    }
  }

  if (n_splits == 1) {
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      out[(static_cast<size_t>(t) * n_heads + h_base + i) * D + tid] =
          (l_sum[i] > 0.0f) ? (o_acc[i] / l_sum[i]) : 0.0f;
    }
  } else {
    constexpr int STRIDE = D + 2;
    const bool direct_row = !row_use_splitk && (split == 0);
#pragma unroll
    for (int i = 0; i < H_BLK; ++i) {
      float* dst = splitk_buf + ((static_cast<size_t>(t) * n_heads + h_base + i) * n_splits + split) * STRIDE;
      dst[tid] = direct_row ? ((l_sum[i] > 0.0f) ? (o_acc[i] / l_sum[i]) : 0.0f) : o_acc[i];
      if (tid == 0) {
        dst[D + 0] = m_max[i];
        dst[D + 1] = direct_row ? -1.0f : l_sum[i];
      }
    }
  }
}

__global__ void __launch_bounds__(128)
k_mqa_attn_vec8_batched(const float* __restrict__ q,
                        const uint16_t* __restrict__ k_cache,
                        const uint16_t* __restrict__ v_cache,
                        const int32_t* __restrict__ topk_idx,
                        float* __restrict__ out,
                        float* __restrict__ splitk_buf,
                        BatchMqaArgs args, int top_k, int n_heads, int n_splits) {
  constexpr int D = 256;
  constexpr int H_W = 4;
  const int split  = static_cast<int>(blockIdx.x);
  const int t      = static_cast<int>(blockIdx.y);
  const int wave   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int h_base = wave * H_W;
  const int d0     = lane * 8;
  const int q_pos  = args.pos[t];
  const float scale = rsqrtf(static_cast<float>(D));

  float qv[H_W][8];
  float o_acc[H_W][8];
  float m_max[H_W];
  float l_sum[H_W];
#pragma unroll
  for (int i = 0; i < H_W; ++i) {
    const float4* qp = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * n_heads + h_base + i) * D + d0);
    float4 q0 = qp[0], q1 = qp[1];
    qv[i][0] = q0.x; qv[i][1] = q0.y; qv[i][2] = q0.z; qv[i][3] = q0.w;
    qv[i][4] = q1.x; qv[i][5] = q1.y; qv[i][6] = q1.z; qv[i][7] = q1.w;
    m_max[i] = -INFINITY;
    l_sum[i] = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[i][e] = 0.0f;
  }

  const int32_t* pt = args.page_table[t];
  const int32_t* idx_row = (args.use_topk[t] && topk_idx != nullptr) ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
  const int logical_end = q_pos + 1;
  const int n_attend = (idx_row != nullptr) ? top_k : logical_end;
  const bool row_use_splitk = (n_splits > 1) && ((idx_row != nullptr) || (logical_end > 256));
  const int chunk = !row_use_splitk ? n_attend : ((idx_row != nullptr) ? ((top_k + n_splits - 1) / n_splits) : 64);
  const int s_beg = row_use_splitk ? (split * chunk) : ((split == 0) ? 0 : n_attend);
  const int s_end = row_use_splitk ? min(n_attend, s_beg + chunk) : n_attend;

  for (int step = s_beg; step < s_end; ++step) {
    int ik = idx_row ? idx_row[step] : step;
    if (ik < 0 || ik > q_pos) continue;

    int phys_ik = kv_phys_pos(pt, ik);
    const uint4 ku = *reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys_ik) * D + d0);
    const uint4 vu = *reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys_ik) * D + d0);

    float k0 = d_f16_to_f32(ku.x & 0xFFFFu), k1 = d_f16_to_f32(ku.x >> 16);
    float k2 = d_f16_to_f32(ku.y & 0xFFFFu), k3 = d_f16_to_f32(ku.y >> 16);
    float k4 = d_f16_to_f32(ku.z & 0xFFFFu), k5 = d_f16_to_f32(ku.z >> 16);
    float k6 = d_f16_to_f32(ku.w & 0xFFFFu), k7 = d_f16_to_f32(ku.w >> 16);

    float v0 = d_f16_to_f32(vu.x & 0xFFFFu), v1 = d_f16_to_f32(vu.x >> 16);
    float v2 = d_f16_to_f32(vu.y & 0xFFFFu), v3 = d_f16_to_f32(vu.y >> 16);
    float v4 = d_f16_to_f32(vu.z & 0xFFFFu), v5 = d_f16_to_f32(vu.z >> 16);
    float v6 = d_f16_to_f32(vu.w & 0xFFFFu), v7 = d_f16_to_f32(vu.w >> 16);

#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float dot = qv[i][0] * k0 + qv[i][1] * k1 + qv[i][2] * k2 + qv[i][3] * k3 +
                  qv[i][4] * k4 + qv[i][5] * k5 + qv[i][6] * k6 + qv[i][7] * k7;
      float score = warp_reduce_sum32(dot) * scale;
      if (l_sum[i] == 0.0f) {
        m_max[i] = score;
        l_sum[i] = 1.0f;
        o_acc[i][0] = v0; o_acc[i][1] = v1; o_acc[i][2] = v2; o_acc[i][3] = v3;
        o_acc[i][4] = v4; o_acc[i][5] = v5; o_acc[i][6] = v6; o_acc[i][7] = v7;
      } else {
        float new_max = fmaxf(m_max[i], score);
        float exp_old = __expf(m_max[i] - new_max);
        float exp_cur = __expf(score - new_max);
        o_acc[i][0] = fmaf(exp_cur, v0, o_acc[i][0] * exp_old);
        o_acc[i][1] = fmaf(exp_cur, v1, o_acc[i][1] * exp_old);
        o_acc[i][2] = fmaf(exp_cur, v2, o_acc[i][2] * exp_old);
        o_acc[i][3] = fmaf(exp_cur, v3, o_acc[i][3] * exp_old);
        o_acc[i][4] = fmaf(exp_cur, v4, o_acc[i][4] * exp_old);
        o_acc[i][5] = fmaf(exp_cur, v5, o_acc[i][5] * exp_old);
        o_acc[i][6] = fmaf(exp_cur, v6, o_acc[i][6] * exp_old);
        o_acc[i][7] = fmaf(exp_cur, v7, o_acc[i][7] * exp_old);
        l_sum[i] = l_sum[i] * exp_old + exp_cur;
        m_max[i] = new_max;
      }
    }
  }

  if (n_splits == 1) {
#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float inv = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
      float4* dp = reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_heads + h_base + i) * D + d0);
      dp[0] = make_float4(o_acc[i][0] * inv, o_acc[i][1] * inv, o_acc[i][2] * inv, o_acc[i][3] * inv);
      dp[1] = make_float4(o_acc[i][4] * inv, o_acc[i][5] * inv, o_acc[i][6] * inv, o_acc[i][7] * inv);
    }
  } else {
    constexpr int STRIDE = D + 2;
    const bool direct_row = !row_use_splitk && (split == 0);
#pragma unroll
    for (int i = 0; i < H_W; ++i) {
      float* dst = splitk_buf + ((static_cast<size_t>(t) * n_heads + h_base + i) * n_splits + split) * STRIDE;
      float4* dp = reinterpret_cast<float4*>(dst + d0);
      if (direct_row) {
        float inv = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
        dp[0] = make_float4(o_acc[i][0] * inv, o_acc[i][1] * inv, o_acc[i][2] * inv, o_acc[i][3] * inv);
        dp[1] = make_float4(o_acc[i][4] * inv, o_acc[i][5] * inv, o_acc[i][6] * inv, o_acc[i][7] * inv);
      } else {
        dp[0] = make_float4(o_acc[i][0], o_acc[i][1], o_acc[i][2], o_acc[i][3]);
        dp[1] = make_float4(o_acc[i][4], o_acc[i][5], o_acc[i][6], o_acc[i][7]);
      }
      if (lane == 0) {
        dst[D + 0] = m_max[i];
        dst[D + 1] = direct_row ? -1.0f : l_sum[i];
      }
    }
  }
}

// ---------- 16-Head FP16 WMMA FlashAttention for MQA Prefill (1 block = 1 query token, 4 waves = 128 threads!) ----------
// 16 Q heads == EXACTLY 1 WMMA M-tile! Processes 16 keys per tile with 8x fewer barriers & hardware FP16 WMMA!
__global__ void __launch_bounds__(128)
k_mqa_attn_wmma_prefill(const float* __restrict__ q,
                        const uint16_t* __restrict__ k_cache,
                        const uint16_t* __restrict__ v_cache,
                        const int32_t* __restrict__ topk_idx,
                        float* __restrict__ out,
                        int pos_start, int n_kv, int top_k,
                        const int32_t* __restrict__ page_table) {
  constexpr int D = 256;
  constexpr int H = 16;
  constexpr int TK = 16;
  int t      = blockIdx.x;
  int tid    = threadIdx.x;
  int wave   = tid >> 5;   // 0..3 (each wave owns 64 D-dims = 4 tiles of 16)
  int lane   = tid & 31;
  int lane16 = lane & 15;
  int half   = lane >> 4;
  int q_pos  = pos_start + t;
  const float scale = rsqrtf(static_cast<float>(D));

  const int n_attend = (topk_idx != nullptr) ? top_k : (q_pos + 1);
  const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;

  __shared__ _Float16 sh_q[H][D + 8];
  __shared__ _Float16 sh_kv[TK][D + 8];
  __shared__ float    sh_s_part[4][H][TK];
  __shared__ _Float16 sh_p[H][TK];
  __shared__ float    sh_m[H];
  __shared__ float    sh_l[H];
  __shared__ float    sh_rescale[H];
  __shared__ int      sh_ik[TK];

  // Load Q[16][256] -> FP16 LDS ONCE
  const float* q_tok = q + static_cast<size_t>(t) * H * D;
  for (int idx = tid; idx < H * (D / 4); idx += 128) {
    int h  = idx / (D / 4);
    int d4 = (idx % (D / 4)) * 4;
    float4 q4 = reinterpret_cast<const float4*>(q_tok + h * D + d4)[0];
    sh_q[h][d4 + 0] = (_Float16)q4.x; sh_q[h][d4 + 1] = (_Float16)q4.y;
    sh_q[h][d4 + 2] = (_Float16)q4.z; sh_q[h][d4 + 3] = (_Float16)q4.w;
  }
  if (tid < H) {
    sh_m[tid] = -INFINITY;
    sh_l[tid] = 0.0f;
  }
  __syncthreads();

  // Each wave holds 4 output tiles (64 D-dims x 16 heads) in VGPRs!
  f32x8_t o_acc[4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int step0 = 0; step0 < n_attend; step0 += TK) {
    // 1) Gather 16 key indices
    if (tid < TK) {
      int st = step0 + tid;
      int ik = -1;
      if (st < n_attend) {
        int cand = idx_row ? idx_row[st] : st;
        if (cand >= 0 && cand <= q_pos) ik = kv_phys_pos(page_table, cand);
      }
      sh_ik[tid] = ik;
    }
    __syncthreads();

    // 2) Load K[16][256] FP16 into sh_kv
    for (int idx = tid; idx < TK * (D / 4); idx += 128) {
      int k  = idx / (D / 4);
      int d4 = (idx % (D / 4)) * 4;
      int ik = sh_ik[k];
      if (ik >= 0) {
        const uint2 u = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(ik) * D + d4)[0];
        const _Float16* fp = reinterpret_cast<const _Float16*>(&u);
        sh_kv[k][d4 + 0] = fp[0]; sh_kv[k][d4 + 1] = fp[1];
        sh_kv[k][d4 + 2] = fp[2]; sh_kv[k][d4 + 3] = fp[3];
      } else {
        sh_kv[k][d4 + 0] = (_Float16)0.0f; sh_kv[k][d4 + 1] = (_Float16)0.0f;
        sh_kv[k][d4 + 2] = (_Float16)0.0f; sh_kv[k][d4 + 3] = (_Float16)0.0f;
      }
    }
    __syncthreads();

    // 3) QK^T partial dot via 4 FP16 WMMAs per wave (wave w handles D = w*64 .. w*64+63)
    f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
    int d_wave = wave * 64;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      int d0 = d_wave + dt * 16;
      f16x16_t a_vec, b_vec;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        a_vec[i] = sh_q[lane16][d0 + i];
        b_vec[i] = sh_kv[lane16][d0 + i];
      }
      s_vec = d_wmma_f16(a_vec, b_vec, s_vec, half);
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      sh_s_part[wave][d_wmma_row(m, half)][lane16] = s_vec[m];
    }
    __syncthreads();

    // 4) Online softmax over the 16 keys (first 16 threads = 1 thread per head!) + load V[16][256] in parallel?
    // Keep simple & clean: 16 threads update sh_m, sh_l, sh_rescale, sh_p[h][0..15]
    if (tid < H) {
      int h = tid;
      float scores[TK];
      float tile_max = -INFINITY;
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        if (sh_ik[k] >= 0) {
          float s = (sh_s_part[0][h][k] + sh_s_part[1][h][k] + sh_s_part[2][h][k] + sh_s_part[3][h][k]) * scale;
          scores[k] = s;
          tile_max = fmaxf(tile_max, s);
        } else {
          scores[k] = -INFINITY;
        }
      }
      if (tile_max == -INFINITY) {
        sh_rescale[h] = 1.0f;
#pragma unroll
        for (int k = 0; k < TK; ++k) sh_p[h][k] = (_Float16)0.0f;
      } else {
        float m_old = sh_m[h];
        float l_old = sh_l[h];
        float m_new = (l_old == 0.0f) ? tile_max : fmaxf(m_old, tile_max);
        float resc  = (l_old == 0.0f) ? 0.0f : __expf(m_old - m_new);
        float l_add = 0.0f;
#pragma unroll
        for (int k = 0; k < TK; ++k) {
          float p = (sh_ik[k] >= 0) ? __expf(scores[k] - m_new) : 0.0f;
          sh_p[h][k] = (_Float16)p;
          l_add += p;
        }
        sh_m[h] = m_new;
        sh_l[h] = l_old * resc + l_add;
        sh_rescale[h] = resc;
      }
    }

    // Load V[16][256] FP16 into sh_kv (all 128 threads after sync? Wait: sh_kv was read in step 3, already synced before step 4!)
    for (int idx = tid; idx < TK * (D / 4); idx += 128) {
      int k  = idx / (D / 4);
      int d4 = (idx % (D / 4)) * 4;
      int ik = sh_ik[k];
      if (ik >= 0) {
        const uint2 u = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(ik) * D + d4)[0];
        const _Float16* fp = reinterpret_cast<const _Float16*>(&u);
        sh_kv[k][d4 + 0] = fp[0]; sh_kv[k][d4 + 1] = fp[1];
        sh_kv[k][d4 + 2] = fp[2]; sh_kv[k][d4 + 3] = fp[3];
      } else {
        sh_kv[k][d4 + 0] = (_Float16)0.0f; sh_kv[k][d4 + 1] = (_Float16)0.0f;
        sh_kv[k][d4 + 2] = (_Float16)0.0f; sh_kv[k][d4 + 3] = (_Float16)0.0f;
      }
    }
    __syncthreads();

    // 5) Rescale existing o_acc + accumulate PV via 4 FP16 WMMAs per wave!
    f16x16_t p_vec;
#pragma unroll
    for (int k = 0; k < TK; ++k) p_vec[k] = sh_p[lane16][k];

    float resc_lane[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) resc_lane[m] = sh_rescale[d_wmma_row(m, half)];

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      int d_col = d_wave + dt * 16 + lane16;
      f16x16_t v_vec;
#pragma unroll
      for (int k = 0; k < TK; ++k) v_vec[k] = sh_kv[k][d_col];
#pragma unroll
      for (int m = 0; m < 8; ++m) o_acc[dt][m] *= resc_lane[m];
      o_acc[dt] = d_wmma_f16(p_vec, v_vec, o_acc[dt], half);
    }
    __syncthreads();
  }

  // Final normalize and write out[t, h, d]
  int d_wave = wave * 64;
  float inv_l[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    float lv = sh_l[d_wmma_row(m, half)];
    inv_l[m] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
  }
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    int d_col = d_wave + dt * 16 + lane16;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      int h = d_wmma_row(m, half);
      out[(static_cast<size_t>(t) * H + h) * D + d_col] = o_acc[dt][m] * inv_l[m];
    }
  }
}

// ---------- 128-Key GatherAttention Native FP16 WMMA MQA Prefill (256 threads, 18.6 KiB LDS, 3 local barriers/128k) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// Zero K/V LDS staging, 8 waves x 16 keys/wave QK^T WMMA, 256-thread half-wave DPP softmax, branchless FP32-prob register-FMA PV.

__global__ void __launch_bounds__(256)
k_mqa_attn_gather128(const float* __restrict__ q,
                     const uint16_t* __restrict__ k_cache,
                     const uint16_t* __restrict__ v_cache,
                     const int32_t* __restrict__ topk_idx,
                     float* __restrict__ out,
                     int pos_start, int n_kv, int top_k,
                     const int32_t* __restrict__ page_table,
                     int kv_pool_cap) {
  constexpr int D = 256;
  constexpr int H = 16;
  // Reverse-order causal block scheduling: launch heaviest late tokens first to eliminate CU tail imbalance.
  const int t_tok = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
  const int t     = threadIdx.x;  // 0..255
  const int w     = t >> 5;       // 0..7
  const int l     = t & 31;       // 0..31
  const int q_pos = pos_start + t_tok;

  const int n_attend = (topk_idx != nullptr) ? top_k : (q_pos + 1);
  const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t_tok) * top_k) : nullptr;

  __shared__ f16x16_t sh_q[16][H];
  __shared__ float    sh_score[128][20];
  __shared__ uint32_t sh_voff[128];
  __shared__ float    sh_rescale[H];

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const uint32_t v_rows = static_cast<uint32_t>(kv_pool_cap > 0 ? kv_pool_cap : n_kv);
  const auto v_rsrc = d_buf_rsrc(v_cache, v_rows * static_cast<uint32_t>(D * 2));
#endif

  // Pack Q[16][256] -> FP16 into sh_q[dt][h] ONCE (each thread packs 16 contiguous floats)
  {
    const int h_q = t >> 4;   // 0..15
    const int dt  = t & 15;   // 0..15
    const float* q_src = q + (static_cast<size_t>(t_tok) * H + h_q) * D + dt * 16;
    f16x16_t qv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 f4 = *reinterpret_cast<const float4*>(q_src + i * 4);
      qv[i * 4 + 0] = (_Float16)f4.x;
      qv[i * 4 + 1] = (_Float16)f4.y;
      qv[i * 4 + 2] = (_Float16)f4.z;
      qv[i * 4 + 3] = (_Float16)f4.w;
    }
    sh_q[dt][h_q] = qv;
  }

  float maximum = -INFINITY;
  float denominator = 0.0f;
  const int head0 = (t >> 6) * 4;   // 0, 4, 8, 12
  const int chan0 = (t & 63) * 4;   // 0..252
  float sums[4][4];
#pragma unroll
  for (int h = 0; h < 4; ++h)
#pragma unroll
    for (int c = 0; c < 4; ++c) sums[h][c] = 0.0f;

  auto local_sync = []() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
  };

  for (int base = 0; base < n_attend; base += 128) {
    const int tile_len = min(128, n_attend - base);
    local_sync();

    // 1) QK^T: wave w owns keys [w*16 .. w*16+15], zero K LDS staging
    const int i = w * 16 + (l & 15);
    int ik = -1;
    if (i < tile_len) {
      int cand = idx_row ? idx_row[base + i] : (base + i);
      if (cand >= 0 && cand <= q_pos) ik = cand;
    }
    const int phys_ik = (ik >= 0) ? kv_phys_pos(page_table, ik) : 0;
    if (l < 16) sh_voff[i] = static_cast<uint32_t>(phys_ik) * static_cast<uint32_t>(D * 2);

    const uint16_t* k_row = k_cache + static_cast<size_t>(phys_ik) * D;
    f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      f16x16_t a = sh_q[j][l & 15];
      f16x16_t b = *reinterpret_cast<const f16x16_t*>(k_row + j * 16);
      acc = d_wmma_f16(a, b, acc, l >> 4);
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      sh_score[i][d_wmma_row(h, l >> 4)] = (ik >= 0) ? (acc[h] * 0.0625f) : -INFINITY;
    }
    local_sync();

    // 2) Parallel Online Softmax: each half-wave (16 lanes) owns 1 head over 128 keys
    const int hw = t >> 4;
    const int hl = t & 15;
    float peak = maximum;
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j] = sh_score[hl + 16 * j][hw];
      peak = fmaxf(peak, s[j]);
    }
    peak = fmaxf(peak, d_lane_xor<8>(peak));
    peak = fmaxf(peak, d_lane_xor<4>(peak));
    peak = fmaxf(peak, d_lane_xor<2>(peak));
    peak = fmaxf(peak, d_lane_xor<1>(peak));

    const float origin = (peak == -INFINITY) ? 0.0f : peak;
    float local = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float p = __expf(s[j] - origin);
      local += p;
      sh_score[hl + 16 * j][hw] = p;
    }
    local += d_lane_xor<8>(local);
    local += d_lane_xor<4>(local);
    local += d_lane_xor<2>(local);
    local += d_lane_xor<1>(local);

    const float resc = (maximum == -INFINITY) ? 0.0f : __expf(maximum - origin);
    denominator = fmaf(denominator, resc, local);
    maximum = peak;
    if (hl == 0) sh_rescale[hw] = resc;
    local_sync();

    // 3) Register-FMA PV: each thread owns 4 heads x 4 value channels, zero V LDS staging
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float rs = sh_rescale[head0 + h];
#pragma unroll
      for (int c = 0; c < 4; ++c) sums[h][c] *= rs;
    }
#pragma unroll 8
    for (int j = 0; j < tile_len; ++j) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      const auto raw64 = __builtin_amdgcn_raw_buffer_load_b64(
          v_rsrc, sh_voff[j] + static_cast<uint32_t>(chan0 * 2), 0, 0);
      const __half2* h2 = reinterpret_cast<const __half2*>(&raw64);
#else
      uint2 bits = *reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint8_t*>(v_cache) + sh_voff[j] + chan0 * 2);
      const __half2* h2 = reinterpret_cast<const __half2*>(&bits);
#endif
      float2 v01 = __half22float2(h2[0]);
      float2 v23 = __half22float2(h2[1]);
      float4 p4 = *reinterpret_cast<const float4*>(&sh_score[j][head0]);
      sums[0][0] = fmaf(v01.x, p4.x, sums[0][0]); sums[0][1] = fmaf(v01.y, p4.x, sums[0][1]);
      sums[0][2] = fmaf(v23.x, p4.x, sums[0][2]); sums[0][3] = fmaf(v23.y, p4.x, sums[0][3]);
      sums[1][0] = fmaf(v01.x, p4.y, sums[1][0]); sums[1][1] = fmaf(v01.y, p4.y, sums[1][1]);
      sums[1][2] = fmaf(v23.x, p4.y, sums[1][2]); sums[1][3] = fmaf(v23.y, p4.y, sums[1][3]);
      sums[2][0] = fmaf(v01.x, p4.z, sums[2][0]); sums[2][1] = fmaf(v01.y, p4.z, sums[2][1]);
      sums[2][2] = fmaf(v23.x, p4.z, sums[2][2]); sums[2][3] = fmaf(v23.y, p4.z, sums[2][3]);
      sums[3][0] = fmaf(v01.x, p4.w, sums[3][0]); sums[3][1] = fmaf(v01.y, p4.w, sums[3][1]);
      sums[3][2] = fmaf(v23.x, p4.w, sums[3][2]); sums[3][3] = fmaf(v23.y, p4.w, sums[3][3]);
    }
  }

  if ((t & 15) == 0) {
    sh_rescale[t >> 4] = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
  }
  local_sync();
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float inv_l = sh_rescale[head0 + h];
    *reinterpret_cast<float4*>(out + (static_cast<size_t>(t_tok) * H + head0 + h) * D + chan0) =
        make_float4(sums[h][0] * inv_l, sums[h][1] * inv_l, sums[h][2] * inv_l, sums[h][3] * inv_l);
  }
}

// ---------- Warp-Parallel MoE Router (512 experts, sigmoid + score bias, top-10, norm * 3.16) ----------
__global__ void __launch_bounds__(256)
k_moe_route_topk(const float* __restrict__ logits,
                 const float* __restrict__ bias,
                 bool bias_on_logits, float w_scale, bool norm_w,
                 int32_t* __restrict__ out_ids,
                 float* __restrict__ out_weights,
                 int n_experts, int k_used) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;
  const float* lrow = logits + static_cast<size_t>(t) * n_experts;

  __shared__ float sh_prob[512];
  __shared__ float sh_sel[512];
  __shared__ float sh_wv[8];
  __shared__ int   sh_wi[8];
  __shared__ float sh_sum;

  for (int e = tid; e < n_experts; e += 256) {
    float z = lrow[e];
    float b = bias ? bias[e] : 0.0f;
    float p = 1.0f / (1.0f + __expf(-(bias_on_logits ? (z + b) : z)));
    sh_prob[e] = p;
    sh_sel[e]  = bias_on_logits ? p : (p + b);
  }
  if (tid == 0) sh_sum = 0.0f;
  __syncthreads();

  int32_t* dst_i = out_ids + static_cast<size_t>(t) * k_used;
  float*   dst_w = out_weights + static_cast<size_t>(t) * k_used;

  for (int k = 0; k < k_used; ++k) {
    float bv = -INFINITY;
    int   be = 0;
    for (int e = tid; e < n_experts; e += 256) {
      float v = sh_sel[e];
      if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor(bv, off, 32);
      int   oe = __shfl_xor(be, off, 32);
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (lane == 0) {
      sh_wv[wave] = bv;
      sh_wi[wave] = be;
    }
    __syncthreads();
    if (tid == 0) {
      float best_v = sh_wv[0];
      int   best_e = sh_wi[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (sh_wv[w] > best_v || (sh_wv[w] == best_v && sh_wi[w] < best_e)) {
          best_v = sh_wv[w];
          best_e = sh_wi[w];
        }
      }
      dst_i[k] = best_e;
      float pw = sh_prob[best_e];
      dst_w[k] = pw;
      sh_sum += pw;
      sh_sel[best_e] = -INFINITY;
    }
    __syncthreads();
  }

  if (tid < k_used) {
    if (norm_w) {
      float denom = fmaxf(sh_sum, 6.103515625e-5f);
      dst_w[tid] *= (w_scale / denom);
    } else if (w_scale != 1.0f) {
      dst_w[tid] *= w_scale;
    }
  }
}

// ---------- Native MXFP4 x Q8_1 Fused Latent MoE Kernels! ----------
// Exact block_mxfp4 dot product with BlockQ8_1 using hardware v_perm_b32 + sdot4 on gfx1151!
__device__ __forceinline__ float dot_mxfp4_q8_1(const BlockMxfp4& wb, const BlockQ8_1& xb) {
  int isum = 0;
  const int* xq = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t raw = static_cast<uint32_t>(wb.qs[4 * i + 0]) |
                   (static_cast<uint32_t>(wb.qs[4 * i + 1]) << 8) |
                   (static_cast<uint32_t>(wb.qs[4 * i + 2]) << 16) |
                   (static_cast<uint32_t>(wb.qs[4 * i + 3]) << 24);
    int lo = d_e2m1_i8(raw & 0x0F0F0F0Fu);
    int hi = d_e2m1_i8((raw >> 4) & 0x0F0F0F0Fu);
    isum = d_sdot4(lo, xq[i],     isum);
    isum = d_sdot4(hi, xq[i + 4], isum);
  }
  return static_cast<float>(isum) * (d_e8m0_to_fp32_half(wb.e) * d_f16_to_f32(xb.d));
}

// Fused Up-Projection + tanh-clamped relu^2:
// Half-wave (16 lanes/row -> 2 rows/wave32 -> 8 rows/block): eliminates 8/32 idle lanes at lat_dim=768 (nb=24)!
// Grid: (ceil(ff_dim / 8), k_used, n_tokens), Block: 128 threads (4 waves of 32)
__global__ void __launch_bounds__(128)
k_moe_mxfp4_up_act(const BlockQ8_1* __restrict__ lat_q8,
                   const BlockMxfp4* __restrict__ w_up_exps,
                   const int32_t* __restrict__ ids,
                   float* __restrict__ out_h,
                   int k_used, int ff_dim, int lat_dim, float relu_clamp) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int sub  = lane >> 4;  // 0 or 1 (2 rows per wave32!)
  int hl   = lane & 15;  // 0..15 (16 lanes per row)
  int row  = blockIdx.x * 8 + wave * 2 + sub;
  int slot = blockIdx.y;
  int tok  = blockIdx.z;
  if (row >= ff_dim) return;

  int nb = lat_dim >> 5;  // 24 for lat_dim=768
  int exp_id = ids[tok * k_used + slot];
  const BlockMxfp4* w_row = w_up_exps + (static_cast<size_t>(exp_id) * ff_dim + row) * nb;
  const BlockQ8_1*  x_row = lat_q8 + static_cast<size_t>(tok) * nb;

  float acc = 0.0f;
  for (int b = hl; b < nb; b += 16) {
    acc += dot_mxfp4_q8_1(w_row[b], x_row[b]);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (hl == 0) {
    out_h[(static_cast<size_t>(tok) * k_used + slot) * ff_dim + row] = d_relu_tanh_sqr(acc, relu_clamp);
  }
}

// Fused Down-Projection + Weighted Reduction over top-K experts:
// Grid: (ceil(lat_dim / 4), n_tokens), Block: 128 threads (4 waves -> 4 output latent dims/block)
// Each wave accumulates weighted sum across all k_used=10 active experts -> ZERO intermediate buffer!
__global__ void __launch_bounds__(128)
k_moe_mxfp4_down_reduce(const BlockQ8_1* __restrict__ h_q8,
                        const BlockMxfp4* __restrict__ w_down_exps,
                        const int32_t* __restrict__ ids,
                        const float* __restrict__ weights,
                        float* __restrict__ out_lat,
                        int k_used, int lat_dim, int ff_dim) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  int tok  = blockIdx.y;
  if (row >= lat_dim) return;

  int nb = ff_dim >> 5;  // 128 for ff_dim=4096 -> 4 blocks per lane!
  float total = 0.0f;
  for (int slot = 0; slot < k_used; ++slot) {
    int exp_id = ids[tok * k_used + slot];
    float w_s  = weights[tok * k_used + slot];
    const BlockMxfp4* w_row = w_down_exps + (static_cast<size_t>(exp_id) * lat_dim + row) * nb;
    const BlockQ8_1*  x_row = h_q8 + (static_cast<size_t>(tok) * k_used + slot) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
      acc += dot_mxfp4_q8_1(w_row[b], x_row[b]);
    }
    total += w_s * warp_reduce_sum32(acc);
  }
  if (lane == 0) {
    out_lat[static_cast<size_t>(tok) * lat_dim + row] = total;
  }
}

// ---------- Grouped-Expert MXFP4 iu8 WMMA MoE Prefill (batch=1024..2048, ZERO dequant buffer!) ----------
__global__ void k_moe_count(const int32_t* __restrict__ ids, int32_t* __restrict__ exp_cnt, int n_pairs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_pairs) if (ids[i] >= 0) atomicAdd(&exp_cnt[ids[i]], 1);
}

template <int BN>
__global__ void __launch_bounds__(512)
k_moe_prefix_tiles(const int32_t* __restrict__ exp_cnt,
                   int32_t* __restrict__ exp_off,
                   int32_t* __restrict__ exp_cur,
                   int32_t* __restrict__ tile_exp,
                   int32_t* __restrict__ tile_off,
                   int32_t* __restrict__ tile_cnt,
                   int32_t* __restrict__ total_tiles,
                   int n_experts) {
  int e = threadIdx.x;
  __shared__ int sh_cnt[512];
  __shared__ int sh_off[512];
  __shared__ int sh_tbase[512];
  __shared__ int sh_ntiles[512];

  int c = (e < n_experts) ? exp_cnt[e] : 0;
  sh_cnt[e] = c;
  sh_ntiles[e] = (c + BN - 1) / BN;
  __syncthreads();

  if (e == 0) {
    int off = 0, tbase = 0;
    for (int i = 0; i < n_experts; ++i) {
      sh_off[i] = off;
      sh_tbase[i] = tbase;
      off += sh_cnt[i];
      tbase += sh_ntiles[i];
    }
    total_tiles[0] = tbase;
  }
  __syncthreads();

  if (e < n_experts) {
    int off = sh_off[e];
    exp_off[e] = off;
    exp_cur[e] = off;
    int nt = sh_ntiles[e];
    int tb = sh_tbase[e];
    for (int t = 0; t < nt; ++t) {
      int rem = c - t * BN;
      tile_exp[tb + t] = e;
      tile_off[tb + t] = off + t * BN;
      tile_cnt[tb + t] = (rem > BN) ? BN : rem;
    }
  }
}

// Scatter lat_q8[tok] into contiguous sorted_lat_q8[pos] and record deterministic unsort_pos[pair] = pos!
__global__ void __launch_bounds__(32)
k_moe_scatter_lat_q8(const int32_t* __restrict__ ids,
                     const BlockQ8_1* __restrict__ lat_q8,
                     int32_t* __restrict__ exp_cur,
                     int32_t* __restrict__ unsort_pos,
                     BlockQ8_1* __restrict__ sorted_lat_q8,
                     int k_used, int nb_lat) {
  int p    = blockIdx.x;   // 0 .. n_tokens*k_used - 1
  int lane = threadIdx.x;  // 0..31
  int tok  = p / k_used;
  int pos  = 0;
  if (lane == 0) {
    int exp_id = ids[p];
    pos = atomicAdd(&exp_cur[exp_id], 1);
    unsort_pos[p] = pos;
  }
  pos = __shfl(pos, 0, 32);
  for (int b = lane; b < nb_lat; b += 32) {
    sorted_lat_q8[static_cast<size_t>(pos) * nb_lat + b] = lat_q8[static_cast<size_t>(tok) * nb_lat + b];
  }
}

// Double-Buffered Grouped-Expert MXFP4 x Q8_1 iu8 WMMA (EBM=256, BN=64, BK=64, 8 waves=256 threads, 55 KB LDS)!
// Uses hardware v_perm_b32 e2m1_i8 decode + optional fused ACT + BlockQ8_1 requantization straight into out_q8!
__global__ void __launch_bounds__(256)
k_moe_grouped_mxfp4_wmma(const BlockQ8_1* __restrict__ x_sorted,
                         const BlockMxfp4* __restrict__ w_exps,
                         const int32_t* __restrict__ tile_exp,
                         const int32_t* __restrict__ tile_off,
                         const int32_t* __restrict__ tile_cnt,
                         const int32_t* __restrict__ total_tiles,
                         float* __restrict__ out_sorted,
                         BlockQ8_1* __restrict__ out_q8,
                         int M, int K, bool apply_act, float relu_clamp) {
  int tile_id = blockIdx.y;
  if (tile_id >= total_tiles[0]) return;

  int tid    = threadIdx.x;
  int wave   = tid >> 5;   // 0..7 (32 M-rows/wave -> 256 M-rows/block!)
  int lane   = tid & 31;
  int lane16 = lane & 15;
  int half   = lane >> 4;

  int exp_id = tile_exp[tile_id];
  int t_off  = tile_off[tile_id];
  int t_cnt  = tile_cnt[tile_id];
  int m_base = blockIdx.x * 256;
  int nb     = K >> 5;  // always even (24 for 768, 128 for 4096)
  int n_nt   = (t_cnt + 15) >> 4;  // 1..4 active 16-col tiles!

  const BlockMxfp4* W_exp = w_exps + static_cast<size_t>(exp_id) * M * nb;

  // 55 KB double-buffered LDS: W[2][256][5 uint4] = 40 KB, X[2][64][5 uint4] = 10 KB, scales = 5 KB
  __shared__ uint4 sh_w[2][256][5];
  __shared__ float sh_wd[2][2][256];
  __shared__ uint4 sh_x[2][64][5];
  __shared__ float sh_xd[2][2][64];

  float acc[2][4][8];
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int in = 0; in < 4; ++in)
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[im][in][k] = 0.0f;

  int r_g = m_base + tid;
  int x_cl = tid & 63;
  int x_ks = tid >> 6;  // 0 or 1 for tid < 128

  auto decode_mxfp4 = [&](const BlockMxfp4& wb, uint4& w0, uint4& w1, float& wd) {
    wd = d_e8m0_to_fp32_half(wb.e);
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t raw = static_cast<uint32_t>(wb.qs[4 * i + 0]) |
                     (static_cast<uint32_t>(wb.qs[4 * i + 1]) << 8) |
                     (static_cast<uint32_t>(wb.qs[4 * i + 2]) << 16) |
                     (static_cast<uint32_t>(wb.qs[4 * i + 3]) << 24);
      lo[i] = static_cast<uint32_t>(d_e2m1_i8(raw & 0x0F0F0F0Fu));
      hi[i] = static_cast<uint32_t>(d_e2m1_i8((raw >> 4) & 0x0F0F0F0Fu));
    }
    w0 = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    w1 = make_uint4(hi[0], hi[1], hi[2], hi[3]);
  };

  auto load_stage = [&](int kb0,
                        uint4& w00, uint4& w01, float& wd0,
                        uint4& w10, uint4& w11, float& wd1,
                        uint4& x0,  uint4& x1,  float& xd) {
    if (r_g < M) {
      const BlockMxfp4* wr = W_exp + static_cast<size_t>(r_g) * nb + kb0;
      decode_mxfp4(wr[0], w00, w01, wd0);
      if (kb0 + 1 < nb) {
        decode_mxfp4(wr[1], w10, w11, wd1);
      } else {
        w10 = make_uint4(0, 0, 0, 0); w11 = make_uint4(0, 0, 0, 0); wd1 = 0.0f;
      }
    } else {
      w00 = make_uint4(0, 0, 0, 0); w01 = make_uint4(0, 0, 0, 0); wd0 = 0.0f;
      w10 = make_uint4(0, 0, 0, 0); w11 = make_uint4(0, 0, 0, 0); wd1 = 0.0f;
    }
    if (tid < 128) {
      int kb_x = kb0 + x_ks;
      if (x_cl < t_cnt && kb_x < nb) {
        const BlockQ8_1& xb = x_sorted[static_cast<size_t>(t_off + x_cl) * nb + kb_x];
        const int* xp = reinterpret_cast<const int*>(xb.qs);
        x0 = make_uint4(xp[0], xp[1], xp[2], xp[3]);
        x1 = make_uint4(xp[4], xp[5], xp[6], xp[7]);
        xd = d_f16_to_f32(xb.d);
      } else {
        x0 = make_uint4(0, 0, 0, 0); x1 = make_uint4(0, 0, 0, 0); xd = 0.0f;
      }
    }
  };

  uint4 pw00, pw01, pw10, pw11, px0, px1;
  float pwd0, pwd1, pxd;
  load_stage(0, pw00, pw01, pwd0, pw10, pw11, pwd1, px0, px1, pxd);
  sh_w[0][tid][0] = pw00; sh_w[0][tid][1] = pw01; sh_wd[0][0][tid] = pwd0;
  sh_w[0][tid][2] = pw10; sh_w[0][tid][3] = pw11; sh_wd[0][1][tid] = pwd1;
  if (tid < 128) {
    sh_x[0][x_cl][x_ks * 2 + 0] = px0;
    sh_x[0][x_cl][x_ks * 2 + 1] = px1;
    sh_xd[0][x_ks][x_cl]        = pxd;
  }
  __syncthreads();

  int buf = 0;
  for (int kb0 = 0; kb0 < nb; kb0 += 2) {
    bool has_next = (kb0 + 2 < nb);
    if (has_next) {
      load_stage(kb0 + 2, pw00, pw01, pwd0, pw10, pw11, pwd1, px0, px1, pxd);
    }

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      i32x4_t a_lo[2], a_hi[2];
      float wd_v[2][8];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        int rl = wave * 32 + im * 16 + lane16;
        uint4 u0 = sh_w[buf][rl][s * 2 + 0];
        uint4 u1 = sh_w[buf][rl][s * 2 + 1];
        a_lo[im] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        a_hi[im] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        int rb = wave * 32 + im * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) wd_v[im][k] = sh_wd[buf][s][rb + (2 * k + half)];
      }

      for (int in = 0; in < n_nt; ++in) {
        int cl = in * 16 + lane16;
        uint4 u0 = sh_x[buf][cl][s * 2 + 0];
        uint4 u1 = sh_x[buf][cl][s * 2 + 1];
        i32x4_t b_lo = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        i32x4_t b_hi = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
        float xd = sh_xd[buf][s][cl];
#pragma unroll
        for (int im = 0; im < 2; ++im) {
          i32x8_t isum = {0, 0, 0, 0, 0, 0, 0, 0};
#if !defined(__gfx1200__) && !defined(__gfx1201__)
          isum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo[im], true, b_lo, isum, false);
          isum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi[im], true, b_hi, isum, false);
#endif
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[im][in][k] += static_cast<float>(isum[k]) * (wd_v[im][k] * xd);
          }
        }
      }
    }

    if (has_next) {
      int nbuf = buf ^ 1;
      sh_w[nbuf][tid][0] = pw00; sh_w[nbuf][tid][1] = pw01; sh_wd[nbuf][0][tid] = pwd0;
      sh_w[nbuf][tid][2] = pw10; sh_w[nbuf][tid][3] = pw11; sh_wd[nbuf][1][tid] = pwd1;
      if (tid < 128) {
        sh_x[nbuf][x_cl][x_ks * 2 + 0] = px0;
        sh_x[nbuf][x_cl][x_ks * 2 + 1] = px1;
        sh_xd[nbuf][x_ks][x_cl]        = pxd;
      }
      __syncthreads();
      buf = nbuf;
    }
  }

  int r_wave = m_base + wave * 32;
  if (apply_act && out_q8 != nullptr && (r_wave + 32 <= M)) {
    // Fused ACT + BlockQ8_1 requantization directly into out_q8 (0 F32 write, 0 k_quantize_q8_1 launch!)
    int nb_out = M >> 5;
    int b_idx  = r_wave >> 5;
    for (int in = 0; in < n_nt; ++in) {
      int cl = in * 16 + lane16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float v = d_relu_tanh_sqr(acc[im][in][k], relu_clamp);
          vals[im * 8 + k] = v;
          amax = fmaxf(amax, v);
        }
      }
      amax = fmaxf(amax, d_lane_xor<16>(amax));
      if (cl < t_cnt) {
        float d  = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        BlockQ8_1* qb = out_q8 + static_cast<size_t>(t_off + cl) * nb_out + b_idx;
        if (half == 0) {
          qb->d = d_f32_to_f16(d);
          qb->s = 0;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int qi = max(-127, min(127, __float2int_rn(vals[i] * id)));
          qb->qs[2 * i + half] = static_cast<int8_t>(qi);
        }
      }
    }
    return;
  }

  for (int in = 0; in < n_nt; ++in) {
    int cl = in * 16 + lane16;
    if (cl < t_cnt) {
      float* dst = out_sorted + static_cast<size_t>(t_off + cl) * M;
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        int r_base = r_wave + im * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          int row = r_base + d_wmma_row(k, half);
          if (row < M) {
            float v = acc[im][in][k];
            if (apply_act) v = d_relu_tanh_sqr(v, relu_clamp);
            dst[row] = v;
          }
        }
      }
    }
  }
}

// Deterministic, zero-atomicAdd weighted reduction across k_used=10 slots in exact slot order!
__global__ void __launch_bounds__(256)
k_moe_grouped_reduce(const float* __restrict__ sorted_lat_out,
                     const int32_t* __restrict__ unsort_pos,
                     const float* __restrict__ exp_weights,
                     float* __restrict__ out_lat,
                     int k_used, int lat_dim) {
  int r   = blockIdx.x * blockDim.x + threadIdx.x;
  int tok = blockIdx.y;
  if (r >= lat_dim) return;
  float total = 0.0f;
  int base = tok * k_used;
  for (int s = 0; s < k_used; ++s) {
    int pos = unsort_pos[base + s];
    if (pos < 0) continue;
    total += exp_weights[base + s] * sorted_lat_out[static_cast<size_t>(pos) * lat_dim + r];
  }
  out_lat[static_cast<size_t>(tok) * lat_dim + r] = total;
}

// ==================== Step 3.4B: Planar Q8 + Planar MXFP4 (Coalesced uint4, Zero-Spill Double-Buffered WMMA!) ====================

__device__ __forceinline__ int d_slot_of(int r) {
  return ((r & 1) << 4) | (r >> 1);
}

__global__ void __launch_bounds__(256)
k_repack_bf16_to_planar_q8(const uint16_t* __restrict__ src,
                           int8_t* __restrict__ dst_w,
                           uint16_t* __restrict__ dst_sc,
                           int rows, int cols, int stride) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x;
  int kb   = blockIdx.y * 8 + wave;
  int nb   = cols >> 5;
  if (kb >= nb || row >= rows) return;

  int c = (kb << 5) + lane;
  float v = d_bf16_to_f32(src[static_cast<size_t>(row) * cols + c]);
  float amax = warp_reduce_max32(fabsf(v));
  uint16_t s_bf = d_f32_to_bf16(amax / 127.0f);
  float sf = d_bf16_to_f32(s_bf);
  int q = (sf > 0.0f) ? max(-127, min(127, __float2int_rn(v / sf))) : 0;
  dst_w[static_cast<size_t>(row) * stride + c] = static_cast<int8_t>(q);
  if (lane == 0) {
    dst_sc[(static_cast<size_t>(row >> 5) * nb + kb) * 32 + d_slot_of(row & 31)] = s_bf;
  }
}

// Load-time BF16 -> PlanarIq4Nl repack (least-squares scale refinement, 16B packed nibbles + swizzled BF16 scales!)
__global__ void __launch_bounds__(256)
k_repack_bf16_to_planar_iq4(const uint16_t* __restrict__ src,
                            uint8_t* __restrict__ dst_w,
                            uint16_t* __restrict__ dst_sc,
                            int rows, int cols, int stride) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x;
  int kb   = blockIdx.y * 8 + wave;
  int nb   = cols >> 5;
  if (kb >= nb || row >= rows) return;

  int c = (kb << 5) + lane;
  float v = d_bf16_to_f32(src[static_cast<size_t>(row) * cols + c]);
  float amax = warp_reduce_max32(fabsf(v));
  // Initial scale from signed extremal value (matches k_repack_bf16_to_iq4_nl)
  float max_signed = (fabsf(v) == amax) ? v : 0.0f;
  float ms_pos = warp_reduce_max32(max_signed);
  float ms_neg = -warp_reduce_max32(-max_signed);
  float max_v = (fabsf(ms_pos) >= fabsf(ms_neg)) ? ms_pos : ms_neg;
  float d = (max_v != 0.0f) ? (max_v / -127.0f) : 0.0f;
  if (d < 0.0f) d = -d;

  int best_idx = 0;
  for (int iter = 0; iter < 2; ++iter) {
    float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
    best_idx = (d != 0.0f) ? d_best_iq4nl_idx(v * inv_d) : 8;
    float qv = static_cast<float>(d_kvalues_iq4nl[best_idx]);
    float num = warp_reduce_sum32(v * qv);
    float den = warp_reduce_sum32(qv * qv);
    if (den > 0.0f) d = num / den;
  }
  uint16_t s_bf = d_f32_to_bf16(d);
  float sf = d_bf16_to_f32(s_bf);
  best_idx = (sf != 0.0f) ? d_best_iq4nl_idx(v / sf) : 8;

  // Pack lo (lane 0..15) + hi (lane 16..31) via permlanex16!
  int other = __builtin_amdgcn_permlanex16(best_idx, best_idx, 0x76543210u, 0xfedcba98u, false, false);
  if (lane < 16) {
    dst_w[static_cast<size_t>(row) * stride + (kb << 4) + lane] =
        static_cast<uint8_t>((best_idx & 0xF) | ((other & 0xF) << 4));
  }
  if (lane == 0) {
    dst_sc[(static_cast<size_t>(row >> 5) * nb + kb) * 32 + d_slot_of(row & 31)] = s_bf;
  }
}

__global__ void __launch_bounds__(256)
k_repack_mxfp4_to_planar(const BlockMxfp4* __restrict__ src,
                         uint8_t* __restrict__ dst_w,
                         uint8_t* __restrict__ dst_sc,
                         int n_experts, int rows, int cols, int stride) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int er   = blockIdx.x;  // 0 .. n_experts * rows - 1
  int kb   = blockIdx.y * 8 + wave;
  int nb   = cols >> 5;
  if (kb >= nb || er >= n_experts * rows) return;

  int e   = er / rows;
  int row = er - e * rows;
  const BlockMxfp4& sb = src[static_cast<size_t>(er) * nb + kb];
  if (lane < 16) {
    dst_w[static_cast<size_t>(er) * stride + (kb << 4) + lane] = sb.qs[lane];
  }
  if (lane == 0) {
    size_t g_idx = (static_cast<size_t>(e) * (rows >> 5) + (row >> 5)) * nb + kb;
    dst_sc[g_idx * 32 + d_slot_of(row & 31)] = sb.e;
  }
}

__global__ void __launch_bounds__(256)
k_quant_planar_q8(const float* __restrict__ x,
                  int8_t* __restrict__ out_i8,
                  float* __restrict__ out_sc,
                  int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int kb   = blockIdx.x * 8 + wave;
  int tok  = blockIdx.y;
  int nb   = K >> 5;
  if (kb >= nb) return;

  int c = (kb << 5) + lane;
  float v = x[static_cast<size_t>(tok) * K + c];
  float amax = warp_reduce_max32(fabsf(v));
  float d = amax / 127.0f;
  float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
  int q = max(-127, min(127, __float2int_rn(v * id)));
  out_i8[static_cast<size_t>(tok) * K + c] = static_cast<int8_t>(q);
  if (lane == 0) out_sc[static_cast<size_t>(tok) * nb + kb] = d;
}

// Register-resident zero-LDS HC Read/MixWrite + RMSNorm + PlanarActQ8 (100% coalesced, 0 LDS sh_v!)
template <bool DO_MIX, bool DO_PAIR, bool BF16_STREAMS, bool WRITE_Q8>
__global__ void __launch_bounds__(256)
k_hc_fused_dual_q8(void* __restrict__ streams_raw,
                   const float* __restrict__ mix,
                   const float* __restrict__ w_write,
                   const float* __restrict__ update,
                   const float* __restrict__ update_extra,
                   const float* __restrict__ w_read_a,
                   const float* __restrict__ norm_a,
                   float* __restrict__ out_a_f32,
                   int8_t* __restrict__ out_a_i8,
                   float* __restrict__ out_a_sc,
                   BlockQ8_1* __restrict__ out_a_q8,
                   const float* __restrict__ w_read_b,
                   const float* __restrict__ norm_b,
                   float* __restrict__ out_b_f32,
                   int8_t* __restrict__ out_b_i8,
                   float* __restrict__ out_b_sc,
                   BlockQ8_1* __restrict__ out_b_q8,
                   int n_embd, float eps) {
  int t    = blockIdx.x;
  int tid  = threadIdx.x;
  int wave = tid >> 5;
  int lane = tid & 31;
  int nb   = n_embd >> 5;  // <= 128 (16 blocks/wave)

  using StreamT = std::conditional_t<BF16_STREAMS, uint16_t, float>;
  StreamT* s0 = static_cast<StreamT*>(streams_raw) + static_cast<size_t>(t) * 3 * n_embd;
  StreamT* s1 = s0 + n_embd;
  StreamT* s2 = s1 + n_embd;
  const float* upd = DO_MIX ? (update + static_cast<size_t>(t) * n_embd) : nullptr;
  const float* upd_ex = (DO_MIX && update_extra != nullptr) ? (update_extra + static_cast<size_t>(t) * n_embd) : nullptr;

  float m00 = 0, m01 = 0, m02 = 0, m10 = 0, m11 = 0, m12 = 0, m20 = 0, m21 = 0, m22 = 0;
  float ww0 = 0, ww1 = 0, ww2 = 0;
  if constexpr (DO_MIX) {
    m00 = mix[0]; m01 = mix[1]; m02 = mix[2];
    m10 = mix[3]; m11 = mix[4]; m12 = mix[5];
    m20 = mix[6]; m21 = mix[7]; m22 = mix[8];
    ww0 = w_write[0]; ww1 = w_write[1]; ww2 = w_write[2];
  }
  float wa0 = w_read_a[0], wa1 = w_read_a[1], wa2 = w_read_a[2];
  float wb0 = 0, wb1 = 0, wb2 = 0;
  if constexpr (DO_PAIR) {
    wb0 = w_read_b[0]; wb1 = w_read_b[1]; wb2 = w_read_b[2];
  }

  float va[16];
  float vb[16];
  float sum_a = 0.0f;
  float sum_b = 0.0f;

  int n_iter = (nb + 7) >> 3;  // 12 for 3072, 16 for 4096
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (i < n_iter) {
      int b = wave + (i << 3);
      if (b < nb) {
        int j = (b << 5) + lane;
        float x0, x1, x2;
        if constexpr (BF16_STREAMS) {
          x0 = d_bf16_to_f32(s0[j]);
          x1 = d_bf16_to_f32(s1[j]);
          x2 = d_bf16_to_f32(s2[j]);
        } else {
          x0 = s0[j]; x1 = s1[j]; x2 = s2[j];
        }
        if constexpr (DO_MIX) {
          float u = upd[j] + (upd_ex ? upd_ex[j] : 0.0f);
          float y0 = m00 * x0 + m01 * x1 + m02 * x2 + ww0 * u;
          float y1 = m10 * x0 + m11 * x1 + m12 * x2 + ww1 * u;
          float y2 = m20 * x0 + m21 * x1 + m22 * x2 + ww2 * u;
          if constexpr (BF16_STREAMS) {
            uint16_t b0 = d_f32_to_bf16(y0);
            uint16_t b1 = d_f32_to_bf16(y1);
            uint16_t b2 = d_f32_to_bf16(y2);
            s0[j] = b0; s1[j] = b1; s2[j] = b2;
            x0 = d_bf16_to_f32(b0); x1 = d_bf16_to_f32(b1); x2 = d_bf16_to_f32(b2);
          } else {
            s0[j] = y0; s1[j] = y1; s2[j] = y2;
            x0 = y0; x1 = y1; x2 = y2;
          }
        }
        float a = wa0 * x0 + wa1 * x1 + wa2 * x2;
        va[i] = a;
        sum_a += a * a;
        if constexpr (DO_PAIR) {
          float bv = wb0 * x0 + wb1 * x1 + wb2 * x2;
          vb[i] = bv;
          sum_b += bv * bv;
        }
      }
    }
  }

  __shared__ float smem_a[8];
  __shared__ float smem_b[8];
  float wsa = warp_reduce_sum32(sum_a);
  if (lane == 0) smem_a[wave] = wsa;
  if constexpr (DO_PAIR) {
    float wsb = warp_reduce_sum32(sum_b);
    if (lane == 0) smem_b[wave] = wsb;
  }
  d_local_sync();
  if (tid < 32) {
    float ta = warp_reduce_sum32((tid < 8) ? smem_a[tid] : 0.0f);
    if (tid == 0) smem_a[0] = rsqrtf(ta / static_cast<float>(n_embd) + eps);
    if constexpr (DO_PAIR) {
      float tb = warp_reduce_sum32((tid < 8) ? smem_b[tid] : 0.0f);
      if (tid == 0) smem_b[0] = rsqrtf(tb / static_cast<float>(n_embd) + eps);
    }
  }
  d_local_sync();

  float inv_a = smem_a[0];
  float*     da_f32 = out_a_f32 ? (out_a_f32 + static_cast<size_t>(t) * n_embd) : nullptr;
  int8_t*    da_i8  = WRITE_Q8 ? (out_a_i8 + static_cast<size_t>(t) * n_embd) : nullptr;
  float*     da_sc  = WRITE_Q8 ? (out_a_sc + static_cast<size_t>(t) * nb) : nullptr;
  BlockQ8_1* da_q8  = (WRITE_Q8 && out_a_q8) ? (out_a_q8 + static_cast<size_t>(t) * nb) : nullptr;

  float inv_b = 0.0f;
  float*     db_f32 = nullptr;
  int8_t*    db_i8  = nullptr;
  float*     db_sc  = nullptr;
  BlockQ8_1* db_q8  = nullptr;
  if constexpr (DO_PAIR) {
    inv_b  = smem_b[0];
    db_f32 = out_b_f32 ? (out_b_f32 + static_cast<size_t>(t) * n_embd) : nullptr;
    if constexpr (WRITE_Q8) {
      db_i8  = out_b_i8 + static_cast<size_t>(t) * n_embd;
      db_sc  = out_b_sc + static_cast<size_t>(t) * nb;
      db_q8  = out_b_q8 ? (out_b_q8 + static_cast<size_t>(t) * nb) : nullptr;
    }
  }

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (i < n_iter) {
      int b = wave + (i << 3);
      if (b < nb) {
        int j = (b << 5) + lane;
        {
          float val = va[i] * inv_a * norm_a[j];
          if (da_f32) da_f32[j] = val;
          if constexpr (WRITE_Q8) {
            float amax = warp_reduce_max32(fabsf(val));
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int qi = max(-127, min(127, __float2int_rn(val * id)));
            da_i8[j] = static_cast<int8_t>(qi);
            if (lane == 0) da_sc[b] = d;
            if (da_q8 != nullptr) {
              float sum_q = warp_reduce_sum32(static_cast<float>(qi));
              BlockQ8_1* qb = da_q8 + b;
              qb->qs[lane] = static_cast<int8_t>(qi);
              if (lane == 0) {
                qb->d = d_f32_to_f16(d);
                qb->s = d_f32_to_f16(d * sum_q);
              }
            }
          }
        }
        if constexpr (DO_PAIR) {
          float val = vb[i] * inv_b * norm_b[j];
          if (db_f32) db_f32[j] = val;
          if constexpr (WRITE_Q8) {
            float amax = warp_reduce_max32(fabsf(val));
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int qi = max(-127, min(127, __float2int_rn(val * id)));
            db_i8[j] = static_cast<int8_t>(qi);
            if (lane == 0) db_sc[b] = d;
            if (db_q8 != nullptr) {
              float sum_q = warp_reduce_sum32(static_cast<float>(qi));
              BlockQ8_1* qb = db_q8 + b;
              qb->qs[lane] = static_cast<int8_t>(qi);
              if (lane == 0) {
                qb->d = d_f32_to_f16(d);
                qb->s = d_f32_to_f16(d * sum_q);
              }
            }
          }
        }
      }
    }
  }
}

// Direct F32 x BF16 Small-M Pair kernel (M_a + M_b <= 128): reads X_f32 ONCE in L1, 0 f32->bf16 cast, 0 hipBLAS!
__global__ void __launch_bounds__(256)
k_linear_bf16_small_m_pair(const uint16_t* __restrict__ Wa,
                           const uint16_t* __restrict__ Wb,
                           const float* __restrict__ X,
                           float* __restrict__ out_a,
                           float* __restrict__ out_b,
                           int Ma, int Mb, int K) {
  int tok  = blockIdx.x;
  int wave = threadIdx.x >> 5;  // 0..7
  int lane = threadIdx.x & 31;
  int mtot = Ma + Mb;

  const uint16_t* wptr[16];
  int ridx[16];
  int nr = 0;
  for (int r = wave; r < mtot && nr < 16; r += 8) {
    ridx[nr] = r;
    wptr[nr] = (r < Ma) ? (Wa + static_cast<size_t>(r) * K)
                        : (Wb + static_cast<size_t>(r - Ma) * K);
    ++nr;
  }
  if (nr == 0) return;

  float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const float4* xp = reinterpret_cast<const float4*>(X + static_cast<size_t>(tok) * K);
  int k4_end = K >> 2;
  for (int k4 = lane; k4 < k4_end; k4 += 32) {
    float4 xv = xp[k4];
    int k0 = k4 << 2;
    for (int i = 0; i < nr; ++i) {
      uint2 w2 = *reinterpret_cast<const uint2*>(wptr[i] + k0);
      acc[i] += d_bf16_to_f32(w2.x & 0xFFFFu) * xv.x
              + d_bf16_to_f32(w2.x >> 16)     * xv.y
              + d_bf16_to_f32(w2.y & 0xFFFFu) * xv.z
              + d_bf16_to_f32(w2.y >> 16)     * xv.w;
    }
  }
  for (int i = 0; i < nr; ++i) {
    float v = warp_reduce_sum32(acc[i]);
    if (lane == 0) {
      int r = ridx[i];
      if (r < Ma) out_a[static_cast<size_t>(tok) * Ma + r] = v;
      else        out_b[static_cast<size_t>(tok) * Mb + (r - Ma)] = v;
    }
  }
}

// Coalesced Multi-Column PlanarQ8 GEMV (N=1..8, Cols=1|2, fused ACT, streaming raw_buffer_load_b128 aux=6)!
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
template <int NT, int COLS, bool ACT>
__global__ void __launch_bounds__(128)
k_gemv_planar_q8_mc(const int8_t* __restrict__ W,
                    const uint16_t* __restrict__ Wsc,
                    int stride,
                    const int8_t* __restrict__ X,
                    const float* __restrict__ Xsc,
                    float* __restrict__ out,
                    int M, int K, float relu_clamp) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * COLS;
  if (row0 >= M) return;

  int nb = K >> 5;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * stride));
  uint32_t row_off[COLS];
#else
  const int8_t* w_row[COLS];
#endif
  const uint16_t* wsc_g[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = min(row0 + c, M - 1);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    row_off[c] = static_cast<uint32_t>(static_cast<size_t>(r) * stride);
#else
    w_row[c] = W + static_cast<size_t>(r) * stride;
#endif
    wsc_g[c] = Wsc + static_cast<size_t>(r >> 5) * nb * 32 + d_slot_of(r & 31);
  }

  float acc[COLS][NT];
#pragma unroll
  for (int c = 0; c < COLS; ++c)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[c][t] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    uint4 w0[COLS], w1[COLS];
    float wd[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      auto r0 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off[c] + static_cast<uint32_t>(b << 5), 0, 6);
      auto r1 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off[c] + static_cast<uint32_t>((b << 5) + 16), 0, 6);
      w0[c] = __builtin_bit_cast(uint4, r0);
      w1[c] = __builtin_bit_cast(uint4, r1);
#else
      const uint4* wp = reinterpret_cast<const uint4*>(w_row[c] + (b << 5));
      w0[c] = wp[0];
      w1[c] = wp[1];
#endif
      wd[c] = d_bf16_to_f32(wsc_g[c][static_cast<size_t>(b) * 32]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + (b << 5));
      uint4 x0 = xp[0];
      uint4 x1 = xp[1];
      float xsc = Xsc[static_cast<size_t>(t) * nb + b];
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        int isum = 0;
        isum = d_sdot4(static_cast<int>(w0[c].x), static_cast<int>(x0.x), isum);
        isum = d_sdot4(static_cast<int>(w0[c].y), static_cast<int>(x0.y), isum);
        isum = d_sdot4(static_cast<int>(w0[c].z), static_cast<int>(x0.z), isum);
        isum = d_sdot4(static_cast<int>(w0[c].w), static_cast<int>(x0.w), isum);
        isum = d_sdot4(static_cast<int>(w1[c].x), static_cast<int>(x1.x), isum);
        isum = d_sdot4(static_cast<int>(w1[c].y), static_cast<int>(x1.y), isum);
        isum = d_sdot4(static_cast<int>(w1[c].z), static_cast<int>(x1.z), isum);
        isum = d_sdot4(static_cast<int>(w1[c].w), static_cast<int>(x1.w), isum);
        acc[c][t] += static_cast<float>(isum) * (wd[c] * xsc);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = row0 + c;
    if (r >= M) continue;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v = warp_reduce_sum32(acc[c][t]);
      if constexpr (ACT) v = d_relu_tanh_sqr(v, relu_clamp);
      if (lane == 0) out[static_cast<size_t>(t) * M + r] = v;
    }
  }
}

// Fused Multi-Output PlanarQ8 Decode GEMV (N=1..8, Cols=1|2, streaming aux=6): 1 launch for 3 or 4 sibling projections!
struct MultiPlanarQ8Args {
  const int8_t*   w[4];
  const uint16_t* sc[4];
  float*          out[4];
  int             stride[4];
  int             rows[4];
  int             off[5];  // cumulative row offsets: off[0]=0, off[N_MAT]=total_rows
};

template <int NT, int COLS, int N_MAT>
__global__ void __launch_bounds__(128)
k_gemv_planar_q8_multi(MultiPlanarQ8Args a,
                       const int8_t* __restrict__ X,
                       const float* __restrict__ Xsc,
                       int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int g_row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * COLS;
  if (g_row0 >= a.off[N_MAT]) return;

  // All matrices have even M (multiples of 128), so [g_row0, g_row0+COLS-1] always stays inside 1 matrix!
  int m_idx = 0;
#pragma unroll
  for (int m = 1; m < N_MAT; ++m) {
    if (g_row0 >= a.off[m]) m_idx = m;
  }
  const int M      = a.rows[m_idx];
  const int stride = a.stride[m_idx];
  const int row0   = g_row0 - a.off[m_idx];
  const int8_t*   W   = a.w[m_idx];
  const uint16_t* Wsc = a.sc[m_idx];
  float*          out = a.out[m_idx];
  const int nb = K >> 5;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * stride));
  uint32_t row_off[COLS];
#else
  const int8_t* w_row[COLS];
#endif
  const uint16_t* wsc_g[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = row0 + c;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    row_off[c] = static_cast<uint32_t>(static_cast<size_t>(r) * stride);
#else
    w_row[c] = W + static_cast<size_t>(r) * stride;
#endif
    wsc_g[c] = Wsc + static_cast<size_t>(r >> 5) * nb * 32 + d_slot_of(r & 31);
  }

  float acc[COLS][NT];
#pragma unroll
  for (int c = 0; c < COLS; ++c)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[c][t] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    uint4 w0[COLS], w1[COLS];
    float wd[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      auto r0 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off[c] + static_cast<uint32_t>(b << 5), 0, 6);
      auto r1 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off[c] + static_cast<uint32_t>((b << 5) + 16), 0, 6);
      w0[c] = __builtin_bit_cast(uint4, r0);
      w1[c] = __builtin_bit_cast(uint4, r1);
#else
      const uint4* wp = reinterpret_cast<const uint4*>(w_row[c] + (b << 5));
      w0[c] = wp[0];
      w1[c] = wp[1];
#endif
      wd[c] = d_bf16_to_f32(wsc_g[c][static_cast<size_t>(b) * 32]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + (b << 5));
      uint4 x0 = xp[0];
      uint4 x1 = xp[1];
      float xsc = Xsc[static_cast<size_t>(t) * nb + b];
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        int isum = 0;
        isum = d_sdot4(static_cast<int>(w0[c].x), static_cast<int>(x0.x), isum);
        isum = d_sdot4(static_cast<int>(w0[c].y), static_cast<int>(x0.y), isum);
        isum = d_sdot4(static_cast<int>(w0[c].z), static_cast<int>(x0.z), isum);
        isum = d_sdot4(static_cast<int>(w0[c].w), static_cast<int>(x0.w), isum);
        isum = d_sdot4(static_cast<int>(w1[c].x), static_cast<int>(x1.x), isum);
        isum = d_sdot4(static_cast<int>(w1[c].y), static_cast<int>(x1.y), isum);
        isum = d_sdot4(static_cast<int>(w1[c].z), static_cast<int>(x1.z), isum);
        isum = d_sdot4(static_cast<int>(w1[c].w), static_cast<int>(x1.w), isum);
        acc[c][t] += static_cast<float>(isum) * (wd[c] * xsc);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v = warp_reduce_sum32(acc[c][t]);
      if (lane == 0) out[static_cast<size_t>(t) * M + row0 + c] = v;
    }
  }
}

// Zero-Spill Double-Buffered PlanarQ8 iu8 WMMA GEMM (BM=128, BN=128, BK=64, 43 KB LDS, coalesced uint4!)
// Exact register discipline: loads x0/x1 ONE token tile at a time -> 0 VGPR spills, 22+ TOPS on gfx1151!
template <bool ACT>
__global__ void __launch_bounds__(256)
k_gemm_planar_q8_wmma(const int8_t* __restrict__ W,
                      const uint16_t* __restrict__ Wsc,
                      int stride,
                      const int8_t* __restrict__ X,
                      const float* __restrict__ Xsc,
                      float* __restrict__ out,
                      int M, int N, int K, float relu_clamp) {
  constexpr int GBM = 128, GBN = 128, GKS = 2, GRW = 5;
  __shared__ uint4 Ws[2][GBM][GRW];
  __shared__ uint4 Xs[2][GBN][GRW];
  __shared__ uint4 Wsc_s[2][GBM / 32][GKS][4];
  __shared__ float Xsc_s[2][GKS][GBN];

  int tid  = threadIdx.x;
  int lane = tid & 31;
  int sub  = lane & 15;
  int par  = lane >> 4;
  int wave = tid >> 5;
  int wr   = wave & 3;   // 0..3 -> 32 M-rows/wave
  int wc   = wave >> 2;  // 0..1 -> 64 N-cols/wave

  int r_block = blockIdx.x * GBM;
  int t_block = blockIdx.y * GBN;
  int kbs     = K >> 5;
  int stages  = kbs >> 1;

  const int8_t* wsrc[2];
  const int8_t* xsrc[2];
  int dst[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int idx  = tid + 256 * j;
    int row  = idx >> 2;
    int part = idx & 3;
    dst[j]   = row * GRW + part;
    wsrc[j]  = W + static_cast<size_t>(min(r_block + row, M - 1)) * stride + part * 16;
    xsrc[j]  = X + static_cast<size_t>(min(t_block + row, N - 1)) * K + part * 16;
  }

  int sg  = tid >> 3;         // 0..3 (for tid < 32)
  int skb = (tid >> 2) & 1;   // 0..1
  int sq  = tid & 3;          // 0..3 (4 uint4 = 32 BF16 scales!)
  int xt  = tid & 127;
  int xk  = tid >> 7;
  const uint16_t* ssrc  = Wsc + (static_cast<size_t>(min((r_block >> 5) + sg, (M >> 5) - 1)) * kbs + skb) * 32 + sq * 8;
  const float*    xssrc = Xsc + static_cast<size_t>(min(t_block + xt, N - 1)) * kbs + xk;

  uint4 pre_w[2], pre_x[2], pre_s;
  float pre_xs;
  auto fetch = [&](int st) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      pre_w[j] = *reinterpret_cast<const uint4*>(wsrc[j] + static_cast<size_t>(st) * 64);
      pre_x[j] = *reinterpret_cast<const uint4*>(xsrc[j] + static_cast<size_t>(st) * 64);
    }
    if (tid < 32) pre_s = *reinterpret_cast<const uint4*>(ssrc + static_cast<size_t>(st) * 64);
    pre_xs = xssrc[st * 2];
  };
  auto store = [&](int b) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      (&Ws[b][0][0])[dst[j]] = pre_w[j];
      (&Xs[b][0][0])[dst[j]] = pre_x[j];
    }
    if (tid < 32) Wsc_s[b][sg][skb][sq] = pre_s;
    Xsc_s[b][xk][xt] = pre_xs;
  };

  int nt = min(4, (N - (t_block + wc * 64) + 15) / 16);
  f32x8_t acc[4][2];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    acc[t][0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[t][1] = {0, 0, 0, 0, 0, 0, 0, 0};
  }

  fetch(0);
  store(0);
  __syncthreads();

  for (int st = 0; st < stages; ++st) {
    int b = st & 1;
    if (st + 1 < stages) fetch(st + 1);

#pragma unroll
    for (int k = 0; k < GKS; ++k) {
      i32x4_t a[2][2];
      f32x8_t rs[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint4 u0 = Ws[b][wr * 32 + 16 * i + sub][k * 2 + 0];
        uint4 u1 = Ws[b][wr * 32 + 16 * i + sub][k * 2 + 1];
        a[i][0] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        a[i][1] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
#if defined(__gfx1200__) || defined(__gfx1201__)
        uint4 sve = Wsc_s[b][wr][k][i];
        uint4 svo = Wsc_s[b][wr][k][2 + i];
        uint32_t e0 = par ? sve.z : sve.x, e1 = par ? sve.w : sve.y;
        uint32_t o0 = par ? svo.z : svo.x, o1 = par ? svo.w : svo.y;
        rs[i][0] = __uint_as_float(e0 << 16);
        rs[i][1] = __uint_as_float(o0 << 16);
        rs[i][2] = __uint_as_float(e0 & 0xFFFF0000u);
        rs[i][3] = __uint_as_float(o0 & 0xFFFF0000u);
        rs[i][4] = __uint_as_float(e1 << 16);
        rs[i][5] = __uint_as_float(o1 << 16);
        rs[i][6] = __uint_as_float(e1 & 0xFFFF0000u);
        rs[i][7] = __uint_as_float(o1 & 0xFFFF0000u);
#else
        uint4 sv = Wsc_s[b][wr][k][par * 2 + i];
        uint32_t sarr[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          rs[i][2 * l + 0] = __uint_as_float(sarr[l] << 16);
          rs[i][2 * l + 1] = __uint_as_float(sarr[l] & 0xFFFF0000u);
        }
#endif
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < nt) {
          int cl = wc * 64 + 16 * t + sub;
          uint4 x0u = Xs[b][cl][k * 2 + 0];
          uint4 x1u = Xs[b][cl][k * 2 + 1];
          i32x4_t x0 = {static_cast<int>(x0u.x), static_cast<int>(x0u.y), static_cast<int>(x0u.z), static_cast<int>(x0u.w)};
          i32x4_t x1 = {static_cast<int>(x1u.x), static_cast<int>(x1u.y), static_cast<int>(x1u.z), static_cast<int>(x1u.w)};
          float xs = Xsc_s[b][k][cl];
          i32x8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
          i32x8_t c0 = d_wmma_i8(a[0][0], x0, z, par);
          c0         = d_wmma_i8(a[0][1], x1, c0, par);
          i32x8_t c1 = d_wmma_i8(a[1][0], x0, z, par);
          c1         = d_wmma_i8(a[1][1], x1, c1, par);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[t][0][l] += static_cast<float>(c0[l]) * (rs[0][l] * xs);
            acc[t][1][l] += static_cast<float>(c1[l]) * (rs[1][l] * xs);
          }
        }
      }
    }

    if (st + 1 < stages) store(b ^ 1);
    __syncthreads();
  }

  int row0 = r_block + wr * 32;
  if (row0 >= M) return;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    int tok = t_block + wc * 64 + 16 * t + sub;
    if (tok < N) {
      float* dst_col = out + static_cast<size_t>(tok) * M;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          int row = row0 + 16 * i + d_wmma_row(l, par);
          if (row < M) {
            float y = acc[t][i][l];
            if constexpr (ACT) y = d_relu_tanh_sqr(y, relu_clamp);
            dst_col[row] = y;
          }
        }
      }
    }
  }
}

// Coalesced Multi-Column PlanarIq4Nl GEMV (N=1..8, Cols=1|2, streaming aux=6)!
template <int NT, int COLS>
__global__ void __launch_bounds__(128)
k_gemv_planar_iq4_mc(const uint8_t* __restrict__ W,
                     const uint16_t* __restrict__ Wsc,
                     int stride,
                     const int8_t* __restrict__ X,
                     const float* __restrict__ Xsc,
                     float* __restrict__ out,
                     int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * COLS;
  if (row0 >= M) return;

  int nb = K >> 5;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * stride));
  uint32_t row_off[COLS];
#else
  const uint8_t* w_row[COLS];
#endif
  const uint16_t* wsc_g[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = min(row0 + c, M - 1);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    row_off[c] = static_cast<uint32_t>(static_cast<size_t>(r) * stride);
#else
    w_row[c] = W + static_cast<size_t>(r) * stride;
#endif
    wsc_g[c] = Wsc + static_cast<size_t>(r >> 5) * nb * 32 + d_slot_of(r & 31);
  }

  float acc[COLS][NT];
#pragma unroll
  for (int c = 0; c < COLS; ++c)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[c][t] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    int wlo[COLS][4], whi[COLS][4];
    float wd[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      auto raw = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off[c] + static_cast<uint32_t>(b << 4), 0, 6);
      uint4 wq = __builtin_bit_cast(uint4, raw);
#else
      uint4 wq = *reinterpret_cast<const uint4*>(w_row[c] + (b << 4));
#endif
      wlo[c][0] = d_iq4nl_i8(wq.x & 0x0F0F0F0Fu);
      wlo[c][1] = d_iq4nl_i8(wq.y & 0x0F0F0F0Fu);
      wlo[c][2] = d_iq4nl_i8(wq.z & 0x0F0F0F0Fu);
      wlo[c][3] = d_iq4nl_i8(wq.w & 0x0F0F0F0Fu);
      whi[c][0] = d_iq4nl_i8((wq.x >> 4) & 0x0F0F0F0Fu);
      whi[c][1] = d_iq4nl_i8((wq.y >> 4) & 0x0F0F0F0Fu);
      whi[c][2] = d_iq4nl_i8((wq.z >> 4) & 0x0F0F0F0Fu);
      whi[c][3] = d_iq4nl_i8((wq.w >> 4) & 0x0F0F0F0Fu);
      wd[c] = d_bf16_to_f32(wsc_g[c][static_cast<size_t>(b) * 32]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + (b << 5));
      uint4 x0 = xp[0];
      uint4 x1 = xp[1];
      float xsc = Xsc[static_cast<size_t>(t) * nb + b];
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        int isum = 0;
        isum = d_sdot4(wlo[c][0], static_cast<int>(x0.x), isum);
        isum = d_sdot4(wlo[c][1], static_cast<int>(x0.y), isum);
        isum = d_sdot4(wlo[c][2], static_cast<int>(x0.z), isum);
        isum = d_sdot4(wlo[c][3], static_cast<int>(x0.w), isum);
        isum = d_sdot4(whi[c][0], static_cast<int>(x1.x), isum);
        isum = d_sdot4(whi[c][1], static_cast<int>(x1.y), isum);
        isum = d_sdot4(whi[c][2], static_cast<int>(x1.z), isum);
        isum = d_sdot4(whi[c][3], static_cast<int>(x1.w), isum);
        acc[c][t] += static_cast<float>(isum) * (wd[c] * xsc);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    int r = row0 + c;
    if (r >= M) continue;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v = warp_reduce_sum32(acc[c][t]);
      if (lane == 0) out[static_cast<size_t>(t) * M + r] = v;
    }
  }
}

// Zero-Spill Double-Buffered PlanarIq4Nl iu8 WMMA GEMM (BM=128, BN=128, BK=64, 43 KB LDS, 1 uint4 W fetch!)
template <bool ACT>
__global__ void __launch_bounds__(256)
k_gemm_planar_iq4_wmma(const uint8_t* __restrict__ W,
                       const uint16_t* __restrict__ Wsc,
                       int stride,
                       const int8_t* __restrict__ X,
                       const float* __restrict__ Xsc,
                       float* __restrict__ out,
                       int M, int N, int K, float relu_clamp) {
  constexpr int GBM = 128, GBN = 128, GKS = 2, GRW = 5;
  __shared__ uint4 Ws[2][GBM][GRW];
  __shared__ uint4 Xs[2][GBN][GRW];
  __shared__ uint4 Wsc_s[2][GBM / 32][GKS][4];
  __shared__ float Xsc_s[2][GKS][GBN];

  int tid  = threadIdx.x;
  int lane = tid & 31;
  int sub  = lane & 15;
  int par  = lane >> 4;
  int wave = tid >> 5;
  int wr   = wave & 3;
  int wc   = wave >> 2;

  int r_block = blockIdx.x * GBM;
  int t_block = blockIdx.y * GBN;
  int kbs     = K >> 5;
  int stages  = kbs >> 1;

  // 256 threads load 128 rows * 2 nib-blocks = 256 uint4s of raw IQ4_NL W (1 uint4/thread!)
  int wrow = tid >> 1;  // 0..127
  int wk   = tid & 1;   // 0..1 (which 32-elem K-block)
  const uint8_t* wsrc = W + static_cast<size_t>(min(r_block + wrow, M - 1)) * stride + wk * 16;

  const int8_t* xsrc[2];
  int xdst[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int idx  = tid + 256 * j;
    int row  = idx >> 2;
    int part = idx & 3;
    xdst[j]  = row * GRW + part;
    xsrc[j]  = X + static_cast<size_t>(min(t_block + row, N - 1)) * K + part * 16;
  }

  int sg  = tid >> 3;
  int skb = (tid >> 2) & 1;
  int sq  = tid & 3;
  int xt  = tid & 127;
  int xk  = tid >> 7;
  const uint16_t* ssrc  = Wsc + (static_cast<size_t>(min((r_block >> 5) + sg, (M >> 5) - 1)) * kbs + skb) * 32 + sq * 8;
  const float*    xssrc = Xsc + static_cast<size_t>(min(t_block + xt, N - 1)) * kbs + xk;

  uint4 pre_w, pre_x[2], pre_s;
  float pre_xs;
  auto fetch = [&](int st) {
    pre_w = *reinterpret_cast<const uint4*>(wsrc + static_cast<size_t>(st) * 32);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      pre_x[j] = *reinterpret_cast<const uint4*>(xsrc[j] + static_cast<size_t>(st) * 64);
    }
    if (tid < 32) pre_s = *reinterpret_cast<const uint4*>(ssrc + static_cast<size_t>(st) * 64);
    pre_xs = xssrc[st * 2];
  };
  auto store = [&](int b) {
    Ws[b][wrow][wk * 2 + 0] = make_uint4(
        static_cast<uint32_t>(d_iq4nl_i8(pre_w.x & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8(pre_w.y & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8(pre_w.z & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8(pre_w.w & 0x0F0F0F0Fu)));
    Ws[b][wrow][wk * 2 + 1] = make_uint4(
        static_cast<uint32_t>(d_iq4nl_i8((pre_w.x >> 4) & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8((pre_w.y >> 4) & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8((pre_w.z >> 4) & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(d_iq4nl_i8((pre_w.w >> 4) & 0x0F0F0F0Fu)));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      (&Xs[b][0][0])[xdst[j]] = pre_x[j];
    }
    if (tid < 32) Wsc_s[b][sg][skb][sq] = pre_s;
    Xsc_s[b][xk][xt] = pre_xs;
  };

  int nt = min(4, (N - (t_block + wc * 64) + 15) / 16);
  f32x8_t acc[4][2];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    acc[t][0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[t][1] = {0, 0, 0, 0, 0, 0, 0, 0};
  }

  fetch(0);
  store(0);
  __syncthreads();

  for (int st = 0; st < stages; ++st) {
    int b = st & 1;
    if (st + 1 < stages) fetch(st + 1);

#pragma unroll
    for (int k = 0; k < GKS; ++k) {
      i32x4_t a[2][2];
      f32x8_t rs[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint4 u0 = Ws[b][wr * 32 + 16 * i + sub][k * 2 + 0];
        uint4 u1 = Ws[b][wr * 32 + 16 * i + sub][k * 2 + 1];
        a[i][0] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
        a[i][1] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
#if defined(__gfx1200__) || defined(__gfx1201__)
        uint4 sve = Wsc_s[b][wr][k][i];
        uint4 svo = Wsc_s[b][wr][k][2 + i];
        uint32_t e0 = par ? sve.z : sve.x, e1 = par ? sve.w : sve.y;
        uint32_t o0 = par ? svo.z : svo.x, o1 = par ? svo.w : svo.y;
        rs[i][0] = __uint_as_float(e0 << 16);
        rs[i][1] = __uint_as_float(o0 << 16);
        rs[i][2] = __uint_as_float(e0 & 0xFFFF0000u);
        rs[i][3] = __uint_as_float(o0 & 0xFFFF0000u);
        rs[i][4] = __uint_as_float(e1 << 16);
        rs[i][5] = __uint_as_float(o1 << 16);
        rs[i][6] = __uint_as_float(e1 & 0xFFFF0000u);
        rs[i][7] = __uint_as_float(o1 & 0xFFFF0000u);
#else
        uint4 sv = Wsc_s[b][wr][k][par * 2 + i];
        uint32_t sarr[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          rs[i][2 * l + 0] = __uint_as_float(sarr[l] << 16);
          rs[i][2 * l + 1] = __uint_as_float(sarr[l] & 0xFFFF0000u);
        }
#endif
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < nt) {
          int cl = wc * 64 + 16 * t + sub;
          uint4 x0u = Xs[b][cl][k * 2 + 0];
          uint4 x1u = Xs[b][cl][k * 2 + 1];
          i32x4_t x0 = {static_cast<int>(x0u.x), static_cast<int>(x0u.y), static_cast<int>(x0u.z), static_cast<int>(x0u.w)};
          i32x4_t x1 = {static_cast<int>(x1u.x), static_cast<int>(x1u.y), static_cast<int>(x1u.z), static_cast<int>(x1u.w)};
          float xs = Xsc_s[b][k][cl];
          i32x8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
          i32x8_t c0 = d_wmma_i8(a[0][0], x0, z, par);
          c0         = d_wmma_i8(a[0][1], x1, c0, par);
          i32x8_t c1 = d_wmma_i8(a[1][0], x0, z, par);
          c1         = d_wmma_i8(a[1][1], x1, c1, par);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[t][0][l] += static_cast<float>(c0[l]) * (rs[0][l] * xs);
            acc[t][1][l] += static_cast<float>(c1[l]) * (rs[1][l] * xs);
          }
        }
      }
    }

    if (st + 1 < stages) store(b ^ 1);
    __syncthreads();
  }

  int row0 = r_block + wr * 32;
  if (row0 >= M) return;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    int tok = t_block + wc * 64 + 16 * t + sub;
    if (tok < N) {
      float* dst_col = out + static_cast<size_t>(tok) * M;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          int row = row0 + 16 * i + d_wmma_row(l, par);
          if (row < M) {
            float y = acc[t][i][l];
            if constexpr (ACT) y = d_relu_tanh_sqr(y, relu_clamp);
            dst_col[row] = y;
          }
        }
      }
    }
  }
}

// Scatter PlanarActQ8 lat[tok] -> sorted_lat[pos] and record deterministic unsort_pos[pair] = pos!
__global__ void __launch_bounds__(32)
k_moe_scatter_planar_lat(const int32_t* __restrict__ ids,
                         const int8_t* __restrict__ lat_i8,
                         const float* __restrict__ lat_sc,
                         int32_t* __restrict__ exp_cur,
                         int32_t* __restrict__ unsort_pos,
                         int8_t* __restrict__ sorted_i8,
                         float* __restrict__ sorted_sc,
                         int k_used, int lat_dim) {
  int p    = blockIdx.x;
  int lane = threadIdx.x;
  int tok  = p / k_used;
  int pos  = 0;
  if (lane == 0) {
    int exp_id = ids[p];
    pos = atomicAdd(&exp_cur[exp_id], 1);
    unsort_pos[p] = pos;
  }
  pos = __shfl(pos, 0, 32);
  int nb = lat_dim >> 5;
  int n4 = lat_dim >> 4;  // lat_dim / 16 uint4s (48 for 768)
  const uint4* s4 = reinterpret_cast<const uint4*>(lat_i8 + static_cast<size_t>(tok) * lat_dim);
  uint4*       d4 = reinterpret_cast<uint4*>(sorted_i8 + static_cast<size_t>(pos) * lat_dim);
  for (int i = lane; i < n4; i += 32) d4[i] = s4[i];
  for (int b = lane; b < nb; b += 32) sorted_sc[static_cast<size_t>(pos) * nb + b] = lat_sc[static_cast<size_t>(tok) * nb + b];
}

// Coalesced Decode Planar MXFP4 Up+Act (half-wave 16 lanes/row -> 8 rows/block, streaming aux=6!)
__global__ void __launch_bounds__(128)
k_moe_planar_up_act(const int8_t* __restrict__ lat_i8,
                    const float* __restrict__ lat_sc,
                    const uint8_t* __restrict__ w_exps,
                    const uint8_t* __restrict__ w_sc,
                    int stride,
                    const int32_t* __restrict__ ids,
                    float* __restrict__ out_h,
                    int k_used, int ff_dim, int lat_dim, float relu_clamp) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int sub  = lane >> 4;
  int hl   = lane & 15;
  int row  = blockIdx.x * 8 + wave * 2 + sub;
  int slot = blockIdx.y;
  int tok  = blockIdx.z;
  if (row >= ff_dim) return;

  int nb = lat_dim >> 5;  // 24
  int exp_id = ids[tok * k_used + slot];
  const uint8_t* exp_base = w_exps + static_cast<size_t>(exp_id) * ff_dim * stride;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(exp_base, static_cast<uint32_t>(static_cast<size_t>(ff_dim) * stride));
  const uint32_t row_off = static_cast<uint32_t>(static_cast<size_t>(row) * stride);
#else
  const uint8_t* w_row = exp_base + static_cast<size_t>(row) * stride;
#endif
  const uint8_t* s_row = w_sc + ((static_cast<size_t>(exp_id) * (ff_dim >> 5) + (row >> 5)) * nb) * 32 + d_slot_of(row & 31);
  const int8_t*  x_row = lat_i8 + static_cast<size_t>(tok) * lat_dim;
  const float*   x_sc  = lat_sc + static_cast<size_t>(tok) * nb;

  float acc = 0.0f;
  for (int b = hl; b < nb; b += 16) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off + static_cast<uint32_t>(b << 4), 0, 6);
    uint4 wq = __builtin_bit_cast(uint4, raw);
#else
    uint4 wq = *reinterpret_cast<const uint4*>(w_row + (b << 4));
#endif
    const uint4* xp = reinterpret_cast<const uint4*>(x_row + (b << 5));
    uint4 x0 = xp[0];
    uint4 x1 = xp[1];
    int isum = 0;
    isum = d_sdot4(d_e2m1_i8(wq.x & 0x0F0F0F0Fu), static_cast<int>(x0.x), isum);
    isum = d_sdot4(d_e2m1_i8(wq.y & 0x0F0F0F0Fu), static_cast<int>(x0.y), isum);
    isum = d_sdot4(d_e2m1_i8(wq.z & 0x0F0F0F0Fu), static_cast<int>(x0.z), isum);
    isum = d_sdot4(d_e2m1_i8(wq.w & 0x0F0F0F0Fu), static_cast<int>(x0.w), isum);
    isum = d_sdot4(d_e2m1_i8((wq.x >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.x), isum);
    isum = d_sdot4(d_e2m1_i8((wq.y >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.y), isum);
    isum = d_sdot4(d_e2m1_i8((wq.z >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.z), isum);
    isum = d_sdot4(d_e2m1_i8((wq.w >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.w), isum);
    acc += static_cast<float>(isum) * (d_e8m0_to_fp32_half(s_row[static_cast<size_t>(b) * 32]) * x_sc[b]);
  }
  acc += d_lane_xor<8>(acc);
  acc += d_lane_xor<4>(acc);
  acc += d_lane_xor<2>(acc);
  acc += d_lane_xor<1>(acc);
  if (hl == 0) {
    out_h[(static_cast<size_t>(tok) * k_used + slot) * ff_dim + row] = d_relu_tanh_sqr(acc, relu_clamp);
  }
}

// Coalesced Decode Planar MXFP4 Down+Reduce (streaming aux=6!)
__global__ void __launch_bounds__(128)
k_moe_planar_down_reduce(const int8_t* __restrict__ h_i8,
                         const float* __restrict__ h_sc,
                         const uint8_t* __restrict__ w_exps,
                         const uint8_t* __restrict__ w_sc,
                         int stride,
                         const int32_t* __restrict__ ids,
                         const float* __restrict__ weights,
                         float* __restrict__ out_lat,
                         int k_used, int lat_dim, int ff_dim) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  int tok  = blockIdx.y;
  if (row >= lat_dim) return;

  int nb = ff_dim >> 5;  // 128
  int slot_off = d_slot_of(row & 31);
  float total = 0.0f;
  for (int slot = 0; slot < k_used; ++slot) {
    int exp_id = ids[tok * k_used + slot];
    float w_s  = weights[tok * k_used + slot];
    const uint8_t* exp_base = w_exps + static_cast<size_t>(exp_id) * lat_dim * stride;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    const auto wr = d_buf_rsrc(exp_base, static_cast<uint32_t>(static_cast<size_t>(lat_dim) * stride));
    const uint32_t row_off = static_cast<uint32_t>(static_cast<size_t>(row) * stride);
#else
    const uint8_t* w_row = exp_base + static_cast<size_t>(row) * stride;
#endif
    const uint8_t* s_row = w_sc + ((static_cast<size_t>(exp_id) * (lat_dim >> 5) + (row >> 5)) * nb) * 32 + slot_off;
    const int8_t*  x_row = h_i8 + (static_cast<size_t>(tok) * k_used + slot) * ff_dim;
    const float*   x_sc  = h_sc + (static_cast<size_t>(tok) * k_used + slot) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
      auto raw = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off + static_cast<uint32_t>(b << 4), 0, 6);
      uint4 wq = __builtin_bit_cast(uint4, raw);
#else
      uint4 wq = *reinterpret_cast<const uint4*>(w_row + (b << 4));
#endif
      const uint4* xp = reinterpret_cast<const uint4*>(x_row + (b << 5));
      uint4 x0 = xp[0];
      uint4 x1 = xp[1];
      int isum = 0;
      isum = d_sdot4(d_e2m1_i8(wq.x & 0x0F0F0F0Fu), static_cast<int>(x0.x), isum);
      isum = d_sdot4(d_e2m1_i8(wq.y & 0x0F0F0F0Fu), static_cast<int>(x0.y), isum);
      isum = d_sdot4(d_e2m1_i8(wq.z & 0x0F0F0F0Fu), static_cast<int>(x0.z), isum);
      isum = d_sdot4(d_e2m1_i8(wq.w & 0x0F0F0F0Fu), static_cast<int>(x0.w), isum);
      isum = d_sdot4(d_e2m1_i8((wq.x >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.x), isum);
      isum = d_sdot4(d_e2m1_i8((wq.y >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.y), isum);
      isum = d_sdot4(d_e2m1_i8((wq.z >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.z), isum);
      isum = d_sdot4(d_e2m1_i8((wq.w >> 4) & 0x0F0F0F0Fu), static_cast<int>(x1.w), isum);
      acc += static_cast<float>(isum) * (d_e8m0_to_fp32_half(s_row[static_cast<size_t>(b) * 32]) * x_sc[b]);
    }
    total += w_s * warp_reduce_sum32(acc);
  }
  if (lane == 0) out_lat[static_cast<size_t>(tok) * lat_dim + row] = total;
}

// ---------- Grouped-Verify Expert Dedup for Decode/Verify (n=2..8, slots<=80, 100% bit-exact!) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// Single 128-thread block deduplicates <= 80 routes into unique expert groups in ~0.2 us (0 extra VRAM!).
__global__ void __launch_bounds__(128)
k_moe_dedup_routes(const int32_t* __restrict__ ids,
                   int32_t* __restrict__ grp_exp,
                   int32_t* __restrict__ grp_cnt,
                   int32_t* __restrict__ grp_slots,
                   int32_t* __restrict__ n_groups_out,
                   int slots, int n_experts) {
  __shared__ int32_t sh_map[512];
  int tid = threadIdx.x;
  for (int e = tid; e < n_experts; e += 128) sh_map[e] = -1;
  d_local_sync();
  if (tid == 0) {
    int ng = 0;
    for (int s = 0; s < slots; ++s) {
      int e = ids[s];
      if (e < 0 || e >= n_experts) continue;
      int g = sh_map[e];
      if (g < 0) {
        g = ng++;
        sh_map[e] = g;
        grp_exp[g] = e;
        grp_cnt[g] = 1;
        grp_slots[g * 8 + 0] = s;
      } else {
        int c = grp_cnt[g];
        if (c < 8) {
          grp_slots[g * 8 + c] = s;
          grp_cnt[g] = c + 1;
        }
      }
    }
    n_groups_out[0] = ng;
  }
}

template <int CNT_STATIC>
__device__ __forceinline__ void d_moe_up_act_grouped_body(
    const int8_t* __restrict__ lat_i8,
    const float* __restrict__ lat_sc,
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ w_sc,
    int stride,
    int exp_id, int cnt_rt, int g,
    const int32_t* __restrict__ grp_slots,
    int8_t* __restrict__ out_h_i8,
    float* __restrict__ out_h_sc,
    float (&sh_act)[8][32],
    int k_used, int ff_dim, int lat_dim, float relu_clamp) {
  constexpr int NMAX = (CNT_STATIC > 0) ? CNT_STATIC : 8;
  const int cnt = (CNT_STATIC > 0) ? CNT_STATIC : cnt_rt;
  const int kb   = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;  // 0..7 (256 threads = 8 waves)
  const int lane = threadIdx.x & 31;
  const int sub  = lane >> 4;  // 0..1 (16 lanes/row -> bit-exact vs k_moe_planar_up_act!)
  const int hl   = lane & 15;  // 0..15
  const int r_local = (wave * 2 + sub) * 2;  // 0, 2, ..., 30 -> 32 rows/block!
  const int row0 = (kb << 5) + r_local;
  const int nb   = lat_dim >> 5;  // 24

  int t_ids[NMAX];
#pragma unroll
  for (int c = 0; c < NMAX; ++c) {
    t_ids[c] = (c < cnt) ? (grp_slots[g * 8 + c] / k_used) : 0;
  }

  const uint8_t* exp_base = w_exps + static_cast<size_t>(exp_id) * ff_dim * stride;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(exp_base, static_cast<uint32_t>(static_cast<size_t>(ff_dim) * stride));
  const uint32_t row_off0 = static_cast<uint32_t>(static_cast<size_t>(row0) * stride);
  const uint32_t row_off1 = row_off0 + static_cast<uint32_t>(stride);
#else
  const uint8_t* w_row0 = exp_base + static_cast<size_t>(row0) * stride;
  const uint8_t* w_row1 = w_row0 + stride;
#endif
  const uint8_t* s_grp  = w_sc + ((static_cast<size_t>(exp_id) * (ff_dim >> 5) + kb) * nb) * 32;
  const uint8_t* s_row0 = s_grp + d_slot_of(r_local);
  const uint8_t* s_row1 = s_grp + d_slot_of(r_local + 1);

  float acc0[NMAX];
  float acc1[NMAX];
#pragma unroll
  for (int c = 0; c < NMAX; ++c) {
    acc0[c] = 0.0f;
    acc1[c] = 0.0f;
  }

  for (int b = hl; b < nb; b += 16) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw0 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off0 + static_cast<uint32_t>(b << 4), 0, 6);
    auto raw1 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off1 + static_cast<uint32_t>(b << 4), 0, 6);
    uint4 wq0 = __builtin_bit_cast(uint4, raw0);
    uint4 wq1 = __builtin_bit_cast(uint4, raw1);
#else
    uint4 wq0 = *reinterpret_cast<const uint4*>(w_row0 + (b << 4));
    uint4 wq1 = *reinterpret_cast<const uint4*>(w_row1 + (b << 4));
#endif
    int w0_lo0 = d_e2m1_i8(wq0.x & 0x0F0F0F0Fu);
    int w0_lo1 = d_e2m1_i8(wq0.y & 0x0F0F0F0Fu);
    int w0_lo2 = d_e2m1_i8(wq0.z & 0x0F0F0F0Fu);
    int w0_lo3 = d_e2m1_i8(wq0.w & 0x0F0F0F0Fu);
    int w0_hi0 = d_e2m1_i8((wq0.x >> 4) & 0x0F0F0F0Fu);
    int w0_hi1 = d_e2m1_i8((wq0.y >> 4) & 0x0F0F0F0Fu);
    int w0_hi2 = d_e2m1_i8((wq0.z >> 4) & 0x0F0F0F0Fu);
    int w0_hi3 = d_e2m1_i8((wq0.w >> 4) & 0x0F0F0F0Fu);
    float wd0  = d_e8m0_to_fp32_half(s_row0[static_cast<size_t>(b) * 32]);

    int w1_lo0 = d_e2m1_i8(wq1.x & 0x0F0F0F0Fu);
    int w1_lo1 = d_e2m1_i8(wq1.y & 0x0F0F0F0Fu);
    int w1_lo2 = d_e2m1_i8(wq1.z & 0x0F0F0F0Fu);
    int w1_lo3 = d_e2m1_i8(wq1.w & 0x0F0F0F0Fu);
    int w1_hi0 = d_e2m1_i8((wq1.x >> 4) & 0x0F0F0F0Fu);
    int w1_hi1 = d_e2m1_i8((wq1.y >> 4) & 0x0F0F0F0Fu);
    int w1_hi2 = d_e2m1_i8((wq1.z >> 4) & 0x0F0F0F0Fu);
    int w1_hi3 = d_e2m1_i8((wq1.w >> 4) & 0x0F0F0F0Fu);
    float wd1  = d_e8m0_to_fp32_half(s_row1[static_cast<size_t>(b) * 32]);

    if constexpr (CNT_STATIC > 0) {
#pragma unroll
      for (int c = 0; c < CNT_STATIC; ++c) {
        int tok = t_ids[c];
        const uint4* xp = reinterpret_cast<const uint4*>(lat_i8 + static_cast<size_t>(tok) * lat_dim + (b << 5));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        float xsc = lat_sc[static_cast<size_t>(tok) * nb + b];
        int s0 = 0;
        s0 = d_sdot4(w0_lo0, static_cast<int>(x0.x), s0);
        s0 = d_sdot4(w0_lo1, static_cast<int>(x0.y), s0);
        s0 = d_sdot4(w0_lo2, static_cast<int>(x0.z), s0);
        s0 = d_sdot4(w0_lo3, static_cast<int>(x0.w), s0);
        s0 = d_sdot4(w0_hi0, static_cast<int>(x1.x), s0);
        s0 = d_sdot4(w0_hi1, static_cast<int>(x1.y), s0);
        s0 = d_sdot4(w0_hi2, static_cast<int>(x1.z), s0);
        s0 = d_sdot4(w0_hi3, static_cast<int>(x1.w), s0);
        acc0[c] += static_cast<float>(s0) * (wd0 * xsc);
        int s1 = 0;
        s1 = d_sdot4(w1_lo0, static_cast<int>(x0.x), s1);
        s1 = d_sdot4(w1_lo1, static_cast<int>(x0.y), s1);
        s1 = d_sdot4(w1_lo2, static_cast<int>(x0.z), s1);
        s1 = d_sdot4(w1_lo3, static_cast<int>(x0.w), s1);
        s1 = d_sdot4(w1_hi0, static_cast<int>(x1.x), s1);
        s1 = d_sdot4(w1_hi1, static_cast<int>(x1.y), s1);
        s1 = d_sdot4(w1_hi2, static_cast<int>(x1.z), s1);
        s1 = d_sdot4(w1_hi3, static_cast<int>(x1.w), s1);
        acc1[c] += static_cast<float>(s1) * (wd1 * xsc);
      }
    } else {
      for (int c = 0; c < cnt; ++c) {
        int tok = t_ids[c];
        const uint4* xp = reinterpret_cast<const uint4*>(lat_i8 + static_cast<size_t>(tok) * lat_dim + (b << 5));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        float xsc = lat_sc[static_cast<size_t>(tok) * nb + b];
        int s0 = 0;
        s0 = d_sdot4(w0_lo0, static_cast<int>(x0.x), s0);
        s0 = d_sdot4(w0_lo1, static_cast<int>(x0.y), s0);
        s0 = d_sdot4(w0_lo2, static_cast<int>(x0.z), s0);
        s0 = d_sdot4(w0_lo3, static_cast<int>(x0.w), s0);
        s0 = d_sdot4(w0_hi0, static_cast<int>(x1.x), s0);
        s0 = d_sdot4(w0_hi1, static_cast<int>(x1.y), s0);
        s0 = d_sdot4(w0_hi2, static_cast<int>(x1.z), s0);
        s0 = d_sdot4(w0_hi3, static_cast<int>(x1.w), s0);
        acc0[c] += static_cast<float>(s0) * (wd0 * xsc);
        int s1 = 0;
        s1 = d_sdot4(w1_lo0, static_cast<int>(x0.x), s1);
        s1 = d_sdot4(w1_lo1, static_cast<int>(x0.y), s1);
        s1 = d_sdot4(w1_lo2, static_cast<int>(x0.z), s1);
        s1 = d_sdot4(w1_lo3, static_cast<int>(x0.w), s1);
        s1 = d_sdot4(w1_hi0, static_cast<int>(x1.x), s1);
        s1 = d_sdot4(w1_hi1, static_cast<int>(x1.y), s1);
        s1 = d_sdot4(w1_hi2, static_cast<int>(x1.z), s1);
        s1 = d_sdot4(w1_hi3, static_cast<int>(x1.w), s1);
        acc1[c] += static_cast<float>(s1) * (wd1 * xsc);
      }
    }
  }

  // 16-lane XOR reduction (4 steps, bit-exact vs k_moe_planar_up_act!) -> apply act -> fused PlanarActQ8!
  if constexpr (CNT_STATIC > 0) {
#pragma unroll
    for (int c = 0; c < CNT_STATIC; ++c) {
      float v0 = acc0[c];
      v0 += d_lane_xor<8>(v0);
      v0 += d_lane_xor<4>(v0);
      v0 += d_lane_xor<2>(v0);
      v0 += d_lane_xor<1>(v0);
      float v1 = acc1[c];
      v1 += d_lane_xor<8>(v1);
      v1 += d_lane_xor<4>(v1);
      v1 += d_lane_xor<2>(v1);
      v1 += d_lane_xor<1>(v1);
      if (hl == 0) {
        sh_act[c][r_local + 0] = d_relu_tanh_sqr(v0, relu_clamp);
        sh_act[c][r_local + 1] = d_relu_tanh_sqr(v1, relu_clamp);
      }
    }
  } else {
    for (int c = 0; c < cnt; ++c) {
      float v0 = acc0[c];
      v0 += d_lane_xor<8>(v0);
      v0 += d_lane_xor<4>(v0);
      v0 += d_lane_xor<2>(v0);
      v0 += d_lane_xor<1>(v0);
      float v1 = acc1[c];
      v1 += d_lane_xor<8>(v1);
      v1 += d_lane_xor<4>(v1);
      v1 += d_lane_xor<2>(v1);
      v1 += d_lane_xor<1>(v1);
      if (hl == 0) {
        sh_act[c][r_local + 0] = d_relu_tanh_sqr(v0, relu_clamp);
        sh_act[c][r_local + 1] = d_relu_tanh_sqr(v1, relu_clamp);
      }
    }
  }
  d_local_sync();
  if (wave < cnt) {
    float v = sh_act[wave][lane];
    float amax = warp_reduce_max32(fabsf(v));
    float d  = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q    = max(-127, min(127, __float2int_rn(v * id)));
    int sl   = grp_slots[g * 8 + wave];
    out_h_i8[static_cast<size_t>(sl) * ff_dim + (kb << 5) + lane] = static_cast<int8_t>(q);
    if (lane == 0) out_h_sc[static_cast<size_t>(sl) * (ff_dim >> 5) + kb] = d;
  }
}

__global__ void __launch_bounds__(256)
k_moe_planar_up_act_grouped(const int8_t* __restrict__ lat_i8,
                            const float* __restrict__ lat_sc,
                            const uint8_t* __restrict__ w_exps,
                            const uint8_t* __restrict__ w_sc,
                            int stride,
                            const int32_t* __restrict__ grp_exp,
                            const int32_t* __restrict__ grp_cnt,
                            const int32_t* __restrict__ grp_slots,
                            const int32_t* __restrict__ n_groups,
                            int8_t* __restrict__ out_h_i8,
                            float* __restrict__ out_h_sc,
                            int k_used, int ff_dim, int lat_dim, float relu_clamp) {
  int g = static_cast<int>(blockIdx.y);
  if (g >= n_groups[0]) return;
  __shared__ float sh_act[8][32];
  int exp_id = grp_exp[g];
  int cnt    = grp_cnt[g];
  switch (cnt) {
    case 1:
      d_moe_up_act_grouped_body<1>(lat_i8, lat_sc, w_exps, w_sc, stride, exp_id, 1, g,
                                   grp_slots, out_h_i8, out_h_sc, sh_act, k_used, ff_dim, lat_dim, relu_clamp);
      break;
    case 2:
      d_moe_up_act_grouped_body<2>(lat_i8, lat_sc, w_exps, w_sc, stride, exp_id, 2, g,
                                   grp_slots, out_h_i8, out_h_sc, sh_act, k_used, ff_dim, lat_dim, relu_clamp);
      break;
    case 3:
      d_moe_up_act_grouped_body<3>(lat_i8, lat_sc, w_exps, w_sc, stride, exp_id, 3, g,
                                   grp_slots, out_h_i8, out_h_sc, sh_act, k_used, ff_dim, lat_dim, relu_clamp);
      break;
    case 4:
      d_moe_up_act_grouped_body<4>(lat_i8, lat_sc, w_exps, w_sc, stride, exp_id, 4, g,
                                   grp_slots, out_h_i8, out_h_sc, sh_act, k_used, ff_dim, lat_dim, relu_clamp);
      break;
    default:
      d_moe_up_act_grouped_body<0>(lat_i8, lat_sc, w_exps, w_sc, stride, exp_id, cnt, g,
                                   grp_slots, out_h_i8, out_h_sc, sh_act, k_used, ff_dim, lat_dim, relu_clamp);
      break;
  }
}

template <int CNT_STATIC>
__device__ __forceinline__ void d_moe_down_grouped_body(
    const int8_t* __restrict__ h_i8,
    const float* __restrict__ h_sc,
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ w_sc,
    int stride,
    int exp_id, int cnt_rt, int g,
    const int32_t* __restrict__ grp_slots,
    float* __restrict__ slot_lat_out,
    int lat_dim, int ff_dim) {
  constexpr int NMAX = (CNT_STATIC > 0) ? CNT_STATIC : 8;
  const int cnt = (CNT_STATIC > 0) ? CNT_STATIC : cnt_rt;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 2;
  if (row0 >= lat_dim) return;
  const int nb = ff_dim >> 5;  // 128

  int s_ids[NMAX];
#pragma unroll
  for (int c = 0; c < NMAX; ++c) {
    s_ids[c] = (c < cnt) ? grp_slots[g * 8 + c] : 0;
  }

  const uint8_t* exp_base = w_exps + static_cast<size_t>(exp_id) * lat_dim * stride;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(exp_base, static_cast<uint32_t>(static_cast<size_t>(lat_dim) * stride));
  const uint32_t row_off0 = static_cast<uint32_t>(static_cast<size_t>(row0) * stride);
  const uint32_t row_off1 = row_off0 + static_cast<uint32_t>(stride);
#else
  const uint8_t* w_row0 = exp_base + static_cast<size_t>(row0) * stride;
  const uint8_t* w_row1 = w_row0 + stride;
#endif
  const uint8_t* s_grp  = w_sc + ((static_cast<size_t>(exp_id) * (lat_dim >> 5) + (row0 >> 5)) * nb) * 32;
  const uint8_t* s_row0 = s_grp + d_slot_of(row0 & 31);
  const uint8_t* s_row1 = s_grp + d_slot_of((row0 + 1) & 31);

  float acc0[NMAX];
  float acc1[NMAX];
#pragma unroll
  for (int c = 0; c < NMAX; ++c) {
    acc0[c] = 0.0f;
    acc1[c] = 0.0f;
  }

  for (int b = lane; b < nb; b += 32) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw0 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off0 + static_cast<uint32_t>(b << 4), 0, 6);
    auto raw1 = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off1 + static_cast<uint32_t>(b << 4), 0, 6);
    uint4 wq0 = __builtin_bit_cast(uint4, raw0);
    uint4 wq1 = __builtin_bit_cast(uint4, raw1);
#else
    uint4 wq0 = *reinterpret_cast<const uint4*>(w_row0 + (b << 4));
    uint4 wq1 = *reinterpret_cast<const uint4*>(w_row1 + (b << 4));
#endif
    int w0_lo0 = d_e2m1_i8(wq0.x & 0x0F0F0F0Fu);
    int w0_lo1 = d_e2m1_i8(wq0.y & 0x0F0F0F0Fu);
    int w0_lo2 = d_e2m1_i8(wq0.z & 0x0F0F0F0Fu);
    int w0_lo3 = d_e2m1_i8(wq0.w & 0x0F0F0F0Fu);
    int w0_hi0 = d_e2m1_i8((wq0.x >> 4) & 0x0F0F0F0Fu);
    int w0_hi1 = d_e2m1_i8((wq0.y >> 4) & 0x0F0F0F0Fu);
    int w0_hi2 = d_e2m1_i8((wq0.z >> 4) & 0x0F0F0F0Fu);
    int w0_hi3 = d_e2m1_i8((wq0.w >> 4) & 0x0F0F0F0Fu);
    float wd0  = d_e8m0_to_fp32_half(s_row0[static_cast<size_t>(b) * 32]);

    int w1_lo0 = d_e2m1_i8(wq1.x & 0x0F0F0F0Fu);
    int w1_lo1 = d_e2m1_i8(wq1.y & 0x0F0F0F0Fu);
    int w1_lo2 = d_e2m1_i8(wq1.z & 0x0F0F0F0Fu);
    int w1_lo3 = d_e2m1_i8(wq1.w & 0x0F0F0F0Fu);
    int w1_hi0 = d_e2m1_i8((wq1.x >> 4) & 0x0F0F0F0Fu);
    int w1_hi1 = d_e2m1_i8((wq1.y >> 4) & 0x0F0F0F0Fu);
    int w1_hi2 = d_e2m1_i8((wq1.z >> 4) & 0x0F0F0F0Fu);
    int w1_hi3 = d_e2m1_i8((wq1.w >> 4) & 0x0F0F0F0Fu);
    float wd1  = d_e8m0_to_fp32_half(s_row1[static_cast<size_t>(b) * 32]);

    if constexpr (CNT_STATIC > 0) {
#pragma unroll
      for (int c = 0; c < CNT_STATIC; ++c) {
        int sl = s_ids[c];
        const uint4* xp = reinterpret_cast<const uint4*>(h_i8 + static_cast<size_t>(sl) * ff_dim + (b << 5));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        float xsc = h_sc[static_cast<size_t>(sl) * nb + b];
        int s0 = 0;
        s0 = d_sdot4(w0_lo0, static_cast<int>(x0.x), s0);
        s0 = d_sdot4(w0_lo1, static_cast<int>(x0.y), s0);
        s0 = d_sdot4(w0_lo2, static_cast<int>(x0.z), s0);
        s0 = d_sdot4(w0_lo3, static_cast<int>(x0.w), s0);
        s0 = d_sdot4(w0_hi0, static_cast<int>(x1.x), s0);
        s0 = d_sdot4(w0_hi1, static_cast<int>(x1.y), s0);
        s0 = d_sdot4(w0_hi2, static_cast<int>(x1.z), s0);
        s0 = d_sdot4(w0_hi3, static_cast<int>(x1.w), s0);
        acc0[c] += static_cast<float>(s0) * (wd0 * xsc);
        int s1 = 0;
        s1 = d_sdot4(w1_lo0, static_cast<int>(x0.x), s1);
        s1 = d_sdot4(w1_lo1, static_cast<int>(x0.y), s1);
        s1 = d_sdot4(w1_lo2, static_cast<int>(x0.z), s1);
        s1 = d_sdot4(w1_lo3, static_cast<int>(x0.w), s1);
        s1 = d_sdot4(w1_hi0, static_cast<int>(x1.x), s1);
        s1 = d_sdot4(w1_hi1, static_cast<int>(x1.y), s1);
        s1 = d_sdot4(w1_hi2, static_cast<int>(x1.z), s1);
        s1 = d_sdot4(w1_hi3, static_cast<int>(x1.w), s1);
        acc1[c] += static_cast<float>(s1) * (wd1 * xsc);
      }
    } else {
      for (int c = 0; c < cnt; ++c) {
        int sl = s_ids[c];
        const uint4* xp = reinterpret_cast<const uint4*>(h_i8 + static_cast<size_t>(sl) * ff_dim + (b << 5));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        float xsc = h_sc[static_cast<size_t>(sl) * nb + b];
        int s0 = 0;
        s0 = d_sdot4(w0_lo0, static_cast<int>(x0.x), s0);
        s0 = d_sdot4(w0_lo1, static_cast<int>(x0.y), s0);
        s0 = d_sdot4(w0_lo2, static_cast<int>(x0.z), s0);
        s0 = d_sdot4(w0_lo3, static_cast<int>(x0.w), s0);
        s0 = d_sdot4(w0_hi0, static_cast<int>(x1.x), s0);
        s0 = d_sdot4(w0_hi1, static_cast<int>(x1.y), s0);
        s0 = d_sdot4(w0_hi2, static_cast<int>(x1.z), s0);
        s0 = d_sdot4(w0_hi3, static_cast<int>(x1.w), s0);
        acc0[c] += static_cast<float>(s0) * (wd0 * xsc);
        int s1 = 0;
        s1 = d_sdot4(w1_lo0, static_cast<int>(x0.x), s1);
        s1 = d_sdot4(w1_lo1, static_cast<int>(x0.y), s1);
        s1 = d_sdot4(w1_lo2, static_cast<int>(x0.z), s1);
        s1 = d_sdot4(w1_lo3, static_cast<int>(x0.w), s1);
        s1 = d_sdot4(w1_hi0, static_cast<int>(x1.x), s1);
        s1 = d_sdot4(w1_hi1, static_cast<int>(x1.y), s1);
        s1 = d_sdot4(w1_hi2, static_cast<int>(x1.z), s1);
        s1 = d_sdot4(w1_hi3, static_cast<int>(x1.w), s1);
        acc1[c] += static_cast<float>(s1) * (wd1 * xsc);
      }
    }
  }

  if constexpr (CNT_STATIC > 0) {
#pragma unroll
    for (int c = 0; c < CNT_STATIC; ++c) {
      float v0 = warp_reduce_sum32(acc0[c]);
      float v1 = warp_reduce_sum32(acc1[c]);
      if (lane == 0) {
        size_t base = static_cast<size_t>(s_ids[c]) * lat_dim + row0;
        slot_lat_out[base + 0] = v0;
        slot_lat_out[base + 1] = v1;
      }
    }
  } else {
    for (int c = 0; c < cnt; ++c) {
      float v0 = warp_reduce_sum32(acc0[c]);
      float v1 = warp_reduce_sum32(acc1[c]);
      if (lane == 0) {
        size_t base = static_cast<size_t>(s_ids[c]) * lat_dim + row0;
        slot_lat_out[base + 0] = v0;
        slot_lat_out[base + 1] = v1;
      }
    }
  }
}

__global__ void __launch_bounds__(128)
k_moe_planar_down_grouped(const int8_t* __restrict__ h_i8,
                          const float* __restrict__ h_sc,
                          const uint8_t* __restrict__ w_exps,
                          const uint8_t* __restrict__ w_sc,
                          int stride,
                          const int32_t* __restrict__ grp_exp,
                          const int32_t* __restrict__ grp_cnt,
                          const int32_t* __restrict__ grp_slots,
                          const int32_t* __restrict__ n_groups,
                          float* __restrict__ slot_lat_out,
                          int lat_dim, int ff_dim) {
  int g = static_cast<int>(blockIdx.y);
  if (g >= n_groups[0]) return;
  int exp_id = grp_exp[g];
  int cnt    = grp_cnt[g];
  switch (cnt) {
    case 1:
      d_moe_down_grouped_body<1>(h_i8, h_sc, w_exps, w_sc, stride, exp_id, 1, g,
                                 grp_slots, slot_lat_out, lat_dim, ff_dim);
      break;
    case 2:
      d_moe_down_grouped_body<2>(h_i8, h_sc, w_exps, w_sc, stride, exp_id, 2, g,
                                 grp_slots, slot_lat_out, lat_dim, ff_dim);
      break;
    case 3:
      d_moe_down_grouped_body<3>(h_i8, h_sc, w_exps, w_sc, stride, exp_id, 3, g,
                                 grp_slots, slot_lat_out, lat_dim, ff_dim);
      break;
    case 4:
      d_moe_down_grouped_body<4>(h_i8, h_sc, w_exps, w_sc, stride, exp_id, 4, g,
                                 grp_slots, slot_lat_out, lat_dim, ff_dim);
      break;
    default:
      d_moe_down_grouped_body<0>(h_i8, h_sc, w_exps, w_sc, stride, exp_id, cnt, g,
                                 grp_slots, slot_lat_out, lat_dim, ff_dim);
      break;
  }
}

__global__ void __launch_bounds__(256)
k_moe_reduce_slots(const float* __restrict__ slot_lat_out,
                   const float* __restrict__ weights,
                   float* __restrict__ out_lat,
                   int k_used, int lat_dim) {
  int tok = static_cast<int>(blockIdx.y);
  int j   = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (j >= lat_dim) return;
  float total = 0.0f;
  for (int slot = 0; slot < k_used; ++slot) {
    int sl = tok * k_used + slot;
    total += weights[sl] * slot_lat_out[static_cast<size_t>(sl) * lat_dim + j];
  }
  out_lat[static_cast<size_t>(tok) * lat_dim + j] = total;
}

// Zero-Spill Double-Buffered Grouped-Expert Planar MXFP4 iu8 WMMA (EBM=256, BN=64, BK=64, 55 KB LDS)!
// Prefetches ONLY 2 raw MXFP4 uint4s (8 VGPRs) + 1 X uint4 (4 VGPRs), decodes via v_perm_b32 in store(),
// and for ACT=true writes coalesced linear PlanarActQ8 via permlanex16 + v_perm_b32 (0 F32 write, 0 quantize launch!)
// Grouped-Expert Planar MXFP4 iu8 WMMA (EBM=128, BN=128, BK=64 -> 4 M-waves x 2 N-waves, 44 KB LDS, zero spill).
// Handles up to 128 routes/expert in a single weight pass (avg 80 routes/expert at B=4096) with bit-identical contraction.
template <bool ACT>
__global__ void __launch_bounds__(256)
k_moe_grouped_planar_mxfp4_wmma(const int8_t* __restrict__ x_i8,
                                const float* __restrict__ x_sc,
                                const uint8_t* __restrict__ w_exps,
                                const uint8_t* __restrict__ w_sc,
                                int stride,
                                const int32_t* __restrict__ tile_exp,
                                const int32_t* __restrict__ tile_off,
                                const int32_t* __restrict__ tile_cnt,
                                const int32_t* __restrict__ total_tiles,
                                float* __restrict__ out_f32,
                                int8_t* __restrict__ out_i8,
                                float* __restrict__ out_sc,
                                int M, int K, float relu_clamp) {
  constexpr int EBM = 128, BN = 128, EKS = 2, ERW = 5;
  int tile_id = blockIdx.y;
  if (tile_id >= total_tiles[0]) return;

  __shared__ uint4 Xs[2][BN][ERW];
  __shared__ uint4 Ws[2][EBM][ERW];
  __shared__ float Xsc[2][EKS][BN];
  __shared__ alignas(16) float Wsf[2][EBM / 32][EKS][32];

  int tid    = threadIdx.x;
  int lane   = tid & 31;
  int sub    = lane & 15;
  int par    = lane >> 4;
  int wave   = tid >> 5;   // 0..7
  int wave_m = wave & 3;   // 0..3 -> 32 M-rows/wave
  int wave_n = wave >> 2;  // 0..1 -> 64 N-tokens/wave

  int exp_id  = tile_exp[tile_id];
  int t_off   = tile_off[tile_id];
  int t_cnt   = tile_cnt[tile_id];
  int n0      = wave_n * 64;
  int t_cnt_w = max(0, min(64, t_cnt - n0));
  int nt_w    = (t_cnt_w + 15) >> 4;  // 0..4
  int rb      = blockIdx.x * EBM;
  int row0    = rb + wave_m * 32;
  int kbs     = K >> 5;
  int stages  = kbs >> 1;

  size_t ebase = static_cast<size_t>(exp_id) * M + rb;

  // 256 threads load 128 * 4 = 512 uint4s of X (2 uint4s/thread, 100% coalesced)
  const int8_t* xsrc[2];
  int xr[2], xpart[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int idx  = tid + 256 * j;
    xr[j]    = idx >> 2;   // 0..127
    xpart[j] = idx & 3;    // 0..3
    xsrc[j]  = x_i8 + static_cast<size_t>(t_off + min(xr[j], t_cnt - 1)) * K + xpart[j] * 16;
  }
  // 256 threads load 128 * 2 = 256 floats of Xsc (1 float/thread)
  int sr = tid & 127;  // 0..127
  int sk = tid >> 7;   // 0..1
  const float* xssrc = x_sc + static_cast<size_t>(t_off + min(sr, t_cnt - 1)) * kbs + sk;

  // 256 threads load 128 * 2 = 256 raw MXFP4 uint4s of W (1 uint4/thread, 100% coalesced)
  int wr = tid >> 1;  // 0..127
  int wk = tid & 1;   // 0..1
  const uint8_t* wsrc = w_exps + (ebase + wr) * stride + wk * 16;

  // 256 threads load 4 * 2 * 32 = 256 UE8M0 scale bytes (1 byte/thread)
  const uint8_t* ssrc = w_sc + ((static_cast<size_t>(exp_id) * (M >> 5) + (rb >> 5) + wave_m) * kbs + wave_n) * 32 + lane;

  uint4 pre_x[2], pre_w;
  float pre_xs;
  uint8_t pre_s;

  auto fetch = [&](int st) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      pre_x[j] = *reinterpret_cast<const uint4*>(xsrc[j] + static_cast<size_t>(st) * 64);
    }
    pre_xs = xssrc[st * 2];
    pre_w  = *reinterpret_cast<const uint4*>(wsrc + static_cast<size_t>(st) * 32);
    pre_s  = ssrc[(st * 2) * 32];
  };
  auto dec_lo = [](const uint4& q) {
    return make_uint4(static_cast<uint32_t>(d_e2m1_i8(q.x & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8(q.y & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8(q.z & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8(q.w & 0x0F0F0F0Fu)));
  };
  auto dec_hi = [](const uint4& q) {
    return make_uint4(static_cast<uint32_t>(d_e2m1_i8((q.x >> 4) & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8((q.y >> 4) & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8((q.z >> 4) & 0x0F0F0F0Fu)),
                      static_cast<uint32_t>(d_e2m1_i8((q.w >> 4) & 0x0F0F0F0Fu)));
  };
  auto store = [&](int b) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      Xs[b][xr[j]][xpart[j]] = pre_x[j];
    }
    Xsc[b][sk][sr] = pre_xs;
    Ws[b][wr][wk * 2 + 0] = dec_lo(pre_w);
    Ws[b][wr][wk * 2 + 1] = dec_hi(pre_w);
    Wsf[b][wave_m][wave_n][lane] = d_e8m0_to_fp32_half(pre_s);
  };

  f32x8_t acc[4][2];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    acc[t][0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[t][1] = {0, 0, 0, 0, 0, 0, 0, 0};
  }

  fetch(0);
  store(0);
  __syncthreads();

  for (int st = 0; st < stages; ++st) {
    int b = st & 1;
    if (st + 1 < stages) fetch(st + 1);

    if (nt_w > 0) {
#pragma unroll
      for (int k = 0; k < EKS; ++k) {
        i32x4_t a[2][2];
        f32x8_t rs[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint4 u0 = Ws[b][wave_m * 32 + 16 * i + sub][k * 2 + 0];
          uint4 u1 = Ws[b][wave_m * 32 + 16 * i + sub][k * 2 + 1];
          a[i][0] = {static_cast<int>(u0.x), static_cast<int>(u0.y), static_cast<int>(u0.z), static_cast<int>(u0.w)};
          a[i][1] = {static_cast<int>(u1.x), static_cast<int>(u1.y), static_cast<int>(u1.z), static_cast<int>(u1.w)};
          float4 r0 = *reinterpret_cast<const float4*>(&Wsf[b][wave_m][k][par * 16 + 8 * i]);
          float4 r1 = *reinterpret_cast<const float4*>(&Wsf[b][wave_m][k][par * 16 + 8 * i + 4]);
          rs[i] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t < nt_w) {
            int cl = n0 + t * 16 + sub;
            uint4 x0u = Xs[b][cl][k * 2 + 0];
            uint4 x1u = Xs[b][cl][k * 2 + 1];
            i32x4_t x0 = {static_cast<int>(x0u.x), static_cast<int>(x0u.y), static_cast<int>(x0u.z), static_cast<int>(x0u.w)};
            i32x4_t x1 = {static_cast<int>(x1u.x), static_cast<int>(x1u.y), static_cast<int>(x1u.z), static_cast<int>(x1u.w)};
            float xs = Xsc[b][k][cl];
            i32x8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t c0 = z, c1 = z;
#if !defined(__gfx1200__) && !defined(__gfx1201__)
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[0][0], true, x0, z, false);
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[0][1], true, x1, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[1][0], true, x0, z, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[1][1], true, x1, c1, false);
#endif
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              acc[t][0][l] += static_cast<float>(c0[l]) * (rs[0][l] * xs);
              acc[t][1][l] += static_cast<float>(c1[l]) * (rs[1][l] * xs);
            }
          }
        }
      }
    }

    if (st + 1 < stages) store(b ^ 1);
    __syncthreads();
  }

  if (nt_w == 0) return;

  if constexpr (ACT) {
    // Fused ACT + PlanarActQ8 requantization with coalesced 16B linear uint4 stores via permlanex16 + v_perm_b32!
    int nb_out = M >> 5;
    int b_idx  = row0 >> 5;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < nt_w) {
        int cl = n0 + t * 16 + sub;
        float top = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            float v = d_relu_tanh_sqr(acc[t][i][l], relu_clamp);
            acc[t][i][l] = v;
            top = fmaxf(top, v);
          }
        }
        top = fmaxf(top, d_lane_xor<16>(top));
        float d  = top / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint32_t p[4] = {0, 0, 0, 0};
#pragma unroll
        for (int l = 0; l < 16; ++l) {
          int qi = max(-127, min(127, __float2int_rn(acc[t][l >> 3][l & 7] * id)));
          p[l >> 2] |= (static_cast<uint32_t>(static_cast<uint8_t>(qi)) << (8 * (l & 3)));
        }
        uint32_t send0 = (par == 0) ? p[2] : p[0];
        uint32_t send1 = (par == 0) ? p[3] : p[1];
        uint32_t recv0 = __builtin_amdgcn_permlanex16(send0, send0, 0x76543210u, 0xfedcba98u, false, false);
        uint32_t recv1 = __builtin_amdgcn_permlanex16(send1, send1, 0x76543210u, 0xfedcba98u, false, false);
        uint32_t ev0 = (par == 0) ? p[0] : recv0;
        uint32_t ev1 = (par == 0) ? p[1] : recv1;
        uint32_t od0 = (par == 0) ? recv0 : p[2];
        uint32_t od1 = (par == 0) ? recv1 : p[3];
        uint32_t u0 = __builtin_amdgcn_perm(od0, ev0, 0x05010400u);
        uint32_t u1 = __builtin_amdgcn_perm(od0, ev0, 0x07030602u);
        uint32_t u2 = __builtin_amdgcn_perm(od1, ev1, 0x05010400u);
        uint32_t u3 = __builtin_amdgcn_perm(od1, ev1, 0x07030602u);
        if (cl < t_cnt) {
          *reinterpret_cast<uint4*>(out_i8 + static_cast<size_t>(t_off + cl) * M + row0 + par * 16) = make_uint4(u0, u1, u2, u3);
          if (par == 0) out_sc[static_cast<size_t>(t_off + cl) * nb_out + b_idx] = d;
        }
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < nt_w) {
        int cl = n0 + t * 16 + sub;
        if (cl < t_cnt) {
          float* dst = out_f32 + static_cast<size_t>(t_off + cl) * M;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              dst[row0 + 16 * i + 2 * l + par] = acc[t][i][l];
            }
          }
        }
      }
    }
  }
}

// ---------- Native gfx1151 BF16 WMMA Grouped MoE (v_perm_b32 E2M1->BF16, 16-24 KB LDS, 2-4 WG/CU) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
using Bf16x16 = short __attribute__((ext_vector_type(16)));
using F32x8   = float __attribute__((ext_vector_type(8)));

// d_local_sync() is defined near top of file.

// Exact OCP MXFP4 (E2M1 x UE8M0) -> BF16 hardware v_perm_b32 decoder for GGUF split-half layout.
// Uses only 8 v_perm_b32 ops per 8 elements (no final interleave needed for split-half GGUF qs[0..15]).
struct BfTableE2M1 {
  uint32_t lo0, lo1, hi0, hi1;
  __device__ __forceinline__ explicit BfTableE2M1(unsigned e) {
    lo0 = (e & 1u) ? 0xc0800000u : 0x40008000u;
    lo1 = (e & 1u) ? 0xc0804000u : 0x4000c080u;
    if (e < 2u) lo0 = e ? 0xc0804000u : 0x60402000u;
    hi0 = (e >> 1) * 0x01010000u + ((e ? e - 1u : 0u) >> 1) * 256u;
    hi1 = ((e + 1u) >> 1) * 0x0101u + ((e + 2u) >> 1) * 0x01010000u;
  }
  __device__ __forceinline__ static uint32_t Perm(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(b, a, sel);
#else
    uint64_t data = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
    uint32_t res = 0;
    for (int j = 0; j < 4; ++j) {
      unsigned idx = (sel >> (j * 8)) & 7u;
      res |= static_cast<uint32_t>((data >> (idx * 8)) & 0xFFu) << (j * 8);
    }
    return res;
#endif
  }
  __device__ __forceinline__ void UnpackWord(uint32_t word,
                                             uint32_t& lo01, uint32_t& lo23,
                                             uint32_t& hi01, uint32_t& hi23) const {
    uint32_t even = word & 0x07070707u;
    uint32_t odd  = (word >> 4) & 0x07070707u;
    uint32_t l = Perm(lo0, lo1, even);
    uint32_t r = Perm(lo0, lo1, odd);
    uint32_t h = Perm(hi0, hi1, even) | ((word << 4) & 0x80808080u);
    uint32_t s = Perm(hi0, hi1, odd)  | (word & 0x80808080u);
    lo01 = Perm(l, h, 0x05010400u);
    lo23 = Perm(l, h, 0x07030602u);
    hi01 = Perm(r, s, 0x05010400u);
    hi23 = Perm(r, s, 0x07030602u);
  }
  __device__ __forceinline__ void UnpackSplit(uint4 raw, uint4 (&out)[4]) const {
    uint32_t a0, a1, b0, b1, a2, a3, b2, b3;
    UnpackWord(raw.x, a0, a1, b0, b1);
    UnpackWord(raw.y, a2, a3, b2, b3);
    out[0] = make_uint4(a0, a1, a2, a3);  // elements 0..7
    out[2] = make_uint4(b0, b1, b2, b3);  // elements 16..23
    UnpackWord(raw.z, a0, a1, b0, b1);
    UnpackWord(raw.w, a2, a3, b2, b3);
    out[1] = make_uint4(a0, a1, a2, a3);  // elements 8..15
    out[3] = make_uint4(b0, b1, b2, b3);  // elements 24..31
  }
};

__device__ __forceinline__ Bf16x16 d_join_bf16(uint4 lo, uint4 hi) {
  uint4 pair[2] = {lo, hi};
  return __builtin_bit_cast(Bf16x16, pair);
}

__global__ void __launch_bounds__(256)
k_moe_scatter_route(const int32_t* __restrict__ ids,
                    int32_t* __restrict__ exp_cur,
                    int32_t* __restrict__ unsort_pos,
                    int32_t* __restrict__ sorted_tok,
                    int n_pairs, int k_used) {
  int p = blockIdx.x * 256 + threadIdx.x;
  if (p >= n_pairs) return;
  if (ids[p] < 0) { unsort_pos[p] = -1; return; }  // the other GPU has it
  int pos = atomicAdd(&exp_cur[ids[p]], 1);
  unsort_pos[p] = pos;
  sorted_tok[pos] = p / k_used;
}

// Gather FP32 latent activations into striped BF16 [96][slots][8] for coalesced W1 reads
__global__ void __launch_bounds__(256)
k_moe_group_input_bf16(const float* __restrict__ lat_f32,
                       const int32_t* __restrict__ sorted_tok,
                       uint16_t* __restrict__ sorted_lat_bf16,
                       int slots) {
  constexpr int kVecs = 768 / 8;
  int i = blockIdx.x * 256 + threadIdx.x;
  int r = i / kVecs;
  int col = i % kVecs;
  if (r >= slots) return;
  int tok = sorted_tok[r];
  const float* src = lat_f32 + static_cast<size_t>(tok) * 768 + col * 8;
  float4 v0 = *reinterpret_cast<const float4*>(src);
  float4 v1 = *reinterpret_cast<const float4*>(src + 4);
  uint32_t p0 = static_cast<uint32_t>(d_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(d_f32_to_bf16(v0.y)) << 16);
  uint32_t p1 = static_cast<uint32_t>(d_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(d_f32_to_bf16(v0.w)) << 16);
  uint32_t p2 = static_cast<uint32_t>(d_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(d_f32_to_bf16(v1.y)) << 16);
  uint32_t p3 = static_cast<uint32_t>(d_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(d_f32_to_bf16(v1.w)) << 16);
  reinterpret_cast<uint4*>(sorted_lat_bf16)[static_cast<size_t>(col) * slots + r] = make_uint4(p0, p1, p2, p3);
}

// Gather already-BF16 latent activations into striped BF16 [96][slots][8] (0-ULP identical to k_moe_group_input_bf16!)
__global__ void __launch_bounds__(256)
k_moe_group_input_bf16_from_bf16(const uint16_t* __restrict__ lat_bf16,
                                 const int32_t* __restrict__ sorted_tok,
                                 uint16_t* __restrict__ sorted_lat_bf16,
                                 int slots, const int32_t* __restrict__ last_off, const int32_t* __restrict__ last_cnt) {
  constexpr int kVecs = 768 / 8;
  int i = blockIdx.x * 256 + threadIdx.x;
  int r = i / kVecs;
  int col = i % kVecs;
  if (r >= slots || (last_off != nullptr && r >= last_off[0] + last_cnt[0])) return;  // the rest of the orders is on the other GPU
  int tok = sorted_tok[r];
  const uint4 v = reinterpret_cast<const uint4*>(lat_bf16 + static_cast<size_t>(tok) * 768 + col * 8)[0];
  reinterpret_cast<uint4*>(sorted_lat_bf16)[static_cast<size_t>(col) * slots + r] = v;
}

__global__ void __launch_bounds__(256)
k_moe_grouped_reduce_bf16(const float* __restrict__ sorted_lat_out,
                          const int32_t* __restrict__ unsort_pos,
                          const float* __restrict__ exp_weights,
                          uint16_t* __restrict__ out_lat_bf16,
                          int k_used, int lat_dim) {
  int r   = blockIdx.x * blockDim.x + threadIdx.x;
  int tok = blockIdx.y;
  if (r >= lat_dim) return;
  float total = 0.0f;
  int base = tok * k_used;
  for (int s = 0; s < k_used; ++s) {
    int pos = unsort_pos[base + s];
    if (pos < 0) continue;
    total += exp_weights[base + s] * sorted_lat_out[static_cast<size_t>(pos) * lat_dim + r];
  }
  out_lat_bf16[static_cast<size_t>(tok) * lat_dim + r] = d_f32_to_bf16(total);
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = d_bf16_to_f32(src[i]);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// The card: every lane holds 8 of the 16 k values (lanes 16..31 the second half); result rows are 0..7 | 8..15, not even | odd.
#define BFMM_LOAD(S, p, i0, i1) __builtin_bit_cast(Bf16x8, S[(p) + ((threadIdx.x >> 4) & 1)][((threadIdx.x >> 4) & 1) ? (i1) : (i0)])
#define BFMM(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)
#define BFMM_ROW(k, half) ((half) * 8 + (k))
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using BfmmIn = Bf16x8;
#else
#define BFMM_LOAD(S, p, i0, i1) d_join_bf16(S[p][i0], S[(p) + 1][i1])
#define BFMM(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)
#define BFMM_ROW(k, half) (2 * (k) + (half))
using BfmmIn = Bf16x16;
#endif

struct Bf16W1Stage {
  uint4 a[4][128];
  uint4 b[4][128];
};

template <int M>
__device__ __forceinline__ void d_moe_bf16_w1_body(
    Bf16W1Stage& stage,
    const uint4* __restrict__ sorted_lat_u4,
    const uint8_t* __restrict__ w_up_w,
    const uint8_t* __restrict__ w_up_sc,
    int w_stride,
    uint16_t* __restrict__ sorted_h_bf16,
    int exp_id, int base, int span, int slots, float relu_clamp) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  constexpr int groups = M / 16;
  constexpr int loads  = (M + 31) / 32;
  const int t     = threadIdx.x;
  const int wave  = t >> 5;
  const int lane  = t & 31;
  const int first = blockIdx.x * 128;
  const int col   = first + t;
  const int c0    = wave * 32 + (lane & 15);

  const uint8_t* w_row = w_up_w + (static_cast<size_t>(exp_id) * 4096 + col) * w_stride;
  const size_t sc_base = (static_cast<size_t>(exp_id) * (4096 >> 5) + (col >> 5)) * 24;
  const int sc_slot    = d_slot_of(col & 31);

  F32x8 acc[groups][2];
#pragma unroll
  for (int m = 0; m < groups; ++m) {
    acc[m][0] = F32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[m][1] = F32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

#pragma unroll 1
  for (int j = 0; j < 768; j += 32) {
    uint4 inputs[loads];
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      int r = i * 32 + lane;
      inputs[i] = sorted_lat_u4[static_cast<size_t>((j >> 3) + wave) * slots + base + min(r, span - 1)];
    }
    uint4 raw = *reinterpret_cast<const uint4*>(w_row + (j >> 1));
    uint8_t e = w_up_sc[(sc_base + (j >> 5)) * 32 + sc_slot];
    uint4 b_dec[4];
    BfTableE2M1(e).UnpackSplit(raw, b_dec);

    if (j) d_local_sync();
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      int r = i * 32 + lane;
      if (r < M) stage.a[wave][r] = inputs[i];
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      stage.b[p][t] = b_dec[p];
    }
    d_local_sync();

#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      BfmmIn b0 = BFMM_LOAD(stage.b, p, c0, c0);
      BfmmIn b1 = BFMM_LOAD(stage.b, p, c0 + 16, c0 + 16);
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        int a_row = m * 16 + (lane & 15);
        BfmmIn a = BFMM_LOAD(stage.a, p, a_row, a_row);
        acc[m][0] = BFMM(a, b0, acc[m][0]);
        acc[m][1] = BFMM(a, b1, acc[m][1]);
      }
    }
  }

  const int out_col = first + c0;
  const size_t strip_off = static_cast<size_t>(out_col >> 6) * slots;
  const int in_strip = out_col & 63;
#pragma unroll
  for (int m = 0; m < groups; ++m) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int r = m * 16 + BFMM_ROW(k, lane >> 4);
      if (r >= span) continue;
      size_t off = (strip_off + (base + r)) * 64 + in_strip;
      sorted_h_bf16[off]      = d_f32_to_bf16(d_relu_tanh_sqr(acc[m][0][k], relu_clamp));
      sorted_h_bf16[off + 16] = d_f32_to_bf16(d_relu_tanh_sqr(acc[m][1][k], relu_clamp));
    }
  }
#endif
}

__global__ void __launch_bounds__(128)
k_moe_bf16_w1(const uint16_t* __restrict__ sorted_lat_bf16,
              const uint8_t* __restrict__ w_up_w,
              const uint8_t* __restrict__ w_up_sc,
              int w_stride,
              const int32_t* __restrict__ tile_exp,
              const int32_t* __restrict__ tile_off,
              const int32_t* __restrict__ tile_cnt,
              const int32_t* __restrict__ total_tiles,
              uint16_t* __restrict__ sorted_h_bf16,
              int slots, float relu_clamp) {
  int tile_id = blockIdx.y;
  if (tile_id >= total_tiles[0]) return;
  int span = tile_cnt[tile_id];
  if (span <= 0) return;
  int exp_id = tile_exp[tile_id];
  int base   = tile_off[tile_id];
  __shared__ Bf16W1Stage stage;
  const uint4* lat_u4 = reinterpret_cast<const uint4*>(sorted_lat_bf16);
  if (span <= 16)      d_moe_bf16_w1_body<16>(stage, lat_u4, w_up_w, w_up_sc, w_stride, sorted_h_bf16, exp_id, base, span, slots, relu_clamp);
  else if (span <= 32) d_moe_bf16_w1_body<32>(stage, lat_u4, w_up_w, w_up_sc, w_stride, sorted_h_bf16, exp_id, base, span, slots, relu_clamp);
  else if (span <= 64) d_moe_bf16_w1_body<64>(stage, lat_u4, w_up_w, w_up_sc, w_stride, sorted_h_bf16, exp_id, base, span, slots, relu_clamp);
  else if (span <= 96) d_moe_bf16_w1_body<96>(stage, lat_u4, w_up_w, w_up_sc, w_stride, sorted_h_bf16, exp_id, base, span, slots, relu_clamp);
  else                 d_moe_bf16_w1_body<128>(stage, lat_u4, w_up_w, w_up_sc, w_stride, sorted_h_bf16, exp_id, base, span, slots, relu_clamp);
}

struct Bf16W2Stage {
  uint4 a[8][128];
  uint4 b[8][64];
};

template <int M>
__device__ __forceinline__ void d_moe_bf16_w2_body(
    Bf16W2Stage& stage,
    const uint4* __restrict__ sorted_h_u4,
    const uint8_t* __restrict__ w_down_w,
    const uint8_t* __restrict__ w_down_sc,
    int w_stride,
    float* __restrict__ out_sorted,
    int exp_id, int base, int span, int slots) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
  constexpr int aLoads  = M / 16;
  constexpr int groups  = (M <= 64) ? (M / 16) : (M / 32);
  constexpr int outputs = (M <= 64) ? 1 : 2;
  const int t         = threadIdx.x;
  const int lane      = t & 31;
  const int wave      = t >> 5;
  const int first     = blockIdx.x * 64;
  const int r0        = (M <= 64) ? 0 : (t >> 6) * groups * 16;
  const int c0        = (M <= 64) ? (wave * 16 + (lane & 15)) : ((wave & 1) * 32 + (lane & 15));
  const int row_local = t >> 1;
  const int k_half    = t & 1;
  const int w_col     = first + row_local;

  const uint8_t* w_row = w_down_w + (static_cast<size_t>(exp_id) * 768 + w_col) * w_stride;
  const size_t sc_base = (static_cast<size_t>(exp_id) * (768 >> 5) + (w_col >> 5)) * 128;
  const int sc_slot    = d_slot_of(w_col & 31);

  F32x8 acc[groups][outputs];
#pragma unroll
  for (int m = 0; m < groups; ++m)
#pragma unroll
    for (int h = 0; h < outputs; ++h)
      acc[m][h] = F32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  uint4 raw = *reinterpret_cast<const uint4*>(w_row + ((k_half * 32) >> 1));
  uint8_t e_code = w_down_sc[(sc_base + k_half) * 32 + sc_slot];

#pragma unroll 1
  for (int j = 0; j < 4096; j += 64) {
    uint4 b_dec[4];
    BfTableE2M1(e_code).UnpackSplit(raw, b_dec);
    if (j) d_local_sync();
#pragma unroll
    for (int l = 0; l < aLoads; ++l) {
      int r = 16 * l + (t >> 3);
      int grouped = base + min(r, span - 1);
      size_t at = (static_cast<size_t>(j >> 6) * slots + grouped) * 8 + (t & 7);
      stage.a[t & 7][r ^ (t & 7)] = sorted_h_u4[at];
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      stage.b[k_half * 4 + p][row_local ^ (k_half * 4)] = b_dec[p];
    }
    int j_next = j + 64;
    if (j_next < 4096) {
      raw = *reinterpret_cast<const uint4*>(w_row + ((j_next + k_half * 32) >> 1));
      e_code = w_down_sc[(sc_base + ((j_next >> 5) + k_half)) * 32 + sc_slot];
    }
    d_local_sync();

#pragma unroll
    for (int p = 0; p < 8; p += 2) {
      Bf16x16 rhs[outputs];
#pragma unroll
      for (int h = 0; h < outputs; ++h) {
        int col = (c0 + 16 * h) ^ (p & 4);
        rhs[h] = d_join_bf16(stage.b[p][col], stage.b[p + 1][col]);
      }
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        int row = r0 + m * 16 + (lane & 15);
        Bf16x16 lhs = d_join_bf16(stage.a[p][row ^ p], stage.a[p + 1][row ^ (p + 1)]);
#pragma unroll
        for (int h = 0; h < outputs; ++h) {
          acc[m][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lhs, rhs[h], acc[m][h]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < groups; ++m) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int row = r0 + m * 16 + 2 * k + (lane >> 4);
      if (row >= span) continue;
      float* dst = out_sorted + static_cast<size_t>(base + row) * 768 + first + c0;
#pragma unroll
      for (int h = 0; h < outputs; ++h) {
        dst[16 * h] = acc[m][h][k];
      }
    }
  }
#endif
}

__global__ void __launch_bounds__(128)
k_moe_bf16_w2(const uint16_t* __restrict__ sorted_h_bf16,
              const uint8_t* __restrict__ w_down_w,
              const uint8_t* __restrict__ w_down_sc,
              int w_stride,
              const int32_t* __restrict__ tile_exp,
              const int32_t* __restrict__ tile_off,
              const int32_t* __restrict__ tile_cnt,
              const int32_t* __restrict__ total_tiles,
              float* __restrict__ out_sorted,
              int slots) {
  int tile_id = blockIdx.y;
  if (tile_id >= total_tiles[0]) return;
  int span = tile_cnt[tile_id];
  if (span <= 0) return;
  int exp_id = tile_exp[tile_id];
  int base   = tile_off[tile_id];
  __shared__ Bf16W2Stage stage;
  const uint4* h_u4 = reinterpret_cast<const uint4*>(sorted_h_bf16);
  if (span <= 16)      d_moe_bf16_w2_body<16>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
  else if (span <= 32) d_moe_bf16_w2_body<32>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
  else if (span <= 48) d_moe_bf16_w2_body<48>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
  else if (span <= 64) d_moe_bf16_w2_body<64>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
  else if (span <= 96) d_moe_bf16_w2_body<96>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
  else                 d_moe_bf16_w2_body<128>(stage, h_u4, w_down_w, w_down_sc, w_stride, out_sorted, exp_id, base, span, slots);
}

// Second expert matrix stored by column: [expert][3 blocks of 256 rows][4096 columns][128 bytes], one cache line per
// column and block. Only columns whose input is not zero in one of the rows are read (about 13 to 20 %).
//   Lane L owns bytes 4L..4L+3: byte i = row 8L+i in the low nibble, row 8L+4+i in the high one.
//   Scales: [expert][block of 256 rows][block of 32 columns][256], one byte per row.
// Bit-identical to k_moe_planar_down_grouped: whole-number sums per 32 columns, then its float order: four blocks per
// lane, then the tree 16, 8, 4, 2, 1. Wave w of 8 stands for its lanes w, w+8, w+16, w+24.
template <int CNT>
struct ColDown {
  static constexpr int R = 8;
  struct Val { float v[CNT][R]; };
  const uint8_t* w; const uint8_t* sc;
  const float* xs[CNT];
  int x[CNT][16];                 // this lane's input byte of the wave's 16 blocks
  uint32_t mask[16];              // columns that are not zero
  int wave, lane;

  __device__ __forceinline__ void Four(const uint32_t* q, const int* c, int n, int at, int (&s)[CNT][R]) const {
    uint32_t a0 = __builtin_amdgcn_perm(q[1], q[0], 0x05010400u), a1 = __builtin_amdgcn_perm(q[3], q[2], 0x05010400u);
    uint32_t b0 = __builtin_amdgcn_perm(q[1], q[0], 0x07030602u), b1 = __builtin_amdgcn_perm(q[3], q[2], 0x07030602u);
    const uint32_t t[4] = {__builtin_amdgcn_perm(a1, a0, 0x05040100u), __builtin_amdgcn_perm(a1, a0, 0x07060302u),
                           __builtin_amdgcn_perm(b1, b0, 0x05040100u), __builtin_amdgcn_perm(b1, b0, 0x07060302u)};
    int xv[CNT];
#pragma unroll
    for (int u = 0; u < CNT; ++u) {
      uint32_t v = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v |= i < n ? (static_cast<uint32_t>(__builtin_amdgcn_readlane(x[u][at], c[i])) & 0xFFu) << (8 * i) : 0u;
      xv[u] = static_cast<int>(v);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int lo = d_e2m1_i8(t[r] & 0x0F0F0F0Fu), hi = d_e2m1_i8((t[r] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
      for (int u = 0; u < CNT; ++u) { s[u][r] = d_sdot4(lo, xv[u], s[u][r]); s[u][r + 4] = d_sdot4(hi, xv[u], s[u][r + 4]); }
    }
  }
  template <int J>
  __device__ __forceinline__ Val Leaf() const {
    Val a;
#pragma unroll
    for (int u = 0; u < CNT; ++u)
#pragma unroll
      for (int r = 0; r < R; ++r) a.v[u][r] = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int at = J * 4 + k, b = wave + 8 * J + 32 * k;
      uint32_t m = mask[at];
      if (m == 0u) continue;
      int s[CNT][R];
#pragma unroll
      for (int u = 0; u < CNT; ++u)
#pragma unroll
        for (int r = 0; r < R; ++r) s[u][r] = 0;
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(sc + static_cast<uint32_t>(b) * 256u) + 2 * lane;
      const uint32_t s0 = sp[0], s1 = sp[1];
      const uint32_t* wb = reinterpret_cast<const uint32_t*>(w + static_cast<uint32_t>(b) * 4096u);  // 32 columns x 128 bytes
      while (m) {
        int c[8]; uint32_t q[8];
        const int n = min(__builtin_popcount(m), 8);
        int last = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { if (m) { last = __builtin_ctz(m); m &= m - 1; } c[i] = last; }
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = wb[c[i] * 32 + lane];
        if (n > 4) {
#pragma unroll
          for (int i = 4; i < 8; ++i) { if (m) { last = __builtin_ctz(m); m &= m - 1; } c[i] = last; }
#pragma unroll
          for (int i = 4; i < 8; ++i) q[i] = wb[c[i] * 32 + lane];
          Four(q, c, 4, at, s);
          Four(q + 4, c + 4, n - 4, at, s);
        } else {
          Four(q, c, n, at, s);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float wd = d_e8m0_to_fp32_half(static_cast<uint8_t>((r < 4 ? s0 : s1) >> ((r & 3) * 8)));
#pragma unroll
        for (int u = 0; u < CNT; ++u) a.v[u][r] += static_cast<float>(s[u][r]) * (wd * xs[u][b]);
      }
    }
    return a;
  }
  template <int S, int J>
  __device__ __forceinline__ Val Tree() const {
    if constexpr (S == 4) return Leaf<J>();
    else {
      Val a = Tree<2 * S, J>();
      const Val b = Tree<2 * S, J + S>();
#pragma unroll
      for (int u = 0; u < CNT; ++u)
#pragma unroll
        for (int r = 0; r < R; ++r) a.v[u][r] += b.v[u][r];
      return a;
    }
  }
};

// CNT rows that share expert e, starting at `first` in the group's slot list (nullptr: the row is slot `slot`).
template <int CNT>
__device__ __forceinline__ void d_col_down(const int8_t* h, const float* hs, const uint8_t* w, const uint8_t* sc,
                                           int e, const int32_t* slots, int slot, float* out, float (&sh)[2 * 8 * 8 * 32]) {
  const int rb = static_cast<int>(blockIdx.x), lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
  ColDown<CNT> k;
  k.w = w + (static_cast<size_t>(e) * 3 + rb) * (4096u * 128u);
  k.sc = sc + (static_cast<size_t>(e) * 3 + rb) * (128u * 256u);
  k.wave = wave; k.lane = lane;
  int sl[CNT];
#pragma unroll
  for (int u = 0; u < CNT; ++u) {
    sl[u] = slots ? slots[u] : slot;
    k.xs[u] = hs + static_cast<size_t>(sl[u]) * 128;
    const int8_t* x = h + static_cast<size_t>(sl[u]) * 4096 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) k.x[u][j * 4 + i] = x[(wave + 8 * j + 32 * i) * 32];
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int any = 0;
#pragma unroll
    for (int u = 0; u < CNT; ++u) any |= k.x[u][i];
    k.mask[i] = static_cast<uint32_t>(__ballot(any != 0));
  }
  const typename ColDown<CNT>::Val v = k.template Tree<1, 0>();
#pragma unroll
  for (int u = 0; u < CNT; ++u)
#pragma unroll
    for (int r = 0; r < 8; ++r) sh[((u * 8 + wave) * 8 + r) * 32 + lane] = v.v[u][r];
  d_local_sync();
  if (wave == 0) {
#pragma unroll
    for (int u = 0; u < CNT; ++u)
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float t[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) t[i] = sh[((u * 8 + i) * 8 + r) * 32 + lane];
#pragma unroll
        for (int s = 4; s >= 1; s /= 2)
#pragma unroll
          for (int i = 0; i < s; ++i) t[i] += t[i + s];
        out[static_cast<size_t>(sl[u]) * 768 + rb * 256 + lane * 8 + r] = t[0];
      }
  }
  d_local_sync();
}

__global__ void __launch_bounds__(256)
k_moe_col_down_grouped(const int8_t* __restrict__ h_i8, const float* __restrict__ h_sc,
                       const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_sc,
                       const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_cnt,
                       const int32_t* __restrict__ grp_slots, const int32_t* __restrict__ n_groups,
                       float* __restrict__ slot_lat_out) {
  __shared__ float sh[2 * 8 * 8 * 32];
  const int g = static_cast<int>(blockIdx.y);
  if (g >= n_groups[0]) return;
  const int e = grp_exp[g], n = grp_cnt[g];
  int i = 0;
  for (; i + 2 <= n; i += 2) d_col_down<2>(h_i8, h_sc, w, w_sc, e, grp_slots + g * 8 + i, 0, slot_lat_out, sh);
  if (i < n) d_col_down<1>(h_i8, h_sc, w, w_sc, e, grp_slots + g * 8 + i, 0, slot_lat_out, sh);
}

// One row: every slot has its own expert.
__global__ void __launch_bounds__(256)
k_moe_col_down_slots(const int8_t* __restrict__ h_i8, const float* __restrict__ h_sc,
                     const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_sc,
                     const int32_t* __restrict__ ids, float* __restrict__ slot_lat_out) {
  __shared__ float sh[2 * 8 * 8 * 32];
  const int s = static_cast<int>(blockIdx.y);
  d_col_down<1>(h_i8, h_sc, w, w_sc, ids[s], nullptr, s, slot_lat_out, sh);
}

// BfTableE2M1 for scale codes >= 2, half the work: with m = e >> 1, o = e & 1 the high bytes of 0 .5 1 1.5 | 2 3 4 6 times 2^(e-127) are
// 0, m-1+o, m, m | m+o, m+o, m+1, m+1; the low bytes depend on o only. For e >= 2 (checked while loading).
struct BfTableFast {
  uint32_t lo0, lo1, hi0, hi1;
  __device__ __forceinline__ explicit BfTableFast(uint32_t e) {
    const uint32_t M = __builtin_amdgcn_perm(0u, e >> 1, 0x00000000u);
    const bool o = (e & 1u) != 0u;
    lo0 = o ? 0xc0800000u : 0x40008000u;
    lo1 = o ? 0xc0804000u : 0x4000c080u;
    hi0 = (M & 0xFFFFFF00u) - (o ? 0u : 0x100u);
    hi1 = M + (o ? 0x01010101u : 0x01010000u);
  }
};
// ---- column layout
// Row number in the shared memory: 16 neighbouring rows (reading) and the 16 rows a wave writes at once (every second
// and every eighth one) both land in different banks. Without it up to 8 threads wait for the same bank.
__device__ __forceinline__ int d_bank_row(int r) { return r ^ (((r >> 4) & 1) | ((r >> 3) & 4)); }

template <int M>
__device__ __forceinline__ void d_moe_col_w2_body(
    Bf16W2Stage& stage,
    const uint4* __restrict__ sorted_h_u4,
    const uint8_t* __restrict__ w_down_w,
    const uint8_t* __restrict__ w_down_sc,
        float* __restrict__ out_sorted,
    int exp_id, int base, int span, int slots) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  constexpr int aLoads  = M / 16;
  constexpr int groups  = (M <= 64) ? (M / 16) : (M / 32);
  constexpr int outputs = (M <= 64) ? 1 : 2;
  const int t         = threadIdx.x;
  const int lane      = t & 31;
  const int wave      = t >> 5;
  const int first     = blockIdx.x * 64;
  const int r0        = (M <= 64) ? 0 : (t >> 6) * groups * 16;
  const int c0        = (M <= 64) ? (wave * 16 + (lane & 15)) : ((wave & 1) * 32 + (lane & 15));
  const int r4 = t & 15, cg = t >> 4;                       // 4 rows x 8 columns per thread
  const int R = 8 * (r4 >> 1) + 2 * (r4 & 1);               // rows R, R+1 (low nibbles), R+4, R+5 (high nibbles)
  const int rb = first >> 8, in = first & 255;
  const uint8_t* wb = w_down_w + (static_cast<size_t>(exp_id) * 3 + rb) * (4096u * 128u) + (in >> 1) + 2 * r4;
  const uint8_t* sb = w_down_sc + (static_cast<size_t>(exp_id) * 3 + rb) * (128u * 256u) + in + R;
  auto load = [&](int j, uint32_t (&q)[8], uint32_t& e0, uint32_t& e1) {
    const uint8_t* p = wb + static_cast<size_t>(j + 8 * cg) * 128u;
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = *reinterpret_cast<const uint16_t*>(p + 128 * k);
    const uint8_t* e = sb + static_cast<size_t>((j >> 5) + (cg >> 2)) * 256u;
    e0 = *reinterpret_cast<const uint16_t*>(e); e1 = *reinterpret_cast<const uint16_t*>(e + 4);
  };

  F32x8 acc[groups][outputs];
#pragma unroll
  for (int m = 0; m < groups; ++m)
#pragma unroll
    for (int h = 0; h < outputs; ++h)
      acc[m][h] = F32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  uint32_t q[8], e0, e1;
  load(0, q, e0, e1);

#pragma unroll 1
  for (int j = 0; j < 4096; j += 64) {
    uint4 dec[4];
    {
      auto P = [](uint32_t lo, uint32_t hi, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); };
      uint32_t a0 = P(q[0], q[1], 0x05010400u), a1 = P(q[2], q[3], 0x05010400u), a2 = P(q[4], q[5], 0x05010400u), a3 = P(q[6], q[7], 0x05010400u);
      uint32_t wd[2][2] = {{P(a0, a1, 0x05040100u), P(a2, a3, 0x05040100u)}, {P(a0, a1, 0x07060302u), P(a2, a3, 0x07060302u)}};
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        BfTableFast tl((e0 >> (8 * r)) & 255u), th((e1 >> (8 * r)) & 255u);
        uint32_t x[4], y[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t w = wd[r][h], ev = w & 0x07070707u, od = (w >> 4) & 0x07070707u;
          uint32_t l = P(tl.lo0, tl.lo1, ev), g = P(tl.hi0, tl.hi1, ev) | ((w << 4) & 0x80808080u);
          uint32_t m = P(th.lo0, th.lo1, od), n = P(th.hi0, th.hi1, od) | (w & 0x80808080u);
          x[2 * h] = P(l, g, 0x05010400u); x[2 * h + 1] = P(l, g, 0x07030602u);
          y[2 * h] = P(m, n, 0x05010400u); y[2 * h + 1] = P(m, n, 0x07030602u);
        }
        dec[r] = make_uint4(x[0], x[1], x[2], x[3]); dec[2 + r] = make_uint4(y[0], y[1], y[2], y[3]);
      }
    }
    if (j) d_local_sync();
#pragma unroll
    for (int l = 0; l < aLoads; ++l) {
      int r = 16 * l + (t >> 3);
      int grouped = base + min(r, span - 1);
      size_t at = (static_cast<size_t>(j >> 6) * slots + grouped) * 8 + (t & 7);
      stage.a[t & 7][r ^ (t & 7)] = sorted_h_u4[at];
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) stage.b[cg][d_bank_row(R + (r & 1) + (r >> 1) * 4) ^ (cg & 4)] = dec[r];
    int j_next = j + 64;
    if (j_next < 4096) {
      load(j_next, q, e0, e1);
    }
    d_local_sync();

#pragma unroll
    for (int p = 0; p < 8; p += 2) {
      BfmmIn rhs[outputs];
#pragma unroll
      for (int h = 0; h < outputs; ++h) {
        int col = d_bank_row(c0 + 16 * h) ^ (p & 4);
        rhs[h] = BFMM_LOAD(stage.b, p, col, col);
      }
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        int row = r0 + m * 16 + (lane & 15);
        BfmmIn lhs = BFMM_LOAD(stage.a, p, row ^ p, row ^ (p + 1));
#pragma unroll
        for (int h = 0; h < outputs; ++h) {
          acc[m][h] = BFMM(lhs, rhs[h], acc[m][h]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < groups; ++m) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int row = r0 + m * 16 + BFMM_ROW(k, lane >> 4);
      if (row >= span) continue;
      float* dst = out_sorted + static_cast<size_t>(base + row) * 768 + first + c0;
#pragma unroll
      for (int h = 0; h < outputs; ++h) {
        dst[16 * h] = acc[m][h][k];
      }
    }
  }
#endif
}

__global__ void __launch_bounds__(128)
k_moe_col_bf16_w2(const uint16_t* __restrict__ sorted_h_bf16,
              const uint8_t* __restrict__ w_down_w,
              const uint8_t* __restrict__ w_down_sc,
                            const int32_t* __restrict__ tile_exp,
              const int32_t* __restrict__ tile_off,
              const int32_t* __restrict__ tile_cnt,
              const int32_t* __restrict__ total_tiles,
              float* __restrict__ out_sorted,
              int slots) {
  int tile_id = blockIdx.y;
  if (tile_id >= total_tiles[0]) return;
  int span = tile_cnt[tile_id];
  if (span <= 0) return;
  int exp_id = tile_exp[tile_id];
  int base   = tile_off[tile_id];
  __shared__ Bf16W2Stage stage;
  const uint4* h_u4 = reinterpret_cast<const uint4*>(sorted_h_bf16);
  if (span <= 16)      d_moe_col_w2_body<16>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
  else if (span <= 32) d_moe_col_w2_body<32>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
  else if (span <= 48) d_moe_col_w2_body<48>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
  else if (span <= 64) d_moe_col_w2_body<64>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
  else if (span <= 96) d_moe_col_w2_body<96>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
  else                 d_moe_col_w2_body<128>(stage, h_u4, w_down_w, w_down_sc, out_sorted, exp_id, base, span, slots);
}

__global__ void __launch_bounds__(128)
k_repack_mxfp4_to_col(const BlockMxfp4* __restrict__ src, uint8_t* __restrict__ dst_w, uint8_t* __restrict__ dst_sc,
                      uint32_t* __restrict__ low_scales, int n_experts, int nb) {
  const int g8 = static_cast<int>(blockIdx.x), kb = static_cast<int>(blockIdx.y);  // 8 rows, 32 columns
  const int e = g8 / 96, row = (g8 % 96) * 8, rb = row >> 8, lane8 = (row & 255) >> 3;
  if (e >= n_experts || kb >= nb) return;
  const int c = threadIdx.x & 31, i = threadIdx.x >> 5;
  const BlockMxfp4& lo = src[(static_cast<size_t>(e) * 768 + row + i) * nb + kb];
  const BlockMxfp4& hi = src[(static_cast<size_t>(e) * 768 + row + i + 4) * nb + kb];
  const int sh = c < 16 ? 0 : 4;
  const uint8_t b = static_cast<uint8_t>(((lo.qs[c & 15] >> sh) & 15) | (((hi.qs[c & 15] >> sh) & 15) << 4));
  dst_w[(static_cast<size_t>(e) * 3 + rb) * (static_cast<size_t>(nb) * 32 * 128) + static_cast<size_t>(kb * 32 + c) * 128 + lane8 * 4 + i] = b;
  if (c == 0) {
    uint8_t* s = dst_sc + (static_cast<size_t>(e) * 3 + rb) * (static_cast<size_t>(nb) * 256) + static_cast<size_t>(kb) * 256 + (row & 255) + i;
    s[0] = lo.e; s[4] = hi.e;
    if (lo.e < 2 || hi.e < 2) atomicAdd(low_scales, 1u);
  }
}

// ---------- Reading prompts: the card computes a share of its hot experts itself (TOBU_NEMO_SPLIT_PF_CARD) ----------
// In the order of the hot list as many experts as fit under `cap` orders; card_of[e] = place in the hot list or -1.
__global__ void __launch_bounds__(512)
k_pf_card_choose(const int32_t* __restrict__ exp_cnt, const int16_t* __restrict__ hot_map, int16_t* __restrict__ card_of,
                 int n_experts, int cap) {
  __shared__ int16_t sh_inv[512];
  __shared__ int16_t sh_out[512];
  const int e = threadIdx.x;
  sh_inv[e] = -1; sh_out[e] = -1;
  __syncthreads();
  if (e < n_experts && hot_map[e] >= 0) sh_inv[hot_map[e]] = static_cast<int16_t>(e);
  __syncthreads();
  if (e == 0) {
    int sum = 0;
    for (int c = 0; c < 512; ++c) {
      const int x = sh_inv[c];
      if (x < 0) continue;
      const int n = exp_cnt[x];
      if (n > 0 && sum + n <= cap) { sum += n; sh_out[x] = static_cast<int16_t>(c); }
    }
  }
  __syncthreads();
  if (e < n_experts) card_of[e] = sh_out[e];
}

__global__ void __launch_bounds__(256)
k_pf_card_ids(const int32_t* __restrict__ ids, const int16_t* __restrict__ card_of, int32_t* __restrict__ ids_igpu,
              int32_t* __restrict__ ids_card, int n_pairs) {
  const int p = blockIdx.x * 256 + threadIdx.x;
  if (p >= n_pairs) return;
  const int c = card_of[ids[p]];
  ids_igpu[p] = c >= 0 ? -1 : ids[p];
  ids_card[p] = c;
}

__global__ void __launch_bounds__(256)
k_pf_card_add(float* __restrict__ lat, const float* __restrict__ add, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) lat[i] += add[i];
}

// ---------- Provably Lossless Cauchy-Schwarz Q4 lm_head Screen (exact PlanarQ8 rescore) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
__device__ __forceinline__ void d_accum_err4(uint32_t w_i8, int q_i8, float wd8, float wd4,
                                             float& ee, float& ww) {
  uint32_t qu = static_cast<uint32_t>(q_i8);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float wf = static_cast<float>(static_cast<int8_t>((w_i8 >> (k * 8)) & 0xFFu)) * wd8;
    float qf = static_cast<float>(static_cast<int8_t>((qu >> (k * 8)) & 0xFFu)) * wd4;
    float df = wf - qf;
    ee = fmaf(df, df, ee);
    ww = fmaf(wf, wf, ww);
  }
}

__global__ void __launch_bounds__(128)
k_head_screen_build_radius(const int8_t* __restrict__ W8,
                           const uint16_t* __restrict__ W8sc,
                           int stride8,
                           const uint8_t* __restrict__ W4,
                           const uint16_t* __restrict__ W4sc,
                           int stride4,
                           float* __restrict__ out_radius,
                           int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = blockIdx.x * 4 + wave;
  if (row >= M) return;

  int nb = K >> 5;
  const int8_t*   w8_row = W8 + static_cast<size_t>(row) * stride8;
  const uint16_t* w8sc_g = W8sc + static_cast<size_t>(row >> 5) * nb * 32 + d_slot_of(row & 31);
  const uint8_t*  w4_row = W4 + static_cast<size_t>(row) * stride4;
  const uint16_t* w4sc_g = W4sc + static_cast<size_t>(row >> 5) * nb * 32 + d_slot_of(row & 31);

  float ee = 0.0f, ww = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const uint4* wp = reinterpret_cast<const uint4*>(w8_row + (b << 5));
    uint4 w0 = wp[0];
    uint4 w1 = wp[1];
    float wd8 = d_bf16_to_f32(w8sc_g[static_cast<size_t>(b) * 32]);

    uint4 wq = *reinterpret_cast<const uint4*>(w4_row + (b << 4));
    int wlo0 = d_iq4nl_i8(wq.x & 0x0F0F0F0Fu);
    int wlo1 = d_iq4nl_i8(wq.y & 0x0F0F0F0Fu);
    int wlo2 = d_iq4nl_i8(wq.z & 0x0F0F0F0Fu);
    int wlo3 = d_iq4nl_i8(wq.w & 0x0F0F0F0Fu);
    int whi0 = d_iq4nl_i8((wq.x >> 4) & 0x0F0F0F0Fu);
    int whi1 = d_iq4nl_i8((wq.y >> 4) & 0x0F0F0F0Fu);
    int whi2 = d_iq4nl_i8((wq.z >> 4) & 0x0F0F0F0Fu);
    int whi3 = d_iq4nl_i8((wq.w >> 4) & 0x0F0F0F0Fu);
    float wd4 = d_bf16_to_f32(w4sc_g[static_cast<size_t>(b) * 32]);

    d_accum_err4(w0.x, wlo0, wd8, wd4, ee, ww);
    d_accum_err4(w0.y, wlo1, wd8, wd4, ee, ww);
    d_accum_err4(w0.z, wlo2, wd8, wd4, ee, ww);
    d_accum_err4(w0.w, wlo3, wd8, wd4, ee, ww);
    d_accum_err4(w1.x, whi0, wd8, wd4, ee, ww);
    d_accum_err4(w1.y, whi1, wd8, wd4, ee, ww);
    d_accum_err4(w1.z, whi2, wd8, wd4, ee, ww);
    d_accum_err4(w1.w, whi3, wd8, wd4, ee, ww);
  }
  ee = warp_reduce_sum32(ee);
  ww = warp_reduce_sum32(ww);
  if (lane == 0) {
    out_radius[row] = 1.0005f * sqrtf(ee) + 0.0005f * sqrtf(ww);
  }
}

__device__ __forceinline__ float d_score_planar_q8_row(const int8_t* __restrict__ W,
                                                       const uint16_t* __restrict__ Wsc,
                                                       int stride,
                                                       const int8_t* __restrict__ X_row,
                                                       const float* __restrict__ Xsc_row,
                                                       int row, int K) {
  int lane = threadIdx.x & 31;
  int nb = K >> 5;
  const int8_t*   w_row = W + static_cast<size_t>(row) * stride;
  const uint16_t* wsc_g = Wsc + static_cast<size_t>(row >> 5) * nb * 32 + d_slot_of(row & 31);
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const uint4* wp = reinterpret_cast<const uint4*>(w_row + (b << 5));
    const uint4* xp = reinterpret_cast<const uint4*>(X_row + (b << 5));
    uint4 w0 = wp[0];
    uint4 w1 = wp[1];
    uint4 x0 = xp[0];
    uint4 x1 = xp[1];
    float wd = d_bf16_to_f32(wsc_g[static_cast<size_t>(b) * 32]);
    int isum = 0;
    isum = d_sdot4(static_cast<int>(w0.x), static_cast<int>(x0.x), isum);
    isum = d_sdot4(static_cast<int>(w0.y), static_cast<int>(x0.y), isum);
    isum = d_sdot4(static_cast<int>(w0.z), static_cast<int>(x0.z), isum);
    isum = d_sdot4(static_cast<int>(w0.w), static_cast<int>(x0.w), isum);
    isum = d_sdot4(static_cast<int>(w1.x), static_cast<int>(x1.x), isum);
    isum = d_sdot4(static_cast<int>(w1.y), static_cast<int>(x1.y), isum);
    isum = d_sdot4(static_cast<int>(w1.z), static_cast<int>(x1.z), isum);
    isum = d_sdot4(static_cast<int>(w1.w), static_cast<int>(x1.w), isum);
    acc += static_cast<float>(isum) * (wd * Xsc_row[b]);
  }
  return warp_reduce_sum32(acc);
}

__global__ void __launch_bounds__(128)
k_head_screen_seed(const int8_t* __restrict__ W8,
                   const uint16_t* __restrict__ W8sc,
                   int stride8,
                   const int8_t* __restrict__ X,
                   const float* __restrict__ Xsc,
                   const float* __restrict__ rough,
                   float* __restrict__ peaks,
                   int M, int K) {
  constexpr int kSeeds = HeadScreenScratch::kSeeds;
  int r     = blockIdx.y;
  int shard = blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane  = threadIdx.x & 31;
  int shard_sz = (M + kSeeds - 1) / kSeeds;
  int first = shard * shard_sz;
  int last  = min(M, first + shard_sz);
  if (first >= last) {
    if (lane == 0) peaks[r * kSeeds + shard] = -INFINITY;
    return;
  }
  const float* r_row = rough + static_cast<size_t>(r) * M;
  float best = -INFINITY;
  int best_id = first;
  for (int i = first + lane; i < last; i += 32) {
    float v = r_row[i];
    if (v > best) { best = v; best_id = i; }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    float v = __shfl_down(best, d, 32);
    int id  = __shfl_down(best_id, d, 32);
    if (v > best) { best = v; best_id = id; }
  }
  best_id = __shfl(best_id, 0, 32);
  int nb = K >> 5;
  float score = d_score_planar_q8_row(W8, W8sc, stride8,
                                      X + static_cast<size_t>(r) * K,
                                      Xsc + static_cast<size_t>(r) * nb,
                                      best_id, K);
  if (lane == 0) peaks[r * kSeeds + shard] = score;
}

__global__ void __launch_bounds__(32)
k_head_screen_prepare(const int8_t* __restrict__ X,
                      const float* __restrict__ Xsc,
                      const float* __restrict__ peaks,
                      float2* __restrict__ cutoff,
                      uint32_t* __restrict__ counts,
                      int K) {
  constexpr int kSeeds = HeadScreenScratch::kSeeds;
  int r    = blockIdx.x;
  int lane = threadIdx.x;
  int nb   = K >> 5;
  const int8_t* x_row = X + static_cast<size_t>(r) * K;
  const float*  x_sc  = Xsc + static_cast<size_t>(r) * nb;
  float xx = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const uint4* xp = reinterpret_cast<const uint4*>(x_row + (b << 5));
    uint4 x0 = xp[0];
    uint4 x1 = xp[1];
    int isq = 0;
    isq = d_sdot4(static_cast<int>(x0.x), static_cast<int>(x0.x), isq);
    isq = d_sdot4(static_cast<int>(x0.y), static_cast<int>(x0.y), isq);
    isq = d_sdot4(static_cast<int>(x0.z), static_cast<int>(x0.z), isq);
    isq = d_sdot4(static_cast<int>(x0.w), static_cast<int>(x0.w), isq);
    isq = d_sdot4(static_cast<int>(x1.x), static_cast<int>(x1.x), isq);
    isq = d_sdot4(static_cast<int>(x1.y), static_cast<int>(x1.y), isq);
    isq = d_sdot4(static_cast<int>(x1.z), static_cast<int>(x1.z), isq);
    isq = d_sdot4(static_cast<int>(x1.w), static_cast<int>(x1.w), isq);
    float sc = x_sc[b];
    xx = isfinite(sc) ? fmaf(static_cast<float>(isq), sc * sc, xx) : INFINITY;
  }
  xx = warp_reduce_sum32(xx);

  float peak = -INFINITY;
  for (int s = lane; s < kSeeds; s += 32) {
    peak = fmaxf(peak, peaks[r * kSeeds + s]);
  }
  peak = warp_reduce_max32(peak);
  if (lane == 0) {
    cutoff[r] = make_float2(peak, 1.0005f * sqrtf(xx));
    if (counts != nullptr) { counts[2 * r] = 0u; counts[2 * r + 1] = 0u; }
  }
}

__global__ void __launch_bounds__(128)
k_head_screen_rescore(const int8_t* __restrict__ W8,
                      const uint16_t* __restrict__ W8sc,
                      int stride8,
                      const int8_t* __restrict__ X,
                      const float* __restrict__ Xsc,
                      const float* __restrict__ rough,
                      const float* __restrict__ radius,
                      const float2* __restrict__ cutoff,
                      float* __restrict__ out_logits,
                      int M, int K, double margin) {
  int r         = blockIdx.y;
  int i         = blockIdx.x * 128 + threadIdx.x;
  int lane      = threadIdx.x & 31;
  int wave_base = blockIdx.x * 128 + (threadIdx.x & ~31);
  float2 bound  = cutoff[r];

  bool keep = false;
  if (i < M) {
    double upper = static_cast<double>(rough[static_cast<size_t>(r) * M + i]) +
                   static_cast<double>(bound.y) * static_cast<double>(radius[i]);
    double delta = upper - static_cast<double>(bound.x);
    keep = !(delta < margin && delta > -INFINITY);
  }
  uint32_t mask = static_cast<uint32_t>(__ballot(keep));
  float val = -INFINITY;
  int nb = K >> 5;
  const int8_t* x_row = X + static_cast<size_t>(r) * K;
  const float*  x_sc  = Xsc + static_cast<size_t>(r) * nb;
  while (mask) {
    int j = __ffs(mask) - 1;
    float sc = d_score_planar_q8_row(W8, W8sc, stride8, x_row, x_sc, wave_base + j, K);
    if (lane == j) val = sc;
    mask &= mask - 1;
  }
  if (i < M) {
    out_logits[static_cast<size_t>(r) * M + i] = val;
  }
}

// Same scores as k_head_screen_rescore; also counts, and lists the tokens within the margin of the seed peak.
__global__ void __launch_bounds__(128)
k_head_screen_rescore_pick(const int8_t* __restrict__ W8,
                      const uint16_t* __restrict__ W8sc,
                      int stride8,
                      const int8_t* __restrict__ X,
                      const float* __restrict__ Xsc,
                      const float* __restrict__ rough,
                      const float* __restrict__ radius,
                      const float2* __restrict__ cutoff,
                      float* __restrict__ out_logits,
                      uint32_t* __restrict__ counts,
                      HeadPick* __restrict__ picks,
                      int M, int K, int cap, HeadRowMargins margins) {
  int r         = blockIdx.y;
  int i         = blockIdx.x * 128 + threadIdx.x;
  int lane      = threadIdx.x & 31;
  int wave_base = blockIdx.x * 128 + (threadIdx.x & ~31);
  float2 bound  = cutoff[r];
  const double margin = margins.m[r];

  bool keep = false;
  if (i < M) {
    double upper = static_cast<double>(rough[static_cast<size_t>(r) * M + i]) +
                   static_cast<double>(bound.y) * static_cast<double>(radius[i]);
    double delta = upper - static_cast<double>(bound.x);
    keep = !(delta < margin && delta > -INFINITY);
  }
  uint32_t mask = static_cast<uint32_t>(__ballot(keep));
  if (mask != 0u && lane == __ffs(mask) - 1) atomicAdd(&counts[2 * r], static_cast<uint32_t>(__popc(mask)));
  float val = -INFINITY;
  int nb = K >> 5;
  const int8_t* x_row = X + static_cast<size_t>(r) * K;
  const float*  x_sc  = Xsc + static_cast<size_t>(r) * nb;
  while (mask) {
    int j = __ffs(mask) - 1;
    float sc = d_score_planar_q8_row(W8, W8sc, stride8, x_row, x_sc, wave_base + j, K);
    if (lane == j) val = sc;
    mask &= mask - 1;
  }
  if (i < M) {
    out_logits[static_cast<size_t>(r) * M + i] = val;
  }
  // peak <= true best score, so everything the host filter keeps is in here (unordered; the host sorts by id)
  bool pick = keep && static_cast<double>(val) - static_cast<double>(bound.x) >= margin;
  uint32_t pm = static_cast<uint32_t>(__ballot(pick));
  if (pm != 0u) {
    int lead = __ffs(pm) - 1;
    uint32_t at = 0u;
    if (lane == lead) at = atomicAdd(&counts[2 * r + 1], static_cast<uint32_t>(__popc(pm)));
    at = static_cast<uint32_t>(__shfl(static_cast<int>(at), lead, 32));
    if (pick) {
      at += static_cast<uint32_t>(__popc(pm & ((1u << lane) - 1u)));
      if (at < static_cast<uint32_t>(cap)) picks[static_cast<size_t>(r) * cap + at] = HeadPick{i, val};
    }
  }
}

}  // namespace

// ==================== Host Launch Wrappers ====================

void LaunchRepackBf16ToQ8_0(const uint16_t* src_bf16, BlockQ8_0* dst_q8,
                            int rows, int cols, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(rows) * cols) / 32);
  int grid = (total_blocks + 255) / 256;
  hipLaunchKernelGGL(k_repack_bf16_to_q8_0, dim3(grid), dim3(256), 0, stream,
                     src_bf16, dst_q8, total_blocks);
}

void LaunchRepackBf16ToQ6_K(const uint16_t* src_bf16, BlockQ6_K* dst_q6,
                            int rows, int cols, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(rows) * cols) / 256);
  int grid = (total_blocks + 255) / 256;
  hipLaunchKernelGGL(k_repack_bf16_to_q6_k, dim3(grid), dim3(256), 0, stream,
                     src_bf16, dst_q6, total_blocks);
}

void LaunchRepackBf16ToIq4Nl(const uint16_t* src_bf16, BlockIq4Nl* dst_q4,
                             int rows, int cols, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(rows) * cols) / 32);
  int grid = (total_blocks + 255) / 256;
  hipLaunchKernelGGL(k_repack_bf16_to_iq4_nl, dim3(grid), dim3(256), 0, stream,
                     src_bf16, dst_q4, total_blocks);
}

void LaunchRepackF32ToBf16(const float* src_f32, uint16_t* dst_bf16,
                           int rows, int cols, hipStream_t stream) {
  int n_elems = static_cast<int>(static_cast<size_t>(rows) * cols);
  hipLaunchKernelGGL(k_f32_to_bf16, dim3((n_elems + 255) / 256), dim3(256), 0, stream,
                     src_f32, dst_bf16, n_elems);
}

void LaunchEmbedLookup(const void* embd, GgmlType type, const int32_t* token_ids,
                       float* out, int n_tokens, int n_embd, hipStream_t stream) {
  dim3 grid((n_embd + 255) / 256, n_tokens);
  if (type == GgmlType::BF16) {
    hipLaunchKernelGGL(k_embed_bf16, grid, dim3(256), 0, stream,
                       static_cast<const uint16_t*>(embd), token_ids, out, n_embd);
  } else if (type == GgmlType::Q8_0) {
    hipLaunchKernelGGL(k_embed_q8_0, grid, dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(embd), token_ids, out, n_embd);
  } else {
    hipLaunchKernelGGL(k_embed_f32, grid, dim3(256), 0, stream,
                       static_cast<const float*>(embd), token_ids, out, n_embd);
  }
}

void LaunchScatterBf16RowsToF32(const uint16_t* src_bf16, const int32_t* dst_rows,
                                float* out_f32, int n_rows, int n_embd, hipStream_t stream) {
  if (n_rows <= 0) return;
  dim3 grid((n_embd + 255) / 256, n_rows);
  hipLaunchKernelGGL(k_scatter_bf16_rows_to_f32, grid, dim3(256), 0, stream,
                     src_bf16, dst_rows, out_f32, n_embd);
}

void LaunchInitStreams3(const float* x, float* streams, int n_tokens, int n_embd,
                        hipStream_t stream, bool bf16_streams) {
  int total = n_tokens * n_embd;
  if (bf16_streams) {
    hipLaunchKernelGGL((k_init_streams3<true>), dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, streams, n_tokens, n_embd);
  } else {
    hipLaunchKernelGGL((k_init_streams3<false>), dim3((total + 255) / 256), dim3(256), 0, stream,
                       x, streams, n_tokens, n_embd);
  }
}

void LaunchHcReadRmsNorm(const float* streams, const float* w_read, const float* norm,
                         float* out, int n_tokens, int n_embd, float eps, hipStream_t stream) {
  hipLaunchKernelGGL(k_hc_read_rmsnorm, dim3(n_tokens), dim3(256), 0, stream,
                     streams, w_read, norm, out, n_embd, eps);
}

void LaunchHcReadRmsNormQ8_1(const float* streams, const float* w_read, const float* norm,
                             float* out_f32, BlockQ8_1* out_q8, int n_tokens, int n_embd, float eps,
                             hipStream_t stream) {
  if (n_embd <= 4096 && (n_embd & 31) == 0) {
    hipLaunchKernelGGL(k_hc_read_rmsnorm_q8_1, dim3(n_tokens), dim3(256), 0, stream,
                       streams, w_read, norm, out_f32, out_q8, n_embd, eps);
  } else {
    LaunchHcReadRmsNorm(streams, w_read, norm, out_f32, n_tokens, n_embd, eps, stream);
    LaunchQuantizeQ8_1(out_f32, out_q8, n_tokens, n_embd, stream);
  }
}

void LaunchHcMixWrite(float* streams, const float* mix, const float* w_write,
                      const float* update, int n_tokens, int n_embd, hipStream_t stream,
                      const float* update_extra, bool bf16_streams) {
  int total = n_tokens * n_embd;
  if (bf16_streams) {
    hipLaunchKernelGGL((k_hc_mix_write<true>), dim3((total + 255) / 256), dim3(256), 0, stream,
                       streams, mix, w_write, update, update_extra, n_tokens, n_embd);
  } else {
    hipLaunchKernelGGL((k_hc_mix_write<false>), dim3((total + 255) / 256), dim3(256), 0, stream,
                       streams, mix, w_write, update, update_extra, n_tokens, n_embd);
  }
}

void LaunchRmsNorm(const float* x, const float* w, float* out,
                   int n_tokens, int dim, float eps, hipStream_t stream) {
  int threads = (dim >= 256) ? 256 : 64;
  hipLaunchKernelGGL(k_rmsnorm, dim3(n_tokens), dim3(threads), 0, stream, x, w, out, dim, eps);
}

void LaunchLayerNorm(const float* x, const float* w, const float* b, float* out,
                     int n_tokens, int dim, float eps, hipStream_t stream) {
  int threads = (dim >= 256) ? 256 : 64;
  hipLaunchKernelGGL(k_layernorm, dim3(n_tokens), dim3(threads), 0, stream, x, w, b, out, dim, eps);
}

void LaunchReluTanhSqrInplace(float* x, int n_elems, float limit, hipStream_t stream) {
  hipLaunchKernelGGL(k_relu_tanh_sqr, dim3((n_elems + 255) / 256), dim3(256), 0, stream,
                     x, n_elems, limit);
}

void LaunchAddInplace(float* dst, const float* src, int n_elems, hipStream_t stream) {
  hipLaunchKernelGGL(k_add_inplace, dim3((n_elems + 255) / 256), dim3(256), 0, stream, dst, src, n_elems);
}

void LaunchConcat2(const float* a, const float* b, float* out,
                   int n_tokens, int dim_a, int dim_b, hipStream_t stream) {
  int total = n_tokens * (dim_a + dim_b);
  hipLaunchKernelGGL(k_concat2, dim3((total + 255) / 256), dim3(256), 0, stream,
                     a, b, out, n_tokens, dim_a, dim_b);
}

void LaunchArgmax(const float* logits, float* tmp_vals, int32_t* tmp_ids,
                  int32_t* out_id, int vocab, hipStream_t stream) {
  constexpr int kBlocks = 64;
  hipLaunchKernelGGL(k_argmax_stage1, dim3(kBlocks), dim3(256), 0, stream,
                     logits, tmp_vals, tmp_ids, vocab);
  hipLaunchKernelGGL(k_argmax_stage2, dim3(1), dim3(64), 0, stream,
                     tmp_vals, tmp_ids, out_id, kBlocks);
}

void LaunchQuantizeQ8_1(const float* x, BlockQ8_1* out, int n_tokens, int K, hipStream_t stream) {
  int total_blocks = (n_tokens * K) / 32;
  hipLaunchKernelGGL(k_quantize_q8_1, dim3((total_blocks + 255) / 256), dim3(256), 0, stream,
                     x, out, total_blocks);
}

void LaunchDequantQ8_0ToBf16(const BlockQ8_0* src, uint16_t* dst_bf16,
                             int M, int K, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(M) * K) / 32);
  hipLaunchKernelGGL(k_dequant_q8_0_to_bf16, dim3((total_blocks + 255) / 256), dim3(256), 0, stream,
                     src, dst_bf16, total_blocks);
}

void LaunchDequantQ6_KToBf16(const BlockQ6_K* src, uint16_t* dst_bf16,
                             int M, int K, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(M) * K) / 256);
  hipLaunchKernelGGL(k_dequant_q6_k_to_bf16, dim3((total_blocks + 255) / 256), dim3(256), 0, stream,
                     src, dst_bf16, total_blocks);
}

void LaunchDequantIq4NlToBf16(const BlockIq4Nl* src, uint16_t* dst_bf16,
                              int M, int K, hipStream_t stream) {
  int total_blocks = static_cast<int>((static_cast<size_t>(M) * K) / 32);
  hipLaunchKernelGGL(k_dequant_iq4_nl_to_bf16, dim3((total_blocks + 255) / 256), dim3(256), 0, stream,
                     src, dst_bf16, total_blocks);
}

void LaunchLmHeadRescoreBf16(const uint16_t* w_bf16, const float* x_f32,
                             const int32_t* topk_ids, float* logits_inout,
                             int n_tokens, int top_k, int vocab, int K, hipStream_t stream) {
  dim3 grid((top_k + 3) / 4, n_tokens);
  hipLaunchKernelGGL(k_lmhead_rescore_bf16, grid, dim3(128), 0, stream,
                     w_bf16, x_f32, topk_ids, logits_inout, top_k, vocab, K);
}

void LaunchF32ToBf16(const float* src, uint16_t* dst, int n_elems, hipStream_t stream) {
  hipLaunchKernelGGL(k_f32_to_bf16, dim3((n_elems + 255) / 256), dim3(256), 0, stream, src, dst, n_elems);
}

template <int NT>
static void LaunchGemvMc(const void* W, GgmlType w_type,
                         const float* X_f32, const BlockQ8_1* X_q8,
                         float* out_f32, int M, int K, hipStream_t stream) {
  dim3 grid((M + 3) / 4);
  if (w_type == GgmlType::Q8_0) {
    hipLaunchKernelGGL((k_gemv_q8_0_q8_1_mc<NT>), grid, dim3(128), 0, stream,
                       static_cast<const BlockQ8_0*>(W), X_q8, out_f32, M, K);
  } else if (w_type == GgmlType::IQ4_NL) {
    hipLaunchKernelGGL((k_gemv_iq4_nl_q8_1_mc<NT>), grid, dim3(128), 0, stream,
                       static_cast<const BlockIq4Nl*>(W), X_q8, out_f32, M, K);
  } else if (w_type == GgmlType::Q6_K) {
    hipLaunchKernelGGL((k_gemv_q6_k_q8_1_mc<NT>), grid, dim3(128), 0, stream,
                       static_cast<const BlockQ6_K*>(W), X_q8, out_f32, M, K);
  } else if (w_type == GgmlType::BF16) {
    if (NT >= 2 && M >= 128 && (M & 1) == 0 && (K & 7) == 0) {
      hipLaunchKernelGGL((k_gemv_bf16_f32_mc<NT, 2>), dim3((M + 7) / 8), dim3(128), 0, stream,
                         static_cast<const uint16_t*>(W), X_f32, out_f32, M, K);
    } else {
      hipLaunchKernelGGL((k_gemv_bf16_f32_mc<NT, 1>), grid, dim3(128), 0, stream,
                         static_cast<const uint16_t*>(W), X_f32, out_f32, M, K);
    }
  } else {
    hipLaunchKernelGGL((k_gemv_f32_f32_mc<NT>), grid, dim3(128), 0, stream,
                       static_cast<const float*>(W), X_f32, out_f32, M, K);
  }
}

void LaunchLinearBf16PairMc(const uint16_t* Wa, int Ma, float* out_a,
                            const uint16_t* Wb, int Mb, float* out_b,
                            const float* X_f32, int N, int K, hipStream_t stream) {
  dim3 grid((Ma + Mb + 3) / 4);
  switch (N) {
    case 1: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<1>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 2: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<2>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 3: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<3>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 4: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<4>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 5: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<5>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 6: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<6>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 7: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<7>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
    case 8: hipLaunchKernelGGL((k_gemv_bf16_pair_mc<8>), grid, dim3(128), 0, stream, Wa, Ma, out_a, Wb, Mb, out_b, X_f32, K); break;
  }
}

void LaunchLinear(hipblasHandle_t blas,
                  const void* W, GgmlType w_type,
                  const float* X_f32, const BlockQ8_1* X_q8_opt,
                  float* out_f32,
                  uint16_t* scratch_bf16_w, uint16_t* scratch_bf16_x,
                  int M, int N, int K, hipStream_t stream,
                  bool apply_act, float relu_clamp) {
  // Multi-column GEMV for N <= 8 (reads weights ONCE across all N tokens -> MTP-2..5 & Tree2!)
  if (N >= 1 && N <= 8) {
    switch (N) {
      case 1: LaunchGemvMc<1>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 2: LaunchGemvMc<2>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 3: LaunchGemvMc<3>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 4: LaunchGemvMc<4>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 5: LaunchGemvMc<5>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 6: LaunchGemvMc<6>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 7: LaunchGemvMc<7>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
      case 8: LaunchGemvMc<8>(W, w_type, X_f32, X_q8_opt, out_f32, M, K, stream); break;
    }
    if (apply_act) LaunchReluTanhSqrInplace(out_f32, N * M, relu_clamp, stream);
    return;
  }

  // Double-Buffered Q8_0 / IQ4_NL x Q8_1 iu8 WMMA prefill GEMM (BM=128, BN=128, BK=64, fused ACT!)
  if (w_type == GgmlType::Q8_0 && X_q8_opt != nullptr) {
    dim3 grid((M + 127) / 128, (N + 127) / 128);
    hipLaunchKernelGGL(k_gemm_q8_0_q8_1_wmma, grid, dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(W), X_q8_opt, out_f32, M, N, K, apply_act, relu_clamp);
    return;
  }
  if (w_type == GgmlType::IQ4_NL && X_q8_opt != nullptr) {
    dim3 grid((M + 127) / 128, (N + 127) / 128);
    hipLaunchKernelGGL(k_gemm_iq4_nl_q8_1_wmma, grid, dim3(256), 0, stream,
                       static_cast<const BlockIq4Nl*>(W), X_q8_opt, out_f32, M, N, K, apply_act, relu_clamp);
    return;
  }

  const float alpha = 1.0f, beta = 0.0f;
  hipblasSetStream(blas, stream);

  // F32 prefill (e.g. ffn_gate_inp router): hipblasSgemm instead of slow scalar GEMV!
  if (w_type == GgmlType::F32) {
    hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                 M, N, K, &alpha,
                 static_cast<const float*>(W), K,
                 X_f32, K,
                 &beta,
                 out_f32, M);
    if (apply_act) LaunchReluTanhSqrInplace(out_f32, N * M, relu_clamp, stream);
    return;
  }

  if (w_type == GgmlType::BF16 && M <= 16 && (K & 3) == 0) {
    hipLaunchKernelGGL(k_linear_bf16_small_m_pair, dim3(N), dim3(256), 0, stream,
                       static_cast<const uint16_t*>(W), static_cast<const uint16_t*>(W),
                       X_f32, out_f32, out_f32, M, 0, K);
    if (apply_act) LaunchReluTanhSqrInplace(out_f32, N * M, relu_clamp, stream);
    return;
  }

  // Prefill GEMM via hipBLAS/hipBLASLt RDNA3.5 BF16 WMMA tensor cores!
  const uint16_t* w_bf16 = static_cast<const uint16_t*>(W);
  if (w_type == GgmlType::Q8_0) {
    LaunchDequantQ8_0ToBf16(static_cast<const BlockQ8_0*>(W), scratch_bf16_w, M, K, stream);
    w_bf16 = scratch_bf16_w;
  } else if (w_type == GgmlType::Q6_K) {
    LaunchDequantQ6_KToBf16(static_cast<const BlockQ6_K*>(W), scratch_bf16_w, M, K, stream);
    w_bf16 = scratch_bf16_w;
  } else if (w_type == GgmlType::IQ4_NL) {
    LaunchDequantIq4NlToBf16(static_cast<const BlockIq4Nl*>(W), scratch_bf16_w, M, K, stream);
    w_bf16 = scratch_bf16_w;
  }
  LaunchF32ToBf16(X_f32, scratch_bf16_x, N * K, stream);
  hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                M, N, K, &alpha,
                w_bf16, HIP_R_16BF, K,
                scratch_bf16_x, HIP_R_16BF, K,
                &beta,
                out_f32, HIP_R_32F, M,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if (apply_act) LaunchReluTanhSqrInplace(out_f32, N * M, relu_clamp, stream);
}

void LaunchGdpConv1dSilu(const float* q_in, const float* k_in, const float* v_in,
                         float* conv_state, const float* conv_w, float* out_mixed,
                         int n_tokens, int h, int d, int v, int r, hipStream_t stream,
                         float* rb_conv_out, size_t rb_conv_stride) {
  int dq = h * d;
  int dk = h * d * r;
  int dv = h * v * r;
  int C = dq + dk + dv;
  if (n_tokens > 4 && rb_conv_out == nullptr) {
    dim3 grid((C + 255) / 256, (n_tokens + 63) / 64);
    hipLaunchKernelGGL(k_gdp_conv1d_silu_prefill, grid, dim3(256), 0, stream,
                       q_in, k_in, v_in, conv_state, conv_w, out_mixed, n_tokens, dq, dk, dv, C);
    hipLaunchKernelGGL(k_gdp_conv1d_update_state, dim3((C + 255) / 256), dim3(256), 0, stream,
                       q_in, k_in, v_in, conv_state, n_tokens, dq, dk, dv, C);
    return;
  }
  hipLaunchKernelGGL(k_gdp_conv1d_silu, dim3((C + 255) / 256), dim3(256), 0, stream,
                     q_in, k_in, v_in, conv_state, conv_w, out_mixed, n_tokens, dq, dk, dv, C,
                     rb_conv_out, rb_conv_stride);
}

void LaunchGdpStepR3(const float* mixed, const float* alpha_raw, const float* beta_raw,
                     const float* ssm_a, const float* ssm_dt_b, float decay_min,
                     float* state, float* out_gdp,
                     int n_tokens, int h, int d, int v, int r, hipStream_t stream,
                     float* rb_state_out, size_t rb_state_stride) {
  int C = h * (d + r * (d + v));
  hipLaunchKernelGGL(k_gdp_step_r3, dim3(h * 4), dim3(128), 0, stream,
                     mixed, alpha_raw, beta_raw, ssm_a, ssm_dt_b, decay_min,
                     state, out_gdp, n_tokens, h, C, rb_state_out, rb_state_stride);
}

void LaunchGdpGateRmsNorm(const float* gdp_out, const float* gate, const float* ssm_norm,
                          float* out, int n_tokens, int h, int v, float eps, hipStream_t stream) {
  hipLaunchKernelGGL(k_gdp_gate_rmsnorm, dim3(h, n_tokens), dim3(32), 0, stream,
                     gdp_out, gate, ssm_norm, out, h, v, eps);
}

void LaunchGdpFusedPrefill(const float* q_in, const float* k_in, const float* v_in,
                           const float* gate, const float* alpha_raw, const float* beta_raw,
                           const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                           const float* ssm_norm, float decay_min, float eps,
                           float* conv_state, float* state,
                           float* out_f32, const PlanarActQ8* out_pq8,
                           int n_tokens, int h, hipStream_t stream) {
  hipLaunchKernelGGL(k_gdp_fused_prefill, dim3(h), dim3(512), 0, stream,
                     q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                     conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                     conv_state, state, out_f32,
                     out_pq8 ? out_pq8->i8 : nullptr,
                     out_pq8 ? out_pq8->sc : nullptr,
                     n_tokens, h);
}

void LaunchGdpFusedPrefill8Lane(const void* q_in, const void* k_in, const void* v_in,
                                const void* gate, bool compact_bf16_in,
                                const float* alpha_raw, const float* beta_raw,
                                const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                                const float* ssm_norm, float decay_min, float eps,
                                float* conv_state, float* state,
                                float* out_f32, uint16_t* out_bf16_panel,
                                int n_tokens, int h, hipStream_t stream) {
  const int full = n_tokens & ~7;
  const int rem  = n_tokens - full;
  if (compact_bf16_in) {
    if (full > 0) {
      hipLaunchKernelGGL((k_gdp_fused_prefill_8lane<true, true>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         conv_state, state, out_f32, out_bf16_panel, 0, full, h);
    }
    if (rem > 0) {
      hipLaunchKernelGGL((k_gdp_fused_prefill_8lane<true, false>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         conv_state, state, out_f32, out_bf16_panel, full, rem, h);
    }
  } else {
    if (full > 0) {
      hipLaunchKernelGGL((k_gdp_fused_prefill_8lane<false, true>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         conv_state, state, out_f32, out_bf16_panel, 0, full, h);
    }
    if (rem > 0) {
      hipLaunchKernelGGL((k_gdp_fused_prefill_8lane<false, false>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         conv_state, state, out_f32, out_bf16_panel, full, rem, h);
    }
  }
}

void LaunchGdpFusedDecode(const float* q_in, const float* k_in, const float* v_in,
                          const float* gate, const float* alpha_raw, const float* beta_raw,
                          const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                          const float* ssm_norm, float decay_min, float eps,
                          float* live_conv_base, float* live_mat_base,
                          float* snap_conv_base, float* snap_mat_base,
                          int gdp_layer, int n_gdp_layers,
                          const GdpBankMap& map, const TreeFork& fork,
                          bool snapshots,
                          float* out_f32, const PlanarActQ8* out_pq8,
                          int n_tokens, int h, hipStream_t stream) {
  int8_t* oi8 = out_pq8 ? out_pq8->i8 : nullptr;
  float*  osc = out_pq8 ? out_pq8->sc : nullptr;
  if (snapshots) {
    if (fork.branched) {
      hipLaunchKernelGGL((k_gdp_fused_decode<true, true>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         live_conv_base, live_mat_base, snap_conv_base, snap_mat_base,
                         gdp_layer, n_gdp_layers, map, fork, out_f32, oi8, osc, n_tokens, h);
    } else {
      hipLaunchKernelGGL((k_gdp_fused_decode<true, false>), dim3(h), dim3(512), 0, stream,
                         q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                         conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                         live_conv_base, live_mat_base, snap_conv_base, snap_mat_base,
                         gdp_layer, n_gdp_layers, map, fork, out_f32, oi8, osc, n_tokens, h);
    }
  } else {
    hipLaunchKernelGGL((k_gdp_fused_decode<false, false>), dim3(h), dim3(512), 0, stream,
                       q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                       conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                       live_conv_base, live_mat_base, snap_conv_base, snap_mat_base,
                       gdp_layer, n_gdp_layers, map, fork, out_f32, oi8, osc, n_tokens, h);
  }
}

void LaunchGdpCanonicalize(float* live_conv_base, float* live_mat_base,
                           const float* snap_conv_base, const float* snap_mat_base,
                           int n_gdp_layers, size_t gdp_layer_elems, int C,
                           const GdpBankMap& map, hipStream_t stream) {
  if (map.live_mat != kGdpWindowRows) {
    const size_t total_bytes = static_cast<size_t>(n_gdp_layers) * gdp_layer_elems * sizeof(float);
    const float* src = snap_mat_base + static_cast<size_t>(map.live_mat) * n_gdp_layers * gdp_layer_elems;
    (void)hipMemcpyAsync(live_mat_base, src, total_bytes, hipMemcpyDeviceToDevice, stream);
  }
  if (map.live_hist[0] != kGdpWindowRows + 2 ||
      map.live_hist[1] != kGdpWindowRows + 3 ||
      map.live_hist[2] != kGdpWindowRows + 4) {
    hipLaunchKernelGGL(k_gdp_canonicalize_conv, dim3((C + 255) / 256, n_gdp_layers), dim3(256), 0, stream,
                       live_conv_base, snap_conv_base, n_gdp_layers, C, map);
  }
}

void LaunchGdpFusedDecodeBatched(const float* q_in, const float* k_in, const float* v_in,
                                 const float* gate, const float* alpha_raw, const float* beta_raw,
                                 const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                                 const float* ssm_norm, float decay_min, float eps,
                                 const BatchGdpArgs& args, int gdp_layer,
                                 float* out_f32, const PlanarActQ8* out_pq8,
                                 int h, hipStream_t stream) {
  if (args.count <= 0) return;
  int8_t* oi8 = out_pq8 ? out_pq8->i8 : nullptr;
  float*  osc = out_pq8 ? out_pq8->sc : nullptr;
  hipLaunchKernelGGL(k_gdp_fused_decode_batched, dim3(h, args.count), dim3(512), 0, stream,
                     q_in, k_in, v_in, gate, alpha_raw, beta_raw,
                     conv_w, ssm_a, ssm_dt_b, ssm_norm, decay_min, eps,
                     args, gdp_layer, out_f32, oi8, osc, h);
}

void LaunchKvAppend(const float* k_in, const float* v_in, const float* idx_k_in,
                    uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                    int n_tokens, int pos_start, int head_dim, int idx_dim, hipStream_t stream,
                    const int32_t* page_table) {
  int mdim = (head_dim > idx_dim) ? head_dim : idx_dim;
  hipLaunchKernelGGL(k_kv_append, dim3((mdim + 255) / 256, n_tokens), dim3(256), 0, stream,
                     k_in, v_in, idx_k_in, k_cache, v_cache, idx_k_cache,
                     n_tokens, pos_start, head_dim, idx_dim, page_table);
}

void LaunchKvAppendBatched(const float* k_in, const float* v_in, const float* idx_k_in,
                           uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                           const BatchKvArgs& args, int head_dim, int idx_dim, hipStream_t stream) {
  if (args.count <= 0) return;
  int mdim = (head_dim > idx_dim) ? head_dim : idx_dim;
  hipLaunchKernelGGL(k_kv_append_batched, dim3((mdim + 255) / 256, args.count), dim3(256), 0, stream,
                     k_in, v_in, idx_k_in, k_cache, v_cache, idx_k_cache,
                     args, head_dim, idx_dim);
}

void LaunchKvCopyRow(uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                     int dst_pos, int src_pos, int head_dim, int idx_dim, hipStream_t stream,
                     const int32_t* page_table) {
  int mdim = (head_dim > idx_dim) ? head_dim : idx_dim;
  hipLaunchKernelGGL(k_kv_copy_row, dim3((mdim + 255) / 256), dim3(256), 0, stream,
                     k_cache, v_cache, idx_k_cache, dst_pos, src_pos, head_dim, idx_dim, page_table);
}

void LaunchLightningIndexer(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                            float* scores, int n_tokens, int pos_start, int n_kv,
                            int n_heads, int idx_dim, float w_scale, hipStream_t stream) {
  if (n_tokens >= 16 && n_heads == 4 && idx_dim == 128) {
    dim3 grid((n_kv + 63) / 64, (n_tokens + 15) / 16);
    hipLaunchKernelGGL(k_lightning_indexer_wmma, grid, dim3(128), 0, stream,
                       idx_q, idx_k_cache, idx_w, scores, n_tokens, pos_start, n_kv, w_scale);
  } else {
    hipLaunchKernelGGL(k_lightning_indexer_w32, dim3((n_kv + 3) / 4, n_tokens), dim3(128), 0, stream,
                       idx_q, idx_k_cache, idx_w, scores, pos_start, n_kv, n_heads, idx_dim, w_scale);
  }
}

void LaunchTopKSelect(const float* scores, int32_t* out_idx,
                      int n_tokens, int n_kv, int top_k, hipStream_t stream) {
  hipLaunchKernelGGL(k_topk_select_row, dim3(n_tokens), dim3(256), 0, stream,
                     scores, out_idx, n_kv, top_k);
}

static int TopKMultiWgMinLen() {
  static const int min_len = []() {
    if (const char* v = std::getenv("TOBU_NEMO_TOPK_MULTIWG_MIN")) {
      int x = std::atoi(v);
      if (x >= 0) return x;
    }
    return 8192;
  }();
  return min_len;
}

static void LaunchTopKSelectMultiWg(const float* scores, int score_stride,
                                    const TopKMultiWgArgs& args, int n_rows, int n_sparse,
                                    int max_n_kv, int top_k, const DsaStreamScratch& sc,
                                    int32_t* out_topk, hipStream_t stream) {
  int target = std::max(1, std::min(DsaStreamScratch::kTopKMaxSplit, 80 / std::max(1, n_sparse)));
  int n_splits = std::max(1, std::min(target, (max_n_kv + 511) / 512));
  dim3 grid_s(n_splits, n_rows);
  dim3 grid_r(n_rows);
  hipLaunchKernelGGL((k_topk_split_hist<0>), grid_s, dim3(256), 0, stream,
                     scores, score_stride, args, n_splits, top_k, sc.split_state, sc.split_hist);
  hipLaunchKernelGGL((k_topk_split_select<0>), grid_r, dim3(256), 0, stream,
                     args, n_splits, top_k, sc.split_hist, sc.split_state);
  hipLaunchKernelGGL((k_topk_split_hist<1>), grid_s, dim3(256), 0, stream,
                     scores, score_stride, args, n_splits, top_k, sc.split_state, sc.split_hist);
  hipLaunchKernelGGL((k_topk_split_select<1>), grid_r, dim3(256), 0, stream,
                     args, n_splits, top_k, sc.split_hist, sc.split_state);
  hipLaunchKernelGGL((k_topk_split_hist<2>), grid_s, dim3(256), 0, stream,
                     scores, score_stride, args, n_splits, top_k, sc.split_state, sc.split_hist);
  hipLaunchKernelGGL((k_topk_split_select<2>), grid_r, dim3(256), 0, stream,
                     args, n_splits, top_k, sc.split_hist, sc.split_state);
  hipLaunchKernelGGL(k_topk_split_count, grid_s, dim3(256), 0, stream,
                     scores, score_stride, args, n_splits, top_k, sc.split_state, sc.split_cnt);
  hipLaunchKernelGGL(k_topk_split_gather, grid_s, dim3(256), 0, stream,
                     scores, score_stride, args, n_splits, top_k, sc.split_state, sc.split_cnt, out_topk);
}

void LaunchStreamingDsaTopK(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                            const DsaStreamScratch& sc, int32_t* out_topk,
                            int n_tokens, int pos_start, int n_kv, int top_k,
                            int n_heads, int idx_dim, float w_scale, hipStream_t stream,
                            const TreeFork& fork, const int32_t* page_table) {
  for (int q0 = 0; q0 < n_tokens; q0 += DsaStreamScratch::kQBlk) {
    int qt = std::min(DsaStreamScratch::kQBlk, n_tokens - q0);
    int q_pos_start = pos_start + q0;
    int tile_n_kv = std::min(n_kv, q_pos_start + qt);
    int32_t* dst_topk = out_topk + static_cast<size_t>(q0) * top_k;

    if (tile_n_kv <= top_k) {
      hipLaunchKernelGGL(k_topk_fill_all_causal, dim3(qt), dim3(256), 0, stream,
                         dst_topk, q_pos_start, top_k, fork);
      continue;
    }

    const float* q_ptr = idx_q + static_cast<size_t>(q0) * n_heads * idx_dim;
    const float* w_ptr = idx_w + static_cast<size_t>(q0) * n_heads;

    int k_step = DsaStreamScratch::kScoresCap / qt;
    if (const char* ks_env = std::getenv("TOBU_NEMO_DSA_KSTEP")) {
      int cap = std::atoi(ks_env);
      if (cap >= 64 && cap < k_step) k_step = cap;
    }
    if (k_step < tile_n_kv) {
      k_step = std::max(64, (k_step / 64) * 64);
    } else {
      k_step = tile_n_kv;
    }

    int ping = 0;
    int n_kept = 0;
    for (int k_beg = 0; k_beg < tile_n_kv; k_beg += k_step) {
      int k_len = std::min(k_step, tile_n_kv - k_beg);
      bool is_last = (k_beg + k_len >= tile_n_kv);

      if (qt >= 16 && n_heads == 4 && idx_dim == 128 && !fork.branched) {
        // Reuse loaded sh_k[64][128] across up to 8x16=128 queries per WG when K-tiles saturate 40 CUs,
        // cutting idx_k_cache DRAM traffic up to 8x during 128K-300K+ prefill (0-ULP bit-exact)!
        if (qt >= 128 && k_len >= 8192) {
          dim3 grid((k_len + 63) / 64, (qt + 127) / 128);
          hipLaunchKernelGGL((k_lightning_indexer_wmma_slice<8>), grid, dim3(128), 0, stream,
                             q_ptr, idx_k_cache, w_ptr, sc.scores, qt, q_pos_start, k_beg, k_len, w_scale, page_table);
        } else if (qt >= 64 && k_len >= 4096) {
          dim3 grid((k_len + 63) / 64, (qt + 63) / 64);
          hipLaunchKernelGGL((k_lightning_indexer_wmma_slice<4>), grid, dim3(128), 0, stream,
                             q_ptr, idx_k_cache, w_ptr, sc.scores, qt, q_pos_start, k_beg, k_len, w_scale, page_table);
        } else {
          dim3 grid((k_len + 63) / 64, (qt + 15) / 16);
          hipLaunchKernelGGL((k_lightning_indexer_wmma_slice<1>), grid, dim3(128), 0, stream,
                             q_ptr, idx_k_cache, w_ptr, sc.scores, qt, q_pos_start, k_beg, k_len, w_scale, page_table);
        }
      } else if (qt >= 1 && qt <= kTreeMaxRows && n_heads == 4 && idx_dim == 128) {
        dim3 grid(qt == 1 ? ((k_len + 3) / 4) : ((k_len + 63) / 64));
        switch (qt) {
          case 1: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<1>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 2: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<2>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 3: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<3>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 4: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<4>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 5: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<5>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 6: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<6>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 7: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<7>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
          case 8: hipLaunchKernelGGL((k_lightning_indexer_w32_slice_mc<8>), grid, dim3(128), 0, stream, q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, fork, page_table); break;
        }
      } else {
        hipLaunchKernelGGL(k_lightning_indexer_w32_slice, dim3((k_len + 3) / 4, qt), dim3(128), 0, stream,
                           q_ptr, idx_k_cache, w_ptr, sc.scores, q_pos_start, k_beg, k_len, n_heads, idx_dim, w_scale, page_table);
      }

      // Single-slice decode/verify with long context: spread radix top-k across all ~40 CUs!
      if (k_beg == 0 && is_last && qt >= 1 && qt <= kTreeMaxRows &&
          sc.split_hist != nullptr && sc.split_cnt != nullptr && sc.split_state != nullptr &&
          k_len > TopKMultiWgMinLen()) {
        TopKMultiWgArgs tk_args{};
        for (int t = 0; t < qt; ++t) tk_args.n_kv[t] = k_len;
        LaunchTopKSelectMultiWg(sc.scores, k_len, tk_args, qt, qt, k_len, top_k, sc, dst_topk, stream);
        break;
      }

      const float*   in_ks  = (n_kept > 0) ? sc.keep_scores[ping] : nullptr;
      const int32_t* in_ki  = (n_kept > 0) ? sc.keep_ids[ping] : nullptr;
      float*         out_ks = is_last ? nullptr : sc.keep_scores[1 - ping];
      int32_t*       out_ki = is_last ? dst_topk : sc.keep_ids[1 - ping];

      if (n_kept + k_len <= 8192) {
        hipLaunchKernelGGL((k_topk_select_merge_row<true>), dim3(qt), dim3(256), 0, stream,
                           in_ks, in_ki, n_kept, sc.scores, k_beg, k_len, out_ks, out_ki, top_k);
      } else {
        hipLaunchKernelGGL((k_topk_select_merge_row<false>), dim3(qt), dim3(256), 0, stream,
                           in_ks, in_ki, n_kept, sc.scores, k_beg, k_len, out_ks, out_ki, top_k);
      }

      n_kept = top_k;
      ping = 1 - ping;
    }
  }
}

void LaunchStreamingDsaTopKBatched(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                                   const DsaStreamScratch& sc, int32_t* out_topk,
                                   const BatchKvArgs& args, int top_k,
                                   int n_heads, int idx_dim, float w_scale, hipStream_t stream) {
  if (args.count <= 0) return;
  int max_n_kv = 0;
  int n_sparse = 0;
  TopKMultiWgArgs tk_args{};
  for (int bi = 0; bi < args.count; ++bi) {
    int n_kv_b = args.pos[bi] + 1;
    if (n_kv_b > top_k) {
      tk_args.n_kv[bi] = n_kv_b;
      if (n_kv_b > max_n_kv) max_n_kv = n_kv_b;
      ++n_sparse;
    }
  }
  if (n_sparse == 0) return;

  const size_t iq_str = static_cast<size_t>(n_heads) * idx_dim;
  const size_t iw_str = static_cast<size_t>(n_heads);
  const int max_per_row = DsaStreamScratch::kScoresCap / args.count;

  // Fallback for ultra-long contexts (> 524K with B=8) that exceed the single-pass 16 MiB scores buffer.
  if (n_heads != 4 || idx_dim != 128 || max_n_kv > max_per_row) {
    for (int bi = 0; bi < args.count; ++bi) {
      int n_kv_b = args.pos[bi] + 1;
      if (n_kv_b > top_k) {
        LaunchStreamingDsaTopK(idx_q + bi * iq_str, idx_k_cache, idx_w + bi * iw_str,
                               sc, out_topk + static_cast<size_t>(bi) * top_k,
                               1, args.pos[bi], n_kv_b, top_k,
                               n_heads, idx_dim, w_scale, stream, TreeFork{}, args.page_table[bi]);
      }
    }
    return;
  }

  const bool use_multiwg = (sc.split_hist != nullptr && sc.split_cnt != nullptr &&
                            sc.split_state != nullptr && max_n_kv > TopKMultiWgMinLen());
  int score_stride = max_n_kv;
  if (use_multiwg) {
    int aligned = (max_n_kv + 63) & ~63;
    if (aligned <= max_per_row) score_stride = aligned;
  }

  hipLaunchKernelGGL(k_lightning_indexer_batched, dim3((max_n_kv + 3) / 4, args.count), dim3(128), 0, stream,
                     idx_q, idx_k_cache, idx_w, sc.scores, args, top_k,
                     max_n_kv, score_stride, !use_multiwg, n_heads, idx_dim, w_scale);

  if (use_multiwg) {
    LaunchTopKSelectMultiWg(sc.scores, score_stride, tk_args, args.count, n_sparse,
                            max_n_kv, top_k, sc, out_topk, stream);
  } else if (max_n_kv <= 8192) {
    hipLaunchKernelGGL((k_topk_select_merge_row<true>), dim3(args.count), dim3(256), 0, stream,
                       nullptr, nullptr, 0, sc.scores, 0, max_n_kv, nullptr, out_topk, top_k);
  } else {
    hipLaunchKernelGGL((k_topk_select_merge_row<false>), dim3(args.count), dim3(256), 0, stream,
                       nullptr, nullptr, 0, sc.scores, 0, max_n_kv, nullptr, out_topk, top_k);
  }
}

void LaunchMqaAttention(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                        const int32_t* topk_idx, float* out, float* splitk_buf,
                        int n_tokens, int pos_start, int n_kv, int top_k,
                        int n_heads, int head_dim, hipStream_t stream,
                        const TreeFork& fork, const int32_t* page_table,
                        int kv_pool_cap) {
  if (n_tokens > kTreeMaxRows && n_heads == 16 && head_dim == 256 && !fork.branched) {
    static const bool use_gather = []() {
      const char* v = std::getenv("TOBU_NEMO_MQA_GATHER");
      return !(v != nullptr && std::strcmp(v, "0") == 0);
    }();
    if (use_gather) {
      hipLaunchKernelGGL(k_mqa_attn_gather128, dim3(n_tokens), dim3(256), 0, stream,
                         q, k_cache, v_cache, topk_idx, out, pos_start, n_kv, top_k, page_table, kv_pool_cap);
    } else {
      hipLaunchKernelGGL(k_mqa_attn_wmma_prefill, dim3(n_tokens), dim3(128), 0, stream,
                         q, k_cache, v_cache, topk_idx, out, pos_start, n_kv, top_k, page_table);
    }
    return;
  }
  // Launch 32-way split-K whenever sparse top-K is active or any row in the batch crosses pos 256
  // (n_kv = pos_start + n_tokens > 256). Each row independently selects 1-split sequential
  // (logical_end <= 256) vs 32-split fixed 64-key logical stride (logical_end > 256), eliminating
  // crossing-cycle drift vs d=0 AR while preserving v0.10.0 short-prompt SHAs.
  int n_splits = (n_tokens <= kTreeMaxRows && (topk_idx != nullptr || n_kv > 256) && splitk_buf != nullptr) ? 32 : 1;
  static const bool use_vec8 = []() {
    const char* v = std::getenv("TOBU_NEMO_MQA_VEC8");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  if (use_vec8 && n_heads == 16 && head_dim == 256) {
    hipLaunchKernelGGL(k_mqa_attn_vec8, dim3(n_splits, n_tokens), dim3(128), 0, stream,
                       q, k_cache, v_cache, topk_idx, out, splitk_buf,
                       pos_start, n_kv, top_k, n_heads, n_splits, fork, page_table);
  } else {
    int n_hg = n_heads / 8;  // 2 head-groups of 8 Q heads each
    hipLaunchKernelGGL(k_mqa_attn_8h, dim3(n_hg, n_splits, n_tokens), dim3(head_dim), 0, stream,
                       q, k_cache, v_cache, topk_idx, out, splitk_buf,
                       pos_start, n_kv, top_k, n_heads, n_splits, fork, page_table);
  }
  if (n_splits > 1) {
    hipLaunchKernelGGL(k_mqa_splitk_reduce, dim3(n_heads, n_tokens), dim3(head_dim), 0, stream,
                       splitk_buf, out, n_heads, n_splits);
  }
}

void LaunchMqaAttentionBatched(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                               const int32_t* topk_idx, float* out, float* splitk_buf,
                               const BatchMqaArgs& args, int top_k,
                               int n_heads, int head_dim, hipStream_t stream) {
  if (args.count <= 0) return;
  bool any_splitk = false;
  for (int bi = 0; bi < args.count; ++bi) {
    if (args.use_topk[bi] || (args.pos[bi] + 1 > 256)) {
      any_splitk = true;
      break;
    }
  }
  const int n_splits = (any_splitk && splitk_buf != nullptr) ? 32 : 1;
  static const bool use_vec8 = []() {
    const char* v = std::getenv("TOBU_NEMO_MQA_VEC8");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  if (use_vec8 && n_heads == 16 && head_dim == 256) {
    hipLaunchKernelGGL(k_mqa_attn_vec8_batched, dim3(n_splits, args.count), dim3(128), 0, stream,
                       q, k_cache, v_cache, topk_idx, out, splitk_buf,
                       args, top_k, n_heads, n_splits);
  } else {
    int n_hg = n_heads / 8;
    hipLaunchKernelGGL(k_mqa_attn_8h_batched, dim3(n_hg, n_splits, args.count), dim3(head_dim), 0, stream,
                       q, k_cache, v_cache, topk_idx, out, splitk_buf,
                       args, top_k, n_heads, n_splits);
  }
  if (n_splits > 1) {
    hipLaunchKernelGGL(k_mqa_splitk_reduce, dim3(n_heads, args.count), dim3(head_dim), 0, stream,
                       splitk_buf, out, n_heads, n_splits);
  }
}

void LaunchMoeRouteTopK(const float* logits, const float* bias, bool bias_on_logits,
                        float w_scale, bool norm_w,
                        int32_t* out_ids, float* out_weights,
                        int n_tokens, int n_experts, int k_used, hipStream_t stream) {
  hipLaunchKernelGGL(k_moe_route_topk, dim3(n_tokens), dim3(256), 0, stream,
                     logits, bias, bias_on_logits, w_scale, norm_w,
                     out_ids, out_weights, n_experts, k_used);
}

void LaunchMoeMxfp4UpAct(const BlockQ8_1* lat_q8, const BlockMxfp4* w_up_exps,
                         const int32_t* ids, float* out_h,
                         int n_tokens, int k_used, int ff_dim, int lat_dim,
                         float relu_clamp, hipStream_t stream) {
  dim3 grid((ff_dim + 7) / 8, k_used, n_tokens);
  hipLaunchKernelGGL(k_moe_mxfp4_up_act, grid, dim3(128), 0, stream,
                     lat_q8, w_up_exps, ids, out_h, k_used, ff_dim, lat_dim, relu_clamp);
}

void LaunchMoeMxfp4DownReduce(const BlockQ8_1* h_q8, const BlockMxfp4* w_down_exps,
                              const int32_t* ids, const float* weights, float* out_lat,
                              int n_tokens, int k_used, int lat_dim, int ff_dim,
                              hipStream_t stream) {
  dim3 grid((lat_dim + 3) / 4, n_tokens);
  hipLaunchKernelGGL(k_moe_mxfp4_down_reduce, grid, dim3(128), 0, stream,
                     h_q8, w_down_exps, ids, weights, out_lat, k_used, lat_dim, ff_dim);
}

void LaunchMoeGroupedPrepare(const int32_t* ids, const BlockQ8_1* lat_q8,
                             const MoeGroupedScratch& sc,
                             int n_tokens, int k_used, int n_experts, int lat_dim,
                             hipStream_t stream) {
  int n_pairs = n_tokens * k_used;
  (void)hipMemsetAsync(sc.exp_cnt, 0, static_cast<size_t>(n_experts) * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL((k_moe_prefix_tiles<64>), dim3(1), dim3(512), 0, stream,
                     sc.exp_cnt, sc.exp_off, sc.exp_cur,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, n_experts);
  hipLaunchKernelGGL(k_moe_scatter_lat_q8, dim3(n_pairs), dim3(32), 0, stream,
                     ids, lat_q8, sc.exp_cur, sc.unsort_pos, sc.sorted_lat_q8,
                     k_used, lat_dim >> 5);
}

void LaunchMoeGroupedMxfp4Wmma(const BlockQ8_1* x_sorted_q8, const BlockMxfp4* w_exps,
                               const MoeGroupedScratch& sc,
                               float* out_sorted, BlockQ8_1* out_sorted_q8,
                               int n_tokens, int k_used, int n_experts,
                               int M, int K, bool apply_act, float relu_clamp,
                               hipStream_t stream) {
  int max_tiles = (n_tokens * k_used + 63) / 64 + n_experts;
  dim3 grid((M + 255) / 256, max_tiles);
  hipLaunchKernelGGL(k_moe_grouped_mxfp4_wmma, grid, dim3(256), 0, stream,
                     x_sorted_q8, w_exps, sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles,
                     out_sorted, out_sorted_q8, M, K, apply_act, relu_clamp);
}

void LaunchMoeGroupedReduce(const float* sorted_lat_out, const int32_t* unsort_pos,
                            const float* exp_weights, float* out_lat,
                            int n_tokens, int k_used, int lat_dim, hipStream_t stream) {
  dim3 grid((lat_dim + 255) / 256, n_tokens);
  hipLaunchKernelGGL(k_moe_grouped_reduce, grid, dim3(256), 0, stream,
                     sorted_lat_out, unsort_pos, exp_weights, out_lat, k_used, lat_dim);
}

void LaunchRepackBf16ToPlanarQ8(const uint16_t* src_bf16, const PlanarQ8& dst,
                                int rows, int cols, hipStream_t stream) {
  int nb = cols >> 5;
  dim3 grid(rows, (nb + 7) / 8);
  hipLaunchKernelGGL(k_repack_bf16_to_planar_q8, grid, dim3(256), 0, stream,
                     src_bf16, dst.w, dst.sc, rows, cols, dst.stride);
}

void LaunchRepackBf16ToPlanarIq4(const uint16_t* src_bf16, const PlanarIq4Nl& dst,
                                 int rows, int cols, hipStream_t stream) {
  int nb = cols >> 5;
  dim3 grid(rows, (nb + 7) / 8);
  hipLaunchKernelGGL(k_repack_bf16_to_planar_iq4, grid, dim3(256), 0, stream,
                     src_bf16, dst.w, dst.sc, rows, cols, dst.stride);
}

void LaunchRepackMxfp4ToPlanar(const BlockMxfp4* src, const PlanarMxfp4& dst,
                               int n_experts, int rows, int cols, hipStream_t stream) {
  int nb = cols >> 5;
  dim3 grid(n_experts * rows, (nb + 7) / 8);
  hipLaunchKernelGGL(k_repack_mxfp4_to_planar, grid, dim3(256), 0, stream,
                     src, dst.w, dst.sc, n_experts, rows, cols, dst.stride);
}

void LaunchRepackMxfp4ToCol(const BlockMxfp4* src, const PlanarMxfp4& dst, uint32_t* low_scales,
                            int n_experts, int cols, hipStream_t stream) {
  hipLaunchKernelGGL(k_repack_mxfp4_to_col, dim3(n_experts * 96, cols >> 5), dim3(128), 0, stream,
                     src, dst.w, dst.sc, low_scales, n_experts, cols >> 5);
}

void LaunchQuantizePlanarQ8(const float* x, const PlanarActQ8& out, int n_tokens, int K, hipStream_t stream) {
  int nb = K >> 5;
  dim3 grid((nb + 7) / 8, n_tokens);
  hipLaunchKernelGGL(k_quant_planar_q8, grid, dim3(256), 0, stream,
                     x, out.i8, out.sc, K);
}

template <bool DO_MIX, bool DO_PAIR>
static void LaunchHcFusedDispatch(void* streams,
                                  const float* mix, const float* w_write, const float* update,
                                  const float* update_extra,
                                  const float* w_read_a, const float* norm_a,
                                  float* out_a_f32, const PlanarActQ8& out_a_pq8, BlockQ8_1* out_a_q8_opt,
                                  const float* w_read_b, const float* norm_b,
                                  float* out_b_f32, const PlanarActQ8* out_b_pq8, BlockQ8_1* out_b_q8_opt,
                                  int n_tokens, int n_embd, float eps, hipStream_t stream,
                                  bool bf16_streams, bool write_q8) {
  int8_t* bi8 = out_b_pq8 ? out_b_pq8->i8 : nullptr;
  float*  bsc = out_b_pq8 ? out_b_pq8->sc : nullptr;
  if (bf16_streams) {
    if (write_q8) {
      hipLaunchKernelGGL((k_hc_fused_dual_q8<DO_MIX, DO_PAIR, true, true>), dim3(n_tokens), dim3(256), 0, stream,
                         streams, mix, w_write, update, update_extra,
                         w_read_a, norm_a, out_a_f32, out_a_pq8.i8, out_a_pq8.sc, out_a_q8_opt,
                         w_read_b, norm_b, out_b_f32, bi8, bsc, out_b_q8_opt, n_embd, eps);
    } else {
      hipLaunchKernelGGL((k_hc_fused_dual_q8<DO_MIX, DO_PAIR, true, false>), dim3(n_tokens), dim3(256), 0, stream,
                         streams, mix, w_write, update, update_extra,
                         w_read_a, norm_a, out_a_f32, nullptr, nullptr, nullptr,
                         w_read_b, norm_b, out_b_f32, nullptr, nullptr, nullptr, n_embd, eps);
    }
  } else {
    if (write_q8) {
      hipLaunchKernelGGL((k_hc_fused_dual_q8<DO_MIX, DO_PAIR, false, true>), dim3(n_tokens), dim3(256), 0, stream,
                         streams, mix, w_write, update, update_extra,
                         w_read_a, norm_a, out_a_f32, out_a_pq8.i8, out_a_pq8.sc, out_a_q8_opt,
                         w_read_b, norm_b, out_b_f32, bi8, bsc, out_b_q8_opt, n_embd, eps);
    } else {
      hipLaunchKernelGGL((k_hc_fused_dual_q8<DO_MIX, DO_PAIR, false, false>), dim3(n_tokens), dim3(256), 0, stream,
                         streams, mix, w_write, update, update_extra,
                         w_read_a, norm_a, out_a_f32, nullptr, nullptr, nullptr,
                         w_read_b, norm_b, out_b_f32, nullptr, nullptr, nullptr, n_embd, eps);
    }
  }
}

void LaunchHcReadRmsNormDualQ8(const float* streams, const float* w_read, const float* norm,
                               float* out_f32, const PlanarActQ8& out_pq8, BlockQ8_1* out_q8_opt,
                               int n_tokens, int n_embd, float eps, hipStream_t stream,
                               bool bf16_streams, bool write_q8) {
  LaunchHcFusedDispatch<false, false>(const_cast<float*>(streams), nullptr, nullptr, nullptr, nullptr,
                                      w_read, norm, out_f32, out_pq8, out_q8_opt,
                                      nullptr, nullptr, nullptr, nullptr, nullptr,
                                      n_tokens, n_embd, eps, stream, bf16_streams, write_q8);
}

void LaunchHcReadRmsNormDualPair(const float* streams,
                                 const float* w_read_a, const float* norm_a,
                                 float* out_a_f32, const PlanarActQ8& out_a_pq8, BlockQ8_1* out_a_q8_opt,
                                 const float* w_read_b, const float* norm_b,
                                 float* out_b_f32, const PlanarActQ8& out_b_pq8, BlockQ8_1* out_b_q8_opt,
                                 int n_tokens, int n_embd, float eps, hipStream_t stream,
                                 bool bf16_streams, bool write_q8) {
  LaunchHcFusedDispatch<false, true>(const_cast<float*>(streams), nullptr, nullptr, nullptr, nullptr,
                                     w_read_a, norm_a, out_a_f32, out_a_pq8, out_a_q8_opt,
                                     w_read_b, norm_b, out_b_f32, &out_b_pq8, out_b_q8_opt,
                                     n_tokens, n_embd, eps, stream, bf16_streams, write_q8);
}

void LaunchHcMixWriteReadDualQ8(float* streams,
                                const float* mix, const float* w_write, const float* update,
                                const float* w_read, const float* norm,
                                float* out_f32, const PlanarActQ8& out_pq8, BlockQ8_1* out_q8_opt,
                                int n_tokens, int n_embd, float eps, hipStream_t stream,
                                const float* update_extra, bool bf16_streams, bool write_q8) {
  LaunchHcFusedDispatch<true, false>(streams, mix, w_write, update, update_extra,
                                     w_read, norm, out_f32, out_pq8, out_q8_opt,
                                     nullptr, nullptr, nullptr, nullptr, nullptr,
                                     n_tokens, n_embd, eps, stream, bf16_streams, write_q8);
}

void LaunchHcMixWriteReadDualPair(float* streams,
                                  const float* mix, const float* w_write, const float* update,
                                  const float* w_read_a, const float* norm_a,
                                  float* out_a_f32, const PlanarActQ8& out_a_pq8, BlockQ8_1* out_a_q8_opt,
                                  const float* w_read_b, const float* norm_b,
                                  float* out_b_f32, const PlanarActQ8& out_b_pq8, BlockQ8_1* out_b_q8_opt,
                                  int n_tokens, int n_embd, float eps, hipStream_t stream,
                                  const float* update_extra, bool bf16_streams, bool write_q8) {
  LaunchHcFusedDispatch<true, true>(streams, mix, w_write, update, update_extra,
                                    w_read_a, norm_a, out_a_f32, out_a_pq8, out_a_q8_opt,
                                    w_read_b, norm_b, out_b_f32, &out_b_pq8, out_b_q8_opt,
                                    n_tokens, n_embd, eps, stream, bf16_streams, write_q8);
}

void LaunchLinearBf16PairHipblas(hipblasHandle_t blas,
                                 const uint16_t* Wa, const uint16_t* Wb,
                                 const float* X_f32, uint16_t* scratch_bf16_x,
                                 float* out_a, float* out_b,
                                 int Ma, int Mb, int N, int K, hipStream_t stream) {
  LaunchF32ToBf16(X_f32, scratch_bf16_x, N * K, stream);
  const float alpha = 1.0f, beta = 0.0f;
  hipblasSetStream(blas, stream);
  hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                Ma, N, K, &alpha,
                Wa, HIP_R_16BF, K,
                scratch_bf16_x, HIP_R_16BF, K,
                &beta,
                out_a, HIP_R_32F, Ma,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                Mb, N, K, &alpha,
                Wb, HIP_R_16BF, K,
                scratch_bf16_x, HIP_R_16BF, K,
                &beta,
                out_b, HIP_R_32F, Mb,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
}

void LaunchBf16ToF32(const uint16_t* src_bf16, float* dst_f32, int n_elems, hipStream_t stream) {
  hipLaunchKernelGGL(k_bf16_to_f32, dim3((n_elems + 255) / 256), dim3(256), 0, stream,
                     src_bf16, dst_f32, n_elems);
}

void LaunchLinearPlanarQ8(const PlanarQ8& W, const PlanarActQ8& X, float* out_f32,
                          int M, int N, int K, hipStream_t stream,
                          bool apply_act, float relu_clamp) {
  if (N >= 1 && N <= 8) {
    auto dispatch = [&]<bool ACT>() {
      if (N == 1 || (M & 1) != 0) {
        dim3 grid((M + 3) / 4);
        switch (N) {
          case 1: hipLaunchKernelGGL((k_gemv_planar_q8_mc<1, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 2: hipLaunchKernelGGL((k_gemv_planar_q8_mc<2, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 3: hipLaunchKernelGGL((k_gemv_planar_q8_mc<3, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 4: hipLaunchKernelGGL((k_gemv_planar_q8_mc<4, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 5: hipLaunchKernelGGL((k_gemv_planar_q8_mc<5, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 6: hipLaunchKernelGGL((k_gemv_planar_q8_mc<6, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 7: hipLaunchKernelGGL((k_gemv_planar_q8_mc<7, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 8: hipLaunchKernelGGL((k_gemv_planar_q8_mc<8, 1, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
        }
      } else {
        dim3 grid((M + 7) / 8);
        switch (N) {
          case 2: hipLaunchKernelGGL((k_gemv_planar_q8_mc<2, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 3: hipLaunchKernelGGL((k_gemv_planar_q8_mc<3, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 4: hipLaunchKernelGGL((k_gemv_planar_q8_mc<4, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 5: hipLaunchKernelGGL((k_gemv_planar_q8_mc<5, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 6: hipLaunchKernelGGL((k_gemv_planar_q8_mc<6, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 7: hipLaunchKernelGGL((k_gemv_planar_q8_mc<7, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
          case 8: hipLaunchKernelGGL((k_gemv_planar_q8_mc<8, 2, ACT>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K, relu_clamp); break;
        }
      }
    };
    if (apply_act) dispatch.template operator()<true>();
    else           dispatch.template operator()<false>();
    return;
  }
  dim3 grid((M + 127) / 128, (N + 127) / 128);
  if (apply_act) {
    hipLaunchKernelGGL((k_gemm_planar_q8_wmma<true>), grid, dim3(256), 0, stream,
                       W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, N, K, relu_clamp);
  } else {
    hipLaunchKernelGGL((k_gemm_planar_q8_wmma<false>), grid, dim3(256), 0, stream,
                       W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, N, K, relu_clamp);
  }
}

void LaunchLinearPlanarQ8Quad(const PlanarQ8& W0, int M0, float* out0,
                              const PlanarQ8& W1, int M1, float* out1,
                              const PlanarQ8& W2, int M2, float* out2,
                              const PlanarQ8& W3, int M3, float* out3,
                              const PlanarActQ8& X, int N, int K, hipStream_t stream) {
  MultiPlanarQ8Args a{};
  a.w[0] = W0.w; a.sc[0] = W0.sc; a.out[0] = out0; a.stride[0] = W0.stride; a.rows[0] = M0;
  a.w[1] = W1.w; a.sc[1] = W1.sc; a.out[1] = out1; a.stride[1] = W1.stride; a.rows[1] = M1;
  a.w[2] = W2.w; a.sc[2] = W2.sc; a.out[2] = out2; a.stride[2] = W2.stride; a.rows[2] = M2;
  a.w[3] = W3.w; a.sc[3] = W3.sc; a.out[3] = out3; a.stride[3] = W3.stride; a.rows[3] = M3;
  a.off[0] = 0; a.off[1] = M0; a.off[2] = M0 + M1; a.off[3] = M0 + M1 + M2; a.off[4] = M0 + M1 + M2 + M3;
  int tot = a.off[4];
  if (N == 1) {
    hipLaunchKernelGGL((k_gemv_planar_q8_multi<1, 1, 4>), dim3((tot + 3) / 4), dim3(128), 0, stream, a, X.i8, X.sc, K);
    return;
  }
  dim3 grid((tot + 7) / 8);
  switch (N) {
    case 2: hipLaunchKernelGGL((k_gemv_planar_q8_multi<2, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 3: hipLaunchKernelGGL((k_gemv_planar_q8_multi<3, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 4: hipLaunchKernelGGL((k_gemv_planar_q8_multi<4, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 5: hipLaunchKernelGGL((k_gemv_planar_q8_multi<5, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 6: hipLaunchKernelGGL((k_gemv_planar_q8_multi<6, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 7: hipLaunchKernelGGL((k_gemv_planar_q8_multi<7, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 8: hipLaunchKernelGGL((k_gemv_planar_q8_multi<8, 2, 4>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
  }
}

void LaunchLinearPlanarQ8Triple(const PlanarQ8& W0, int M0, float* out0,
                                const PlanarQ8& W1, int M1, float* out1,
                                const PlanarQ8& W2, int M2, float* out2,
                                const PlanarActQ8& X, int N, int K, hipStream_t stream) {
  MultiPlanarQ8Args a{};
  a.w[0] = W0.w; a.sc[0] = W0.sc; a.out[0] = out0; a.stride[0] = W0.stride; a.rows[0] = M0;
  a.w[1] = W1.w; a.sc[1] = W1.sc; a.out[1] = out1; a.stride[1] = W1.stride; a.rows[1] = M1;
  a.w[2] = W2.w; a.sc[2] = W2.sc; a.out[2] = out2; a.stride[2] = W2.stride; a.rows[2] = M2;
  a.off[0] = 0; a.off[1] = M0; a.off[2] = M0 + M1; a.off[3] = M0 + M1 + M2;
  int tot = a.off[3];
  if (N == 1) {
    hipLaunchKernelGGL((k_gemv_planar_q8_multi<1, 1, 3>), dim3((tot + 3) / 4), dim3(128), 0, stream, a, X.i8, X.sc, K);
    return;
  }
  dim3 grid((tot + 7) / 8);
  switch (N) {
    case 2: hipLaunchKernelGGL((k_gemv_planar_q8_multi<2, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 3: hipLaunchKernelGGL((k_gemv_planar_q8_multi<3, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 4: hipLaunchKernelGGL((k_gemv_planar_q8_multi<4, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 5: hipLaunchKernelGGL((k_gemv_planar_q8_multi<5, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 6: hipLaunchKernelGGL((k_gemv_planar_q8_multi<6, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 7: hipLaunchKernelGGL((k_gemv_planar_q8_multi<7, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
    case 8: hipLaunchKernelGGL((k_gemv_planar_q8_multi<8, 2, 3>), grid, dim3(128), 0, stream, a, X.i8, X.sc, K); break;
  }
}

void LaunchLinearPlanarIq4(const PlanarIq4Nl& W, const PlanarActQ8& X, float* out_f32,
                           int M, int N, int K, hipStream_t stream,
                           bool apply_act, float relu_clamp) {
  if (N >= 1 && N <= 8) {
    if (N == 1 || (M & 1) != 0) {
      dim3 grid((M + 3) / 4);
      switch (N) {
        case 1: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<1, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 2: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<2, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 3: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<3, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 4: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<4, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 5: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<5, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 6: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<6, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 7: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<7, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 8: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<8, 1>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
      }
    } else {
      dim3 grid((M + 7) / 8);
      switch (N) {
        case 2: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<2, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 3: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<3, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 4: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<4, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 5: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<5, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 6: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<6, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 7: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<7, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
        case 8: hipLaunchKernelGGL((k_gemv_planar_iq4_mc<8, 2>), grid, dim3(128), 0, stream, W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, K); break;
      }
    }
    if (apply_act) LaunchReluTanhSqrInplace(out_f32, N * M, relu_clamp, stream);
    return;
  }
  dim3 grid((M + 127) / 128, (N + 127) / 128);
  if (apply_act) {
    hipLaunchKernelGGL((k_gemm_planar_iq4_wmma<true>), grid, dim3(256), 0, stream,
                       W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, N, K, relu_clamp);
  } else {
    hipLaunchKernelGGL((k_gemm_planar_iq4_wmma<false>), grid, dim3(256), 0, stream,
                       W.w, W.sc, W.stride, X.i8, X.sc, out_f32, M, N, K, relu_clamp);
  }
}

void LaunchMoeDecodeDedupRoutes(const int32_t* ids, const MoeGroupedScratch& sc,
                                int n_tokens, int k_used, int n_experts, hipStream_t stream) {
  hipLaunchKernelGGL(k_moe_dedup_routes, dim3(1), dim3(128), 0, stream,
                     ids, sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles,
                     n_tokens * k_used, n_experts);
}

void LaunchMoePlanarUpActGrouped(const PlanarActQ8& lat, const PlanarMxfp4& w_up_exps,
                                 const MoeGroupedScratch& sc, const PlanarActQ8& out_h_pq8,
                                 int n_tokens, int k_used, int ff_dim, int lat_dim,
                                 float relu_clamp, hipStream_t stream) {
  dim3 grid((ff_dim + 31) / 32, n_tokens * k_used);
  hipLaunchKernelGGL(k_moe_planar_up_act_grouped, grid, dim3(256), 0, stream,
                     lat.i8, lat.sc, w_up_exps.w, w_up_exps.sc, w_up_exps.stride,
                     sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles,
                     out_h_pq8.i8, out_h_pq8.sc, k_used, ff_dim, lat_dim, relu_clamp);
}

void LaunchMoePlanarDownGroupedReduce(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                                      const MoeGroupedScratch& sc, const float* weights, float* out_lat,
                                      int n_tokens, int k_used, int lat_dim, int ff_dim,
                                      hipStream_t stream) {
  if (w_down_exps.col) {
    hipLaunchKernelGGL(k_moe_col_down_grouped, dim3(3, n_tokens * k_used), dim3(256), 0, stream,
                       h.i8, h.sc, w_down_exps.w, w_down_exps.sc, sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles, sc.sorted_lat_out);
    hipLaunchKernelGGL(k_moe_reduce_slots, dim3((lat_dim + 255) / 256, n_tokens), dim3(256), 0, stream,
                       sc.sorted_lat_out, weights, out_lat, k_used, lat_dim);
    return;
  }
  dim3 grid((lat_dim + 7) / 8, n_tokens * k_used);
  hipLaunchKernelGGL(k_moe_planar_down_grouped, grid, dim3(128), 0, stream,
                     h.i8, h.sc, w_down_exps.w, w_down_exps.sc, w_down_exps.stride,
                     sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles,
                     sc.sorted_lat_out, lat_dim, ff_dim);
  hipLaunchKernelGGL(k_moe_reduce_slots, dim3((lat_dim + 255) / 256, n_tokens), dim3(256), 0, stream,
                     sc.sorted_lat_out, weights, out_lat, k_used, lat_dim);
}

void LaunchMoePlanarUpAct(const PlanarActQ8& lat, const PlanarMxfp4& w_up_exps,
                          const int32_t* ids, float* out_h,
                          int n_tokens, int k_used, int ff_dim, int lat_dim,
                          float relu_clamp, hipStream_t stream) {
  dim3 grid((ff_dim + 7) / 8, k_used, n_tokens);
  hipLaunchKernelGGL(k_moe_planar_up_act, grid, dim3(128), 0, stream,
                     lat.i8, lat.sc, w_up_exps.w, w_up_exps.sc, w_up_exps.stride,
                     ids, out_h, k_used, ff_dim, lat_dim, relu_clamp);
}

void LaunchMoePlanarDownReduce(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                               const int32_t* ids, const float* weights, float* out_lat,
                               int n_tokens, int k_used, int lat_dim, int ff_dim,
                               hipStream_t stream, float* slot_out) {
  if (w_down_exps.col) {
    hipLaunchKernelGGL(k_moe_col_down_slots, dim3(3, n_tokens * k_used), dim3(256), 0, stream,
                       h.i8, h.sc, w_down_exps.w, w_down_exps.sc, ids, slot_out);
    hipLaunchKernelGGL(k_moe_reduce_slots, dim3((lat_dim + 255) / 256, n_tokens), dim3(256), 0, stream,
                       slot_out, weights, out_lat, k_used, lat_dim);
    return;
  }
  dim3 grid((lat_dim + 3) / 4, n_tokens);
  hipLaunchKernelGGL(k_moe_planar_down_reduce, grid, dim3(128), 0, stream,
                     h.i8, h.sc, w_down_exps.w, w_down_exps.sc, w_down_exps.stride,
                     ids, weights, out_lat, k_used, lat_dim, ff_dim);
}

void LaunchMoeGroupedPreparePlanar(const int32_t* ids, const PlanarActQ8& lat,
                                   const MoeGroupedScratch& sc,
                                   int n_tokens, int k_used, int n_experts, int lat_dim,
                                   hipStream_t stream) {
  int n_pairs = n_tokens * k_used;
  (void)hipMemsetAsync(sc.exp_cnt, 0, static_cast<size_t>(n_experts) * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL((k_moe_prefix_tiles<128>), dim3(1), dim3(512), 0, stream,
                     sc.exp_cnt, sc.exp_off, sc.exp_cur,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, n_experts);
  hipLaunchKernelGGL(k_moe_scatter_planar_lat, dim3(n_pairs), dim3(32), 0, stream,
                     ids, lat.i8, lat.sc, sc.exp_cur, sc.unsort_pos,
                     sc.sorted_lat_pq8.i8, sc.sorted_lat_pq8.sc, k_used, lat_dim);
}

void LaunchMoeGroupedPlanarMxfp4Wmma(const PlanarActQ8& x_sorted, const PlanarMxfp4& w_exps,
                                     const MoeGroupedScratch& sc,
                                     float* out_sorted, const PlanarActQ8* out_sorted_pq8,
                                     int n_tokens, int k_used, int n_experts,
                                     int M, int K, bool apply_act, float relu_clamp,
                                     hipStream_t stream) {
  int max_tiles = (n_tokens * k_used + 127) / 128 + n_experts;
  dim3 grid((M + 127) / 128, max_tiles);
  if (apply_act && out_sorted_pq8 != nullptr) {
    hipLaunchKernelGGL((k_moe_grouped_planar_mxfp4_wmma<true>), grid, dim3(256), 0, stream,
                       x_sorted.i8, x_sorted.sc, w_exps.w, w_exps.sc, w_exps.stride,
                       sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles,
                       out_sorted, out_sorted_pq8->i8, out_sorted_pq8->sc, M, K, relu_clamp);
  } else {
    hipLaunchKernelGGL((k_moe_grouped_planar_mxfp4_wmma<false>), grid, dim3(256), 0, stream,
                       x_sorted.i8, x_sorted.sc, w_exps.w, w_exps.sc, w_exps.stride,
                       sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles,
                       out_sorted, nullptr, nullptr, M, K, relu_clamp);
  }
}

void LaunchMoeGroupedPrepareBf16(const int32_t* ids, const float* lat_f32,
                                 const MoeGroupedScratch& sc,
                                 int n_tokens, int k_used, int n_experts, int lat_dim,
                                 hipStream_t stream) {
  (void)lat_dim;
  int n_pairs = n_tokens * k_used;
  (void)hipMemsetAsync(sc.exp_cnt, 0, static_cast<size_t>(n_experts) * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL((k_moe_prefix_tiles<128>), dim3(1), dim3(512), 0, stream,
                     sc.exp_cnt, sc.exp_off, sc.exp_cur,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, n_experts);
  hipLaunchKernelGGL(k_moe_scatter_route, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cur, sc.unsort_pos, sc.sorted_tok, n_pairs, k_used);
  int n_vecs = n_pairs * (768 / 8);
  hipLaunchKernelGGL(k_moe_group_input_bf16, dim3((n_vecs + 255) / 256), dim3(256), 0, stream,
                     lat_f32, sc.sorted_tok, sc.sorted_lat_bf16, n_pairs);
}

void LaunchMoeGroupedPrepareBf16FromBf16(const int32_t* ids, const uint16_t* lat_bf16,
                                         const MoeGroupedScratch& sc,
                                         int n_tokens, int k_used, int n_experts, int lat_dim,
                                         hipStream_t stream, bool partial) {
  (void)lat_dim;
  int n_pairs = n_tokens * k_used;
  (void)hipMemsetAsync(sc.exp_cnt, 0, static_cast<size_t>(n_experts) * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL((k_moe_prefix_tiles<128>), dim3(1), dim3(512), 0, stream,
                     sc.exp_cnt, sc.exp_off, sc.exp_cur,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, n_experts);
  hipLaunchKernelGGL(k_moe_scatter_route, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids, sc.exp_cur, sc.unsort_pos, sc.sorted_tok, n_pairs, k_used);
  int n_vecs = n_pairs * (768 / 8);
  hipLaunchKernelGGL(k_moe_group_input_bf16_from_bf16, dim3((n_vecs + 255) / 256), dim3(256), 0, stream,
                     lat_bf16, sc.sorted_tok, sc.sorted_lat_bf16, n_pairs,
                     partial ? sc.exp_off + n_experts - 1 : nullptr, partial ? sc.exp_cnt + n_experts - 1 : nullptr);
}

void LaunchPfCardSplit(const int32_t* ids, const int16_t* hot_map, const MoeGroupedScratch& sc, int16_t* card_of,
                       int32_t* ids_igpu, int32_t* ids_card, int n_pairs, int n_experts, int cap, hipStream_t stream) {
  (void)hipMemsetAsync(sc.exp_cnt, 0, static_cast<size_t>(n_experts) * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream, ids, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL(k_pf_card_choose, dim3(1), dim3(512), 0, stream, sc.exp_cnt, hot_map, card_of, n_experts, cap);
  hipLaunchKernelGGL(k_pf_card_ids, dim3((n_pairs + 255) / 256), dim3(256), 0, stream, ids, card_of, ids_igpu, ids_card, n_pairs);
}

void LaunchPfCardPrepare(const int32_t* ids_card, const uint16_t* lat_bf16, const MoeGroupedScratch& sc, int n_pairs, int k_used,
                         int n_hot, int slots, hipStream_t stream) {
  (void)hipMemsetAsync(sc.exp_cnt, 0, 512 * sizeof(int32_t), stream);
  hipLaunchKernelGGL(k_moe_count, dim3((n_pairs + 255) / 256), dim3(256), 0, stream, ids_card, sc.exp_cnt, n_pairs);
  hipLaunchKernelGGL((k_moe_prefix_tiles<128>), dim3(1), dim3(512), 0, stream, sc.exp_cnt, sc.exp_off, sc.exp_cur,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, n_hot);
  hipLaunchKernelGGL(k_moe_scatter_route, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     ids_card, sc.exp_cur, sc.unsort_pos, sc.sorted_tok, n_pairs, k_used);
  hipLaunchKernelGGL(k_moe_group_input_bf16_from_bf16, dim3((slots * 96 + 255) / 256), dim3(256), 0, stream,
                     lat_bf16, sc.sorted_tok, sc.sorted_lat_bf16, slots, sc.exp_off + n_hot - 1, sc.exp_cnt + n_hot - 1);
}

void LaunchPfCardAdd(float* lat, const float* add, int n, hipStream_t stream) {
  hipLaunchKernelGGL(k_pf_card_add, dim3((n + 255) / 256), dim3(256), 0, stream, lat, add, n);
}

void LaunchMoeGroupedReduceBf16(const float* sorted_lat_out, const int32_t* unsort_pos,
                                const float* exp_weights, uint16_t* out_lat_bf16,
                                int n_tokens, int k_used, int lat_dim, hipStream_t stream) {
  dim3 grid((lat_dim + 255) / 256, n_tokens);
  hipLaunchKernelGGL(k_moe_grouped_reduce_bf16, grid, dim3(256), 0, stream,
                     sorted_lat_out, unsort_pos, exp_weights, out_lat_bf16, k_used, lat_dim);
}

void LaunchMoeGroupedBf16W1(const uint16_t* sorted_lat_bf16, const PlanarMxfp4& w_up_exps,
                            const MoeGroupedScratch& sc, uint16_t* sorted_h_bf16,
                            int n_tokens, int k_used, int n_experts, float relu_clamp,
                            hipStream_t stream) {
  int n_pairs = n_tokens * k_used;
  int max_tiles = (n_pairs + 127) / 128 + n_experts;
  dim3 grid(4096 / 128, max_tiles);
  hipLaunchKernelGGL(k_moe_bf16_w1, grid, dim3(128), 0, stream,
                     sorted_lat_bf16, w_up_exps.w, w_up_exps.sc, w_up_exps.stride,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles,
                     sorted_h_bf16, n_pairs, relu_clamp);
}

void LaunchMoeGroupedBf16W2(const uint16_t* sorted_h_bf16, const PlanarMxfp4& w_down_exps,
                            const MoeGroupedScratch& sc, float* out_sorted,
                            int n_tokens, int k_used, int n_experts,
                            hipStream_t stream) {
  int n_pairs = n_tokens * k_used;
  int max_tiles = (n_pairs + 127) / 128 + n_experts;
  dim3 grid(768 / 64, max_tiles);
  if (w_down_exps.col) {
    hipLaunchKernelGGL(k_moe_col_bf16_w2, grid, dim3(128), 0, stream, sorted_h_bf16, w_down_exps.w, w_down_exps.sc,
                       sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, out_sorted, n_pairs);
    return;
  }
  hipLaunchKernelGGL(k_moe_bf16_w2, grid, dim3(128), 0, stream,
                     sorted_h_bf16, w_down_exps.w, w_down_exps.sc, w_down_exps.stride,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles,
                     out_sorted, n_pairs);
}

void LaunchMoeGroupedBf16W1Slots(const uint16_t* sorted_lat_bf16, const PlanarMxfp4& w, const MoeGroupedScratch& sc,
                                 uint16_t* sorted_h_bf16, int slots, int n_experts, float relu_clamp, hipStream_t stream) {
  hipLaunchKernelGGL(k_moe_bf16_w1, dim3(4096 / 128, slots / 128 + n_experts + 1), dim3(128), 0, stream, sorted_lat_bf16, w.w, w.sc, w.stride,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, sorted_h_bf16, slots, relu_clamp);
}

void LaunchMoeGroupedBf16W2Slots(const uint16_t* sorted_h_bf16, const PlanarMxfp4& w, const MoeGroupedScratch& sc, float* out_sorted,
                                 int slots, int n_experts, hipStream_t stream) {  // column layout only
  hipLaunchKernelGGL(k_moe_col_bf16_w2, dim3(768 / 64, slots / 128 + n_experts + 1), dim3(128), 0, stream, sorted_h_bf16, w.w, w.sc,
                     sc.tile_exp, sc.tile_off, sc.tile_cnt, sc.total_tiles, out_sorted, slots);
}

void LaunchHeadScreenBuildRadius(const PlanarQ8& exact_q8, const PlanarIq4Nl& coarse_q4,
                                 float* out_radius, int M, int K, hipStream_t stream) {
  hipLaunchKernelGGL(k_head_screen_build_radius, dim3((M + 3) / 4), dim3(128), 0, stream,
                     exact_q8.w, exact_q8.sc, exact_q8.stride,
                     coarse_q4.w, coarse_q4.sc, coarse_q4.stride,
                     out_radius, M, K);
}

// ---------- 32K Prefix + 32-token Band-Selected Draft LM Head (PlanarIq4Nl, streaming aux=6) ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
__device__ __forceinline__ float d_score_planar_iq4_row_stream(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Wsc,
    int stride,
    const int8_t* __restrict__ X,
    const float* __restrict__ Xsc,
    int row, int M, int K) {
  int lane = threadIdx.x & 31;
  int nb   = K >> 5;
  const uint16_t* wsc_g = Wsc + static_cast<size_t>(row >> 5) * nb * 32 + d_slot_of(row & 31);
  float acc = 0.0f;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * stride));
  const uint32_t row_off = static_cast<uint32_t>(static_cast<size_t>(row) * stride);
#else
  const uint8_t* w_row = W + static_cast<size_t>(row) * stride;
#endif
  for (int b = lane; b < nb; b += 32) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off + static_cast<uint32_t>(b << 4), 0, 6);
    uint4 wq = __builtin_bit_cast(uint4, raw);
#else
    uint4 wq = *reinterpret_cast<const uint4*>(w_row + (b << 4));
#endif
    int wlo0 = d_iq4nl_i8(wq.x & 0x0F0F0F0Fu);
    int wlo1 = d_iq4nl_i8(wq.y & 0x0F0F0F0Fu);
    int wlo2 = d_iq4nl_i8(wq.z & 0x0F0F0F0Fu);
    int wlo3 = d_iq4nl_i8(wq.w & 0x0F0F0F0Fu);
    int whi0 = d_iq4nl_i8((wq.x >> 4) & 0x0F0F0F0Fu);
    int whi1 = d_iq4nl_i8((wq.y >> 4) & 0x0F0F0F0Fu);
    int whi2 = d_iq4nl_i8((wq.z >> 4) & 0x0F0F0F0Fu);
    int whi3 = d_iq4nl_i8((wq.w >> 4) & 0x0F0F0F0Fu);
    float wd = d_bf16_to_f32(wsc_g[static_cast<size_t>(b) * 32]);
    const uint4* xp = reinterpret_cast<const uint4*>(X + (b << 5));
    uint4 x0 = xp[0];
    uint4 x1 = xp[1];
    int isum = 0;
    isum = d_sdot4(wlo0, static_cast<int>(x0.x), isum);
    isum = d_sdot4(wlo1, static_cast<int>(x0.y), isum);
    isum = d_sdot4(wlo2, static_cast<int>(x0.z), isum);
    isum = d_sdot4(wlo3, static_cast<int>(x0.w), isum);
    isum = d_sdot4(whi0, static_cast<int>(x1.x), isum);
    isum = d_sdot4(whi1, static_cast<int>(x1.y), isum);
    isum = d_sdot4(whi2, static_cast<int>(x1.z), isum);
    isum = d_sdot4(whi3, static_cast<int>(x1.w), isum);
    acc = fmaf(static_cast<float>(isum), wd * Xsc[b], acc);
  }
  return warp_reduce_sum32(acc);
}

template <int NT>
__device__ __forceinline__ void d_score_planar_iq4_row_stream_mc(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Wsc,
    int stride,
    const int8_t* __restrict__ X,
    const float* __restrict__ Xsc,
    int row, int M, int K,
    float (&out_scores)[NT]) {
  int lane = threadIdx.x & 31;
  int nb   = K >> 5;
  const uint16_t* wsc_g = Wsc + static_cast<size_t>(row >> 5) * nb * 32 + d_slot_of(row & 31);
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const auto wr = d_buf_rsrc(W, static_cast<uint32_t>(static_cast<size_t>(M) * stride));
  const uint32_t row_off = static_cast<uint32_t>(static_cast<size_t>(row) * stride);
#else
  const uint8_t* w_row = W + static_cast<size_t>(row) * stride;
#endif
  for (int b = lane; b < nb; b += 32) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto raw = __builtin_amdgcn_raw_buffer_load_b128(wr, row_off + static_cast<uint32_t>(b << 4), 0, 6);
    uint4 wq = __builtin_bit_cast(uint4, raw);
#else
    uint4 wq = *reinterpret_cast<const uint4*>(w_row + (b << 4));
#endif
    int wlo0 = d_iq4nl_i8(wq.x & 0x0F0F0F0Fu);
    int wlo1 = d_iq4nl_i8(wq.y & 0x0F0F0F0Fu);
    int wlo2 = d_iq4nl_i8(wq.z & 0x0F0F0F0Fu);
    int wlo3 = d_iq4nl_i8(wq.w & 0x0F0F0F0Fu);
    int whi0 = d_iq4nl_i8((wq.x >> 4) & 0x0F0F0F0Fu);
    int whi1 = d_iq4nl_i8((wq.y >> 4) & 0x0F0F0F0Fu);
    int whi2 = d_iq4nl_i8((wq.z >> 4) & 0x0F0F0F0Fu);
    int whi3 = d_iq4nl_i8((wq.w >> 4) & 0x0F0F0F0Fu);
    float wd = d_bf16_to_f32(wsc_g[static_cast<size_t>(b) * 32]);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + (b << 5));
      uint4 x0 = xp[0];
      uint4 x1 = xp[1];
      int isum = 0;
      isum = d_sdot4(wlo0, static_cast<int>(x0.x), isum);
      isum = d_sdot4(wlo1, static_cast<int>(x0.y), isum);
      isum = d_sdot4(wlo2, static_cast<int>(x0.z), isum);
      isum = d_sdot4(wlo3, static_cast<int>(x0.w), isum);
      isum = d_sdot4(whi0, static_cast<int>(x1.x), isum);
      isum = d_sdot4(whi1, static_cast<int>(x1.y), isum);
      isum = d_sdot4(whi2, static_cast<int>(x1.z), isum);
      isum = d_sdot4(whi3, static_cast<int>(x1.w), isum);
      acc[t] = fmaf(static_cast<float>(isum), wd * Xsc[static_cast<size_t>(t) * nb + b], acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) out_scores[t] = warp_reduce_sum32(acc[t]);
}

template <int NT>
__global__ void __launch_bounds__(128)
k_draft_head_prefix_iq4(const uint8_t* __restrict__ W,
                        const uint16_t* __restrict__ Wsc,
                        int stride,
                        const int8_t* __restrict__ X,
                        const float* __restrict__ Xsc,
                        float* __restrict__ out,
                        int prefix, int M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = static_cast<int>(blockIdx.x) * 4 + wave;
  if (row >= prefix) return;
  float sc[NT];
  d_score_planar_iq4_row_stream_mc<NT>(W, Wsc, stride, X, Xsc, row, M, K, sc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * M + row] = sc[t];
  }
}

template <int NT>
__global__ void __launch_bounds__(128)
k_draft_head_bands_iq4(const uint8_t* __restrict__ W,
                       const uint16_t* __restrict__ Wsc,
                       int stride,
                       const int8_t* __restrict__ X,
                       const float* __restrict__ Xsc,
                       const float* __restrict__ prior,
                       float* __restrict__ out,
                       int prefix, int M, int K) {
  int wave  = threadIdx.x >> 5;
  int lane  = threadIdx.x & 31;
  int first = prefix + (static_cast<int>(blockIdx.x) * 4 + wave) * 32;
  if (first >= M) return;
  float pv = (first + lane < M) ? prior[first + lane] : -INFINITY;
  float peak = warp_reduce_max32(pv);
  uint64_t mask = __ballot(pv == peak);
  int sel = mask ? (__ffsll(static_cast<long long>(mask)) - 1) : 0;
  if (first + lane < M && lane != sel) {
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * M + first + lane] = -INFINITY;
  }
  int row = first + sel;
  float sc[NT];
  d_score_planar_iq4_row_stream_mc<NT>(W, Wsc, stride, X, Xsc, row, M, K, sc);
  if (lane == 0 && row < M) {
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * M + row] = sc[t];
  }
}

__global__ void __launch_bounds__(128)
k_gather_planar_iq4_rows(const uint8_t* __restrict__ src_w,
                         const uint16_t* __restrict__ src_sc,
                         int src_stride,
                         uint8_t* __restrict__ dst_w,
                         uint16_t* __restrict__ dst_sc,
                         int dst_stride,
                         const int32_t* __restrict__ id_map,
                         int dst_rows, int cols) {
  int dst_row = static_cast<int>(blockIdx.x);
  if (dst_row >= dst_rows) return;
  int src_row = id_map[dst_row];
  int nb = cols >> 5;  // each 32-weight block = 16 packed bytes = 1 uint4 + 1 BF16 scale
  const uint4* sw = reinterpret_cast<const uint4*>(src_w + static_cast<size_t>(src_row) * src_stride);
  uint4* dw = reinterpret_cast<uint4*>(dst_w + static_cast<size_t>(dst_row) * dst_stride);
  const uint16_t* ssc_g = src_sc + static_cast<size_t>(src_row >> 5) * nb * 32 + d_slot_of(src_row & 31);
  uint16_t* dsc_g = dst_sc + static_cast<size_t>(dst_row >> 5) * nb * 32 + d_slot_of(dst_row & 31);
  for (int b = static_cast<int>(threadIdx.x); b < nb; b += static_cast<int>(blockDim.x)) {
    dw[b] = sw[b];
    dsc_g[static_cast<size_t>(b) * 32] = ssc_g[static_cast<size_t>(b) * 32];
  }
}

template <int NT>
__global__ void __launch_bounds__(128)
k_draft_head_compact_iq4(const uint8_t* __restrict__ W,
                         const uint16_t* __restrict__ Wsc,
                         int stride,
                         const int8_t* __restrict__ X,
                         const float* __restrict__ Xsc,
                         float* __restrict__ out,
                         int compact_rows, int stride_out, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row  = static_cast<int>(blockIdx.x) * 4 + wave;
  if (row >= compact_rows) return;
  float sc[NT];
  d_score_planar_iq4_row_stream_mc<NT>(W, Wsc, stride, X, Xsc, row, compact_rows, K, sc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * stride_out + row] = sc[t];
  }
}

template <int NT>
__global__ void __launch_bounds__(128)
k_draft_head_gather_iq4(const uint8_t* __restrict__ W_full,
                        const uint16_t* __restrict__ Wsc_full,
                        int stride_full,
                        const int8_t* __restrict__ X,
                        const float* __restrict__ Xsc,
                        const int32_t* __restrict__ d_ctx_ids,
                        float* __restrict__ out,
                        int compact_rows, int n_ctx, int stride_out, int full_M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx  = static_cast<int>(blockIdx.x) * 4 + wave;
  if (idx >= n_ctx) return;
  int src_row = d_ctx_ids[idx];
  float sc[NT];
  d_score_planar_iq4_row_stream_mc<NT>(W_full, Wsc_full, stride_full, X, Xsc, src_row, full_M, K, sc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * stride_out + compact_rows + idx] = sc[t];
  }
}

template <int NT>
__global__ void __launch_bounds__(128)
k_draft_head_prior_bands_iq4(const uint8_t* __restrict__ W_full,
                             const uint16_t* __restrict__ Wsc_full,
                             int stride_full,
                             const int8_t* __restrict__ X,
                             const float* __restrict__ Xsc,
                             const float* __restrict__ prior,
                             int32_t* __restrict__ d_id_map,
                             float* __restrict__ out,
                             int base_out_idx, int tail_start, int n_bands,
                             int stride_out, int full_M, int K) {
  int wave = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int b    = static_cast<int>(blockIdx.x) * 4 + wave;
  if (b >= n_bands) return;
  int first = tail_start + b * 64;
  int idx0 = first + lane;
  int idx1 = first + 32 + lane;
  float v0 = (idx0 < full_M) ? prior[idx0] : -INFINITY;
  float v1 = (idx1 < full_M) ? prior[idx1] : -INFINITY;
  float pv = (v1 > v0) ? v1 : v0;
  int sel_local = (v1 > v0) ? (32 + lane) : lane;
  float peak = warp_reduce_max32(pv);
  uint64_t mask = __ballot(pv == peak);
  int win_lane = mask ? (__ffsll(static_cast<long long>(mask)) - 1) : 0;
  int sel_off = __shfl(sel_local, win_lane, 32);
  int src_row = first + sel_off;
  if (src_row >= full_M) src_row = full_M - 1;
  float sc[NT];
  d_score_planar_iq4_row_stream_mc<NT>(W_full, Wsc_full, stride_full, X, Xsc, src_row, full_M, K, sc);
  if (lane == 0) {
    d_id_map[base_out_idx + b] = src_row;
#pragma unroll
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * stride_out + base_out_idx + b] = sc[t];
  }
}

void LaunchGatherPlanarIq4Rows(const PlanarIq4Nl& src, const PlanarIq4Nl& dst,
                               const int32_t* d_id_map, int dst_rows, int cols,
                               hipStream_t stream) {
  if (dst_rows <= 0) return;
  hipLaunchKernelGGL(k_gather_planar_iq4_rows, dim3(dst_rows), dim3(128), 0, stream,
                     src.w, src.sc, src.stride, dst.w, dst.sc, dst.stride,
                     d_id_map, dst_rows, cols);
}

void LaunchDraftHeadCompact(const PlanarIq4Nl& compact_q4, const PlanarIq4Nl& full_q4,
                            const PlanarActQ8& X, const int32_t* d_ctx_ids, int n_ctx,
                            const float* prior_logits, int tail_start, int n_bands,
                            int32_t* d_id_map, float* out_logits,
                            int compact_rows, int full_M, int K,
                            hipStream_t stream, int n_tokens) {
  const int use_bands = (prior_logits != nullptr && d_id_map != nullptr && n_bands > 0 && tail_start < full_M) ? n_bands : 0;
  const int stride_out = compact_rows + n_ctx + use_bands;
  auto launch_nt = [&](auto tag) {
    constexpr int NT = decltype(tag)::value;
    hipLaunchKernelGGL((k_draft_head_compact_iq4<NT>), dim3((compact_rows + 3) / 4), dim3(128), 0, stream,
                       compact_q4.w, compact_q4.sc, compact_q4.stride,
                       X.i8, X.sc, out_logits, compact_rows, stride_out, K);
    if (n_ctx > 0 && d_ctx_ids != nullptr) {
      hipLaunchKernelGGL((k_draft_head_gather_iq4<NT>), dim3((n_ctx + 3) / 4), dim3(128), 0, stream,
                         full_q4.w, full_q4.sc, full_q4.stride,
                         X.i8, X.sc, d_ctx_ids, out_logits, compact_rows, n_ctx, stride_out, full_M, K);
    }
    if (use_bands > 0) {
      hipLaunchKernelGGL((k_draft_head_prior_bands_iq4<NT>), dim3((use_bands + 3) / 4), dim3(128), 0, stream,
                         full_q4.w, full_q4.sc, full_q4.stride,
                         X.i8, X.sc, prior_logits, d_id_map, out_logits,
                         compact_rows + n_ctx, tail_start, use_bands, stride_out, full_M, K);
    }
  };
  switch (n_tokens) {
    case 2: launch_nt(std::integral_constant<int, 2>{}); break;
    case 3: launch_nt(std::integral_constant<int, 3>{}); break;
    case 4: launch_nt(std::integral_constant<int, 4>{}); break;
    default: launch_nt(std::integral_constant<int, 1>{}); break;
  }
}

// Fast 3-stage GPU top-2 + margin-filtered (-6.0) tempered confidence ranker for PlanTree2
// (exact match to Crucible batch_forward.h:231 gather.margin=-6 + tree.h:33-61 RankDraft, Apache-2.0).
struct DraftRankPartial {
  float   m1;
  float   m2;
  float   mass;
  int32_t id1;
  int32_t id2;
};

__device__ __forceinline__ bool d_better_entry(float sa, int32_t ia, float sb, int32_t ib) {
  return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ void d_merge_top2(DraftRankPartial& a, const DraftRankPartial& b) {
  if (b.id1 < 0) return;
  if (a.id1 < 0) { a = b; return; }
  float nm1, nm2;
  int32_t nid1, nid2;
  if (d_better_entry(a.m1, a.id1, b.m1, b.id1)) {
    nm1 = a.m1; nid1 = a.id1;
    if (b.id1 != nid1 && d_better_entry(b.m1, b.id1, a.m2, a.id2)) {
      nm2 = b.m1; nid2 = b.id1;
    } else {
      nm2 = a.m2; nid2 = a.id2;
    }
  } else {
    nm1 = b.m1; nid1 = b.id1;
    if (a.id1 != nid1 && d_better_entry(a.m1, a.id1, b.m2, b.id2)) {
      nm2 = a.m1; nid2 = a.id1;
    } else {
      nm2 = b.m2; nid2 = b.id2;
    }
  }
  a.m1 = nm1; a.id1 = nid1;
  a.m2 = nm2; a.id2 = nid2;
}

__global__ void __launch_bounds__(256)
k_draft_rank_top2_s1(const float* __restrict__ logits,
                     DraftRankPartial* __restrict__ partials,
                     int vocab) {
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int nblks = static_cast<int>(gridDim.x);
  const int chunk = (vocab + nblks - 1) / nblks;
  const int beg = blk * chunk;
  const int end = min(vocab, beg + chunk);
  const float* src = logits + static_cast<size_t>(row) * vocab;

  DraftRankPartial p{-INFINITY, -INFINITY, 0.0f, -1, -1};
  for (int i = beg + tid; i < end; i += 256) {
    float v = src[i];
    if (!isfinite(v)) continue;
    if (p.id1 < 0 || d_better_entry(v, i, p.m1, p.id1)) {
      p.m2 = p.m1; p.id2 = p.id1;
      p.m1 = v;    p.id1 = i;
    } else if (p.id2 < 0 || d_better_entry(v, i, p.m2, p.id2)) {
      p.m2 = v; p.id2 = i;
    }
  }

  __shared__ DraftRankPartial sh[256];
  sh[tid] = p;
  d_local_sync();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) d_merge_top2(sh[tid], sh[tid + s]);
    d_local_sync();
  }
  if (tid == 0) partials[row * nblks + blk] = sh[0];
}

__global__ void __launch_bounds__(64)
k_draft_rank_top2_s2(DraftRankPartial* __restrict__ partials, int nblks) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  __shared__ DraftRankPartial sh[64];
  sh[tid] = (tid < nblks) ? partials[row * nblks + tid] : DraftRankPartial{-INFINITY, -INFINITY, 0.0f, -1, -1};
  d_local_sync();
  for (int s = 32; s > 0; s >>= 1) {
    if (tid < s) d_merge_top2(sh[tid], sh[tid + s]);
    d_local_sync();
  }
  if (tid == 0) {
    sh[0].mass = 0.0f;
    partials[row * nblks + 0] = sh[0];
  }
}

__global__ void __launch_bounds__(256)
k_draft_rank_mass(const float* __restrict__ logits,
                  DraftRankPartial* __restrict__ partials,
                  int nblks, int vocab, float beta) {
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const float best = partials[row * nblks + 0].m1;
  if (!isfinite(best)) return;
  const float cutoff = best - 6.0f;  // Crucible gather.margin = -6.0!
  const int chunk = (vocab + nblks - 1) / nblks;
  const int beg = blk * chunk;
  const int end = min(vocab, beg + chunk);
  const float* src = logits + static_cast<size_t>(row) * vocab;

  float sum = 0.0f;
  for (int i = beg + tid; i < end; i += 256) {
    float v = src[i];
    if (v >= cutoff) sum += __expf(beta * (v - best));
  }
  // Wave32 + block reduction
  sum = warp_reduce_sum32(sum);
  __shared__ float wsum[8];
  if ((tid & 31) == 0) wsum[tid >> 5] = sum;
  d_local_sync();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += wsum[w];
    atomicAdd(&partials[row * nblks + 0].mass, tot);
  }
}

__global__ void __launch_bounds__(32)
k_draft_rank_finalize(const DraftRankPartial* __restrict__ partials,
                      DraftPair* __restrict__ out_pairs,
                      const int32_t* __restrict__ id_map,
                      int nblks, float beta) {
  const int row = static_cast<int>(blockIdx.x);
  if (threadIdx.x != 0) return;
  const DraftRankPartial& r = partials[row * nblks + 0];
  DraftPair dp{};
  if (r.id1 >= 0 && r.mass > 0.0f && isfinite(r.m1)) {
    dp.first = (id_map != nullptr) ? id_map[r.id1] : r.id1;
    int32_t raw2 = (r.id2 >= 0 && r.m2 >= r.m1 - 6.0f) ? r.id2 : -1;
    dp.second = (raw2 >= 0) ? ((id_map != nullptr) ? id_map[raw2] : raw2) : -1;
    if (dp.second == dp.first) dp.second = -1;
    dp.primary = 1.0f / r.mass;
    dp.alternate = (dp.second >= 0) ? (__expf(beta * (r.m2 - r.m1)) / r.mass) : 0.0f;
  }
  out_pairs[row] = dp;
}

void LaunchDraftRankTop2(const float* logits, void* tmp_partials_dev, DraftPair* out_pairs_dev,
                         int n_rows, int vocab, float beta, hipStream_t stream,
                         const int32_t* id_map) {
  constexpr int kBlks = 64;
  auto* partials = static_cast<DraftRankPartial*>(tmp_partials_dev);
  hipLaunchKernelGGL(k_draft_rank_top2_s1, dim3(kBlks, n_rows), dim3(256), 0, stream,
                     logits, partials, vocab);
  hipLaunchKernelGGL(k_draft_rank_top2_s2, dim3(n_rows), dim3(64), 0, stream,
                     partials, kBlks);
  hipLaunchKernelGGL(k_draft_rank_mass, dim3(kBlks, n_rows), dim3(256), 0, stream,
                     logits, partials, kBlks, vocab, beta);
  hipLaunchKernelGGL(k_draft_rank_finalize, dim3(n_rows), dim3(32), 0, stream,
                     partials, out_pairs_dev, id_map, kBlks, beta);
}

void LaunchLmHeadCauchyScreen(const PlanarQ8& exact_q8, const PlanarIq4Nl& coarse_q4,
                              const PlanarActQ8& X, const HeadScreenScratch& sc,
                              float* out_logits, int M, int N, int K,
                              double margin, hipStream_t stream, bool pick,
                              const HeadRowMargins* row_margins) {
  LaunchLinearPlanarIq4(coarse_q4, X, sc.rough, M, N, K, stream, false, 16.0f);
  hipLaunchKernelGGL(k_head_screen_seed, dim3(HeadScreenScratch::kSeeds / 4, N), dim3(128), 0, stream,
                     exact_q8.w, exact_q8.sc, exact_q8.stride,
                     X.i8, X.sc, sc.rough, sc.peaks, M, K);
  hipLaunchKernelGGL(k_head_screen_prepare, dim3(N), dim3(32), 0, stream,
                     X.i8, X.sc, sc.peaks, sc.cutoff, pick ? sc.picks : nullptr, K);
  if (pick) {
    HeadRowMargins rm{};
    for (int r = 0; r < HeadRowMargins::kRows; ++r) rm.m[r] = row_margins ? row_margins->m[r] : margin;
    hipLaunchKernelGGL(k_head_screen_rescore_pick, dim3((M + 127) / 128, N), dim3(128), 0, stream,
                       exact_q8.w, exact_q8.sc, exact_q8.stride,
                       X.i8, X.sc, sc.rough, sc.radius, sc.cutoff, out_logits,
                       sc.picks, reinterpret_cast<HeadPick*>(sc.picks + HeadScreenScratch::kPickHead),
                       M, K, HeadScreenScratch::kPickCap, rm);
    return;
  }
  hipLaunchKernelGGL(k_head_screen_rescore, dim3((M + 127) / 128, N), dim3(128), 0, stream,
                     exact_q8.w, exact_q8.sc, exact_q8.stride,
                     X.i8, X.sc, sc.rough, sc.radius, sc.cutoff,
                     out_logits, M, K, margin);
}

// ---------- Native BF16 WMMA TileProduct<128|256> Dense Prefill GEMM ----------
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
// Panel layout: strips of 128 rows x K cols; within each strip, K/8 chunks of 8 BF16s stored as
// uint4[strip * (K/8) * 128 + (k/8) * 128 + r_in_strip].

__device__ __forceinline__ uint32_t d_pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(d_f32_to_bf16(a)) | (static_cast<uint32_t>(d_f32_to_bf16(b)) << 16);
}

// Coalesced FP32 [M, K] -> BF16 panel [pad128(M) * K] (8 KiB LDS transpose, 4 WG/CU)
__global__ void __launch_bounds__(256)
k_pack_f32_to_bf16_panel(const float* __restrict__ X,
                         uint16_t* __restrict__ dst_panel,
                         int M, int K) {
  __shared__ uint4 sh[4][128];
  const int k_blk = static_cast<int>(blockIdx.x);   // 0 .. K/32 - 1
  const int strip = static_cast<int>(blockIdx.y);   // 0 .. pad128(M)/128 - 1
  const int t     = threadIdx.x;                    // 0..255
  const int r_in  = t >> 2;                         // 0..63
  const int c_chk = t & 3;                          // 0..3 (each chunk = 8 floats)
  const int k0    = k_blk * 32 + c_chk * 8;

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    int r_loc = pass * 64 + r_in;
    int r_abs = strip * 128 + r_loc;
    uint4 out_u4 = {0u, 0u, 0u, 0u};
    if (r_abs < M) {
      const float* xp = X + static_cast<size_t>(r_abs) * K + k0;
      float4 f0 = *reinterpret_cast<const float4*>(xp);
      float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
      out_u4.x = d_pack_bf16x2(f0.x, f0.y);
      out_u4.y = d_pack_bf16x2(f0.z, f0.w);
      out_u4.z = d_pack_bf16x2(f1.x, f1.y);
      out_u4.w = d_pack_bf16x2(f1.z, f1.w);
    }
    sh[c_chk][r_loc] = out_u4;
  }
  d_local_sync();

  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_panel) +
                  (static_cast<size_t>(strip) * (K >> 3) + (k_blk << 2)) * 128;
  const int plane0 = t >> 7;        // 0..1
  const int r_out  = t & 127;       // 0..127
  dst_u4[plane0 * 128 + r_out]       = sh[plane0][r_out];
  dst_u4[(plane0 + 2) * 128 + r_out] = sh[plane0 + 2][r_out];
}

// Expand PlanarQ8 [N, K] once -> BF16 panel [N * K] (8 KiB LDS transpose, 4 WG/CU)
__global__ void __launch_bounds__(256)
k_expand_planar_q8_to_bf16_panel(const int8_t* __restrict__ W,
                                 const uint16_t* __restrict__ Wsc,
                                 int stride,
                                 uint16_t* __restrict__ dst_panel,
                                 int N, int K) {
  (void)N;
  __shared__ uint4 sh[4][128];
  const int k_blk = static_cast<int>(blockIdx.x);   // 0 .. K/32 - 1
  const int strip = static_cast<int>(blockIdx.y);   // 0 .. N/128 - 1
  const int nb    = K >> 5;
  const int t     = threadIdx.x;                    // 0..255
  const int r_loc = t >> 1;                         // 0..127
  const int half  = t & 1;                          // 0..1 (16 int8s = 1 uint4)
  const int r_abs = strip * 128 + r_loc;

  const int8_t* wp = W + static_cast<size_t>(r_abs) * stride + k_blk * 32 + half * 16;
  const uint4 raw = *reinterpret_cast<const uint4*>(wp);
  const float wd = d_bf16_to_f32(
      Wsc[(static_cast<size_t>(r_abs >> 5) * nb + k_blk) * 32 + d_slot_of(r_abs & 31)]);

  const int8_t* qb = reinterpret_cast<const int8_t*>(&raw);
  uint4 v0, v1;
  v0.x = d_pack_bf16x2(static_cast<float>(qb[0])  * wd, static_cast<float>(qb[1])  * wd);
  v0.y = d_pack_bf16x2(static_cast<float>(qb[2])  * wd, static_cast<float>(qb[3])  * wd);
  v0.z = d_pack_bf16x2(static_cast<float>(qb[4])  * wd, static_cast<float>(qb[5])  * wd);
  v0.w = d_pack_bf16x2(static_cast<float>(qb[6])  * wd, static_cast<float>(qb[7])  * wd);
  v1.x = d_pack_bf16x2(static_cast<float>(qb[8])  * wd, static_cast<float>(qb[9])  * wd);
  v1.y = d_pack_bf16x2(static_cast<float>(qb[10]) * wd, static_cast<float>(qb[11]) * wd);
  v1.z = d_pack_bf16x2(static_cast<float>(qb[12]) * wd, static_cast<float>(qb[13]) * wd);
  v1.w = d_pack_bf16x2(static_cast<float>(qb[14]) * wd, static_cast<float>(qb[15]) * wd);
  sh[half * 2 + 0][r_loc] = v0;
  sh[half * 2 + 1][r_loc] = v1;
  d_local_sync();

  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_panel) +
                  (static_cast<size_t>(strip) * (K >> 3) + (k_blk << 2)) * 128;
  const int plane0 = t >> 7;
  const int r_out  = t & 127;
  dst_u4[plane0 * 128 + r_out]       = sh[plane0][r_out];
  dst_u4[(plane0 + 2) * 128 + r_out] = sh[plane0 + 2][r_out];
}

// Pure Native BF16 WMMA TileProduct<ROWS=128|256, GROUP=1|2|4, ACT, OUT_MODE>
// OUT_MODE: 0 = row-major FP32, 1 = BF16 panel (ROWS=128), 2 = row-major compact BF16.
// 16 KiB LDS (ROWS=128, 4 WG/CU) or 24 KiB LDS (ROWS=256, 2 WG/CU), 0 in-loop VALU rescale!
template <int ROWS, int GROUP, bool ACT, int OUT_MODE>
__global__ void __launch_bounds__(ROWS)
k_gemm_bf16_tile_product(const uint16_t* __restrict__ X_panel,
                         const uint16_t* __restrict__ W_panel,
                         void* __restrict__ out_ptr,
                         int M, int N, int K, float relu_clamp) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  static_assert(ROWS == 128 || ROWS == 256);
  constexpr int kStripsA = ROWS / 128;  // 1 or 2
  constexpr int kLoadsB  = 512 / ROWS;  // 4 or 2
  __shared__ uint4 a[kStripsA][4][128];
  __shared__ uint4 b[4][128];

  const int n_tiles = N >> 7;
  const int tile    = static_cast<int>(blockIdx.x) / GROUP;
  const int cx      = tile % n_tiles;
  const int ry      = (tile / n_tiles) * GROUP + (static_cast<int>(blockIdx.x) % GROUP);

  const int t    = threadIdx.x;
  const int lane = t & 31;
  const int r0   = (t >> 6) * 64;                      // 0, 64 (, 128, 192)
  const int c0   = ((t >> 5) & 1) * 64 + (lane & 15);  // 0..15 or 64..79

  const uint32_t strip_bytes = static_cast<uint32_t>(128 * K * 2);
  const auto x0 = d_buf_rsrc(X_panel + static_cast<size_t>(ry * kStripsA) * 128 * K, strip_bytes);
  const auto x1 = d_buf_rsrc(X_panel + static_cast<size_t>(ry * kStripsA + (kStripsA - 1)) * 128 * K, strip_bytes);
  const auto wt = d_buf_rsrc(W_panel + static_cast<size_t>(cx) * 128 * K, strip_bytes);

  uint4 ra[4];
  uint4 rb[kLoadsB];
  auto prefetch = [&](int j) {
    const uint32_t base = static_cast<uint32_t>(j * 512);
    if constexpr (ROWS == 128) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        auto rx = __builtin_amdgcn_raw_buffer_load_b128(x0, (base + static_cast<uint32_t>(i * 128 + t)) * 16u, 0, 0);
        ra[i] = __builtin_bit_cast(uint4, rx);
        auto rw = __builtin_amdgcn_raw_buffer_load_b128(wt, (base + static_cast<uint32_t>(i * 128 + t)) * 16u, 0, 0);
        rb[i] = __builtin_bit_cast(uint4, rw);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        auto rx0 = __builtin_amdgcn_raw_buffer_load_b128(x0, (base + static_cast<uint32_t>(i * 256 + t)) * 16u, 0, 0);
        ra[i] = __builtin_bit_cast(uint4, rx0);
        auto rx1 = __builtin_amdgcn_raw_buffer_load_b128(x1, (base + static_cast<uint32_t>(i * 256 + t)) * 16u, 0, 0);
        ra[i + 2] = __builtin_bit_cast(uint4, rx1);
        auto rw = __builtin_amdgcn_raw_buffer_load_b128(wt, (base + static_cast<uint32_t>(i * 256 + t)) * 16u, 0, 0);
        rb[i] = __builtin_bit_cast(uint4, rw);
      }
    }
  };

  F32x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int h = 0; h < 4; ++h)
      acc[i][h] = F32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  prefetch(0);
  const int k_iters = K >> 5;
#pragma unroll 1
  for (int j = 0; j < k_iters; ++j) {
    if (j) d_local_sync();
    if constexpr (ROWS == 128) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[0][i][t] = ra[i];
        b[i][t]    = rb[i];
      }
    } else {
      const int hi = t >> 7;
      const int rl = t & 127;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        a[0][i * 2 + hi][rl] = ra[i];
        a[1][i * 2 + hi][rl] = ra[i + 2];
        b[i * 2 + hi][rl]    = rb[i];
      }
    }
    prefetch(j + 1);
    d_local_sync();

    const int a_strip = r0 >> 7;
    const int a_base  = (r0 & 127) + (lane & 15);
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int half = lane >> 4;
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      bf16x8_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = __builtin_bit_cast(bf16x8_t, b[p + half][c0 + 16 * h]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        bf16x8_t aa = __builtin_bit_cast(bf16x8_t, a[a_strip][p + half][a_base + 16 * i]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb[h], acc[i][h]);
        }
      }
    }
#else
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      Bf16x16 bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = d_join_bf16(b[p][c0 + 16 * h], b[p + 1][c0 + 16 * h]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        Bf16x16 aa = d_join_bf16(a[a_strip][p][a_base + 16 * i], a[a_strip][p + 1][a_base + 16 * i]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
        }
      }
    }
#endif
  }

  if constexpr (OUT_MODE == 1) {
    static_assert(ROWS == 128);
    uint16_t* out_u16 = static_cast<uint16_t*>(out_ptr);
    const size_t strip_off = static_cast<size_t>(ry) * (N >> 3) * 128;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r_loc = r0 + 16 * (i >> 3) + d_wmma_row(i & 7, lane >> 4);
      const int r_abs = ry * 128 + r_loc;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col = cx * 128 + c0 + h * 16;
        float v = acc[i >> 3][h][i & 7];
        if constexpr (ACT) v = d_relu_tanh_sqr(v, relu_clamp);
        const uint16_t bv = (r_abs < M) ? d_f32_to_bf16(v) : 0u;
        out_u16[(strip_off + static_cast<size_t>(col >> 3) * 128 + r_loc) * 8 + (col & 7)] = bv;
      }
    }
  } else if constexpr (OUT_MODE == 2) {
    uint16_t* out_u16 = static_cast<uint16_t*>(out_ptr);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r_abs = ry * ROWS + r0 + 16 * (i >> 3) + d_wmma_row(i & 7, lane >> 4);
      if (r_abs >= M) continue;
      uint16_t* row_dst = out_u16 + static_cast<size_t>(r_abs) * N + cx * 128 + c0;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float v = acc[i >> 3][h][i & 7];
        if constexpr (ACT) v = d_relu_tanh_sqr(v, relu_clamp);
        row_dst[h * 16] = d_f32_to_bf16(v);
      }
    }
  } else {
    float* out_f32 = static_cast<float*>(out_ptr);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r_abs = ry * ROWS + r0 + 16 * (i >> 3) + d_wmma_row(i & 7, lane >> 4);
      if (r_abs >= M) continue;
      float* row_dst = out_f32 + static_cast<size_t>(r_abs) * N + cx * 128 + c0;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float v = acc[i >> 3][h][i & 7];
        if constexpr (ACT) v = d_relu_tanh_sqr(v, relu_clamp);
        row_dst[h * 16] = v;
      }
    }
  }
#endif
}

void LaunchPackF32ToBf16Panel(const float* x_f32, uint16_t* dst_panel,
                              int n_tokens, int K, hipStream_t stream) {
  dim3 grid(K / 32, (n_tokens + 127) / 128);
  hipLaunchKernelGGL(k_pack_f32_to_bf16_panel, grid, dim3(256), 0, stream,
                     x_f32, dst_panel, n_tokens, K);
}

void LaunchExpandPlanarQ8ToBf16Panel(const PlanarQ8& W, uint16_t* dst_panel,
                                     int M, int K, hipStream_t stream) {
  dim3 grid(K / 32, M / 128);
  hipLaunchKernelGGL(k_expand_planar_q8_to_bf16_panel, grid, dim3(256), 0, stream,
                     W.w, W.sc, W.stride, dst_panel, M, K);
}

void LaunchGemmBf16TileProduct(const uint16_t* x_panel, const uint16_t* w_panel,
                               float* out_f32, int n_tokens, int M, int K,
                               bool apply_act, float relu_clamp, hipStream_t stream) {
  const int m_pad = (n_tokens + 127) & ~127;
  const int n_tiles = M / 128;
  if (!apply_act && n_tokens >= 512 && (n_tokens % 512) == 0) {
    dim3 grid(n_tiles * (n_tokens / 256));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<256, 2, false, 0>), grid, dim3(256), 0, stream,
                       x_panel, w_panel, out_f32, n_tokens, M, K, relu_clamp);
  } else if (!apply_act && (m_pad % 512) == 0) {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 4, false, 0>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_f32, n_tokens, M, K, relu_clamp);
  } else if (!apply_act) {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 1, false, 0>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_f32, n_tokens, M, K, relu_clamp);
  } else {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 1, true, 0>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_f32, n_tokens, M, K, relu_clamp);
  }
}

void LaunchGemmBf16TileProductPanelOut(const uint16_t* x_panel, const uint16_t* w_panel,
                                       uint16_t* out_panel, int n_tokens, int M, int K,
                                       float relu_clamp, hipStream_t stream) {
  const int m_pad = (n_tokens + 127) & ~127;
  const int n_tiles = M / 128;
  if ((m_pad % 512) == 0) {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 4, true, 1>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_panel, n_tokens, M, K, relu_clamp);
  } else {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 1, true, 1>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_panel, n_tokens, M, K, relu_clamp);
  }
}

void LaunchGemmBf16TileProductCompactOut(const uint16_t* x_panel, const uint16_t* w_panel,
                                         uint16_t* out_bf16, int n_tokens, int M, int K,
                                         hipStream_t stream) {
  const int m_pad = (n_tokens + 127) & ~127;
  const int n_tiles = M / 128;
  if (n_tokens >= 512 && (n_tokens % 512) == 0) {
    dim3 grid(n_tiles * (n_tokens / 256));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<256, 2, false, 2>), grid, dim3(256), 0, stream,
                       x_panel, w_panel, out_bf16, n_tokens, M, K, 16.0f);
  } else if ((m_pad % 512) == 0) {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 4, false, 2>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_bf16, n_tokens, M, K, 16.0f);
  } else {
    dim3 grid(n_tiles * (m_pad / 128));
    hipLaunchKernelGGL((k_gemm_bf16_tile_product<128, 1, false, 2>), grid, dim3(128), 0, stream,
                       x_panel, w_panel, out_bf16, n_tokens, M, K, 16.0f);
  }
}

void LaunchDraftHeadPrefixBands(const PlanarIq4Nl& draft_q4, const PlanarActQ8& X,
                                const float* prior_logits, float* out_logits,
                                int M, int K, int prefix, hipStream_t stream, int n_tokens) {
  if (prior_logits == nullptr || prefix <= 0 || prefix >= M || ((M - prefix) & 127) != 0 ||
      (n_tokens != 1 && n_tokens != 2)) {
    LaunchLinearPlanarIq4(draft_q4, X, out_logits, M, n_tokens, K, stream, false, 16.0f);
    return;
  }
  if (n_tokens == 2) {
    hipLaunchKernelGGL((k_draft_head_prefix_iq4<2>), dim3((prefix + 3) / 4), dim3(128), 0, stream,
                       draft_q4.w, draft_q4.sc, draft_q4.stride,
                       X.i8, X.sc, out_logits, prefix, M, K);
    hipLaunchKernelGGL((k_draft_head_bands_iq4<2>), dim3((M - prefix) / 128), dim3(128), 0, stream,
                       draft_q4.w, draft_q4.sc, draft_q4.stride,
                       X.i8, X.sc, prior_logits, out_logits, prefix, M, K);
  } else {
    hipLaunchKernelGGL((k_draft_head_prefix_iq4<1>), dim3((prefix + 3) / 4), dim3(128), 0, stream,
                       draft_q4.w, draft_q4.sc, draft_q4.stride,
                       X.i8, X.sc, out_logits, prefix, M, K);
    hipLaunchKernelGGL((k_draft_head_bands_iq4<1>), dim3((M - prefix) / 128), dim3(128), 0, stream,
                       draft_q4.w, draft_q4.sc, draft_q4.stride,
                       X.i8, X.sc, prior_logits, out_logits, prefix, M, K);
  }
}

// ==================== Dual-GPU Split (R9700 + iGPU) Coherent Zero-Copy Handoff ====================

__device__ __forceinline__ uint64_t d_gpu_realtime() {
  return static_cast<uint64_t>(wall_clock64());
}

__global__ void __launch_bounds__(256)
k_split_send_moe_in(const int8_t* __restrict__ lat_i8,
                    const float* __restrict__ lat_sc,
                    const int32_t* __restrict__ exp_ids,
                    const float* __restrict__ exp_w,
                    SplitMoeSlot* __restrict__ dst,
                    uint64_t* __restrict__ r2i_flag,
                    uint64_t seq,
                    int n_tokens, int k_used, int lat_dim,
                    SplitProfRec* __restrict__ prof) {
  int tid = threadIdx.x;
  uint64_t t0 = 0;
  if (prof && tid == 0) t0 = d_gpu_realtime();

  int n_i8_u4 = (n_tokens * lat_dim) >> 4;
  const uint4* src_i8 = reinterpret_cast<const uint4*>(lat_i8);
  uint4*       dst_i8 = reinterpret_cast<uint4*>(dst->lat_i8);
  for (int i = tid; i < n_i8_u4; i += 256) dst_i8[i] = src_i8[i];

  int n_sc = n_tokens * (lat_dim >> 5);
  for (int i = tid; i < n_sc; i += 256) dst->lat_sc[i] = lat_sc[i];

  int n_rk = n_tokens * k_used;
  for (int i = tid; i < n_rk; i += 256) {
    dst->exp_ids[i] = exp_ids[i];
    dst->exp_w[i]   = exp_w[i];
  }
  // Drain system-scope stores in ALL waves before workgroup barrier + Wave 0 flag release.
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    __hip_atomic_store(r2i_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (prof) {
      prof->r_send_beg = t0;
      prof->r_send_end = d_gpu_realtime();
    }
  }
}

__global__ void __launch_bounds__(32)
k_split_wait_flag(uint64_t* __restrict__ flag_ptr, uint64_t seq,
                  SplitProfRec* __restrict__ prof, uint64_t* __restrict__ err_flag) {
  if (threadIdx.x == 0) {
    uint64_t t0 = d_gpu_realtime();
    uint32_t iters = 0;
    while (__hip_atomic_load(flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
      if (iters < 8) {
        __builtin_amdgcn_s_sleep(2);
      } else if (iters < 256) {
        __builtin_amdgcn_s_sleep(16);
      } else {
        __builtin_amdgcn_s_sleep(127);
        if ((iters & 63u) == 0u) {
          if (err_flag && __hip_atomic_load(err_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0ULL) {
            break;
          }
          if ((d_gpu_realtime() - t0) > 500000000ULL) {  // 5s watchdog
            if (err_flag) {
              __hip_atomic_store(err_flag, seq ? seq : 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
          }
        }
      }
      ++iters;
    }
    if (prof) {
      prof->i_wait_beg = t0;
      prof->i_wait_end = d_gpu_realtime();
    }
  }
}

__global__ void __launch_bounds__(32)
k_split_signal_flag(uint64_t* __restrict__ flag_ptr, uint64_t seq, SplitProfRec* __restrict__ prof) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    __hip_atomic_store(flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (prof) {
      prof->i_sig_end = d_gpu_realtime();
    }
  }
}

__global__ void __launch_bounds__(256)
k_split_wait_recv_f32(const SplitMoeSlot* __restrict__ src,
                      float* __restrict__ dst_lat_f32,
                      uint64_t* __restrict__ i2r_flag,
                      uint64_t seq,
                      int n_floats,
                      SplitProfRec* __restrict__ prof,
                      uint64_t* __restrict__ err_flag) {
  int tid = threadIdx.x;
  uint64_t t0 = 0, t1 = 0;
  if (tid == 0) {
    t0 = d_gpu_realtime();
    uint32_t iters = 0;
    while (__hip_atomic_load(i2r_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
      if (iters < 8) {
        __builtin_amdgcn_s_sleep(2);
      } else {
        __builtin_amdgcn_s_sleep(16);
        if ((iters & 255u) == 0u) {
          if (iters >= 1024u && err_flag &&
              __hip_atomic_load(err_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0ULL) {
            break;
          }
          if ((d_gpu_realtime() - t0) > 500000000ULL) {  // 5s watchdog
            if (err_flag) {
              __hip_atomic_store(err_flag, seq ? seq : 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
          }
        }
      }
      ++iters;
    }
    if (prof) t1 = d_gpu_realtime();
  }
  __syncthreads();
  // Acquire system-scope visibility in ALL waves before reading reused coherent slot!
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  int n_f4 = n_floats >> 2;
  const float4* s4 = reinterpret_cast<const float4*>(src->lat_out);
  float4*       d4 = reinterpret_cast<float4*>(dst_lat_f32);
  for (int i = tid; i < n_f4; i += 256) d4[i] = s4[i];
  if (prof) {
    __syncthreads();
    if (tid == 0) {
      prof->r_wait_beg = t0;
      prof->r_wait_end = t1;
      prof->r_recv_end = d_gpu_realtime();
    }
  }
}

void LaunchSplitSendMoeInput(const PlanarActQ8& lat_pq8,
                             const int32_t* exp_ids, const float* exp_w,
                             SplitMoeSlot* slot_dst, uint64_t* r2i_flag, uint64_t seq,
                             int n_tokens, int k_used, int lat_dim,
                             SplitProfRec* prof_rec, hipStream_t stream) {
  hipLaunchKernelGGL(k_split_send_moe_in, dim3(1), dim3(256), 0, stream,
                     lat_pq8.i8, lat_pq8.sc, exp_ids, exp_w, slot_dst, r2i_flag, seq,
                     n_tokens, k_used, lat_dim, prof_rec);
}

void LaunchSplitWaitFlag(uint64_t* flag_ptr, uint64_t seq,
                         SplitProfRec* prof_rec, hipStream_t stream,
                         uint64_t* err_flag) {
  hipLaunchKernelGGL(k_split_wait_flag, dim3(1), dim3(32), 0, stream, flag_ptr, seq, prof_rec, err_flag);
}

void LaunchSplitSignalFlag(uint64_t* flag_ptr, uint64_t seq,
                           SplitProfRec* prof_rec, hipStream_t stream) {
  hipLaunchKernelGGL(k_split_signal_flag, dim3(1), dim3(32), 0, stream, flag_ptr, seq, prof_rec);
}

void LaunchSplitWaitRecvF32(const SplitMoeSlot* slot_src, float* dst_lat_f32,
                            uint64_t* i2r_flag, uint64_t seq,
                            int n_floats, SplitProfRec* prof_rec, hipStream_t stream,
                            uint64_t* err_flag) {
  hipLaunchKernelGGL(k_split_wait_recv_f32, dim3(1), dim3(256), 0, stream,
                     slot_src, dst_lat_f32, i2r_flag, seq, n_floats, prof_rec, err_flag);
}

__global__ void __launch_bounds__(256)
k_record_route_counts(const int32_t* __restrict__ exp_ids, uint32_t* __restrict__ counts, int n_pairs) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n_pairs) {
    int e = exp_ids[i];
    if (e >= 0 && e < 512) atomicAdd(&counts[e], 1u);
  }
}

void LaunchRecordRouteCounts(const int32_t* exp_ids, uint32_t* counts, int n_pairs, hipStream_t stream) {
  if (n_pairs <= 0 || !counts) return;
  hipLaunchKernelGGL(k_record_route_counts, dim3((n_pairs + 255) / 256), dim3(256), 0, stream,
                     exp_ids, counts, n_pairs);
}

// Parallel 32-lane O(1)-hash LDS hot-expert partitioner on R9700 (n_tokens <= 8, n_pairs <= 80).
// Eliminates O(U^2) scan and serial global loads (~130 us -> ~4 us!).
// Uses suffix-biased tie-breaking (u_cnt DESC, u_min_s DESC) to preserve contiguous iGPU left-prefixes
// for 0-ULP exact prefix pre-reduction, and hardware-fitted greedy search minimizing total layer time.
__global__ void __launch_bounds__(32)
k_split_partition_routes(const int32_t* __restrict__ exp_ids,
                         const int16_t* __restrict__ hot_map,
                         int32_t* __restrict__ r_tile_exp,
                         int32_t* __restrict__ r_tile_cnt,
                         int32_t* __restrict__ r_sorted_tok,
                         int32_t* __restrict__ r_total_tiles,
                         uint8_t* __restrict__ pair_on_r9700,
                         int32_t* __restrict__ igpu_exp_ids,
                         int n_tokens, int k_used, int n_experts,
                         int dynamic_lb, int exact_reduce,
                         float t_dense_us, float t_r9700_exp_us,
                         float t_igpu_exp_us, float usb4_rtt_us,
                         SplitProfRec* __restrict__ prof) {
  __shared__ int8_t  sh_e2u[512];
  __shared__ int16_t sh_in_exp[80];
  __shared__ int16_t sh_in_cidx[80];
  __shared__ int8_t  sh_u_cnt[80];
  __shared__ int16_t sh_u_cidx[80];
  __shared__ int8_t  sh_u_min_s[80];
  __shared__ int8_t  sh_u_slots[80][8];
  __shared__ int8_t  sh_hot_u[80];
  __shared__ uint8_t sh_pair_r[80];
  __shared__ int     sh_k_r9700;

  const int lane = threadIdx.x;
  const int n_pairs = n_tokens * k_used;

  // 1) Parallel clear O(1) hash map + parallel coalesced load of exp_ids & hot_map!
  for (int e = lane; e < 512; e += 32) sh_e2u[e] = static_cast<int8_t>(-1);
  for (int p = lane; p < n_pairs; p += 32) {
    int e = exp_ids[p];
    sh_in_exp[p] = static_cast<int16_t>(e);
    sh_in_cidx[p] = (e >= 0 && e < n_experts && hot_map) ? hot_map[e] : static_cast<int16_t>(-1);
    sh_pair_r[p] = 0;
  }
  __syncthreads();

  if (lane == 0) {
    int U = 0;
    int U_hot = 0;
    for (int p = 0; p < n_pairs; ++p) {
      int e = static_cast<int>(sh_in_exp[p]);
      int s = p - (p / k_used) * k_used;
      int u = (e >= 0 && e < 512) ? static_cast<int>(sh_e2u[e]) : -1;
      if (u < 0) {
        u = U++;
        if (e >= 0 && e < 512) sh_e2u[e] = static_cast<int8_t>(u);
        sh_u_cnt[u] = 0;
        sh_u_min_s[u] = static_cast<int8_t>(s);
        int16_t ci = sh_in_cidx[p];
        sh_u_cidx[u] = ci;
        if (ci >= 0) sh_hot_u[U_hot++] = static_cast<int8_t>(u);
      } else if (s < static_cast<int>(sh_u_min_s[u])) {
        sh_u_min_s[u] = static_cast<int8_t>(s);
      }
      int c = static_cast<int>(sh_u_cnt[u]);
      if (c < 8) {
        sh_u_slots[u][c] = static_cast<int8_t>(p);
        sh_u_cnt[u] = static_cast<int8_t>(c + 1);
      }
    }

    // Sort hot candidates by (u_cnt DESC, u_min_s DESC) in LDS (~200 cycles!)
    for (int i = 1; i < U_hot; ++i) {
      int8_t key = sh_hot_u[i];
      int kc = static_cast<int>(sh_u_cnt[key]);
      int kms = static_cast<int>(sh_u_min_s[key]);
      int j = i - 1;
      while (j >= 0) {
        int8_t prev = sh_hot_u[j];
        int pc = static_cast<int>(sh_u_cnt[prev]);
        int pms = static_cast<int>(sh_u_min_s[prev]);
        if (pc < kc || (pc == kc && pms < kms)) {
          sh_hot_u[j + 1] = prev;
          --j;
        } else {
          break;
        }
      }
      sh_hot_u[j + 1] = key;
    }

    int k_r9700 = 0;
    if (n_tokens >= 2 && U_hot > 0) {
      if (!dynamic_lb) {
        k_r9700 = U_hot;
      } else {
        float best_t = 1e30f;
        int best_k = 0;
        int cum_r_pairs = 0;
        for (int k = 0; k <= U_hot; ++k) {
          if (k > 0) cum_r_pairs += static_cast<int>(sh_u_cnt[sh_hot_u[k - 1]]);
          float t_r = t_dense_us + (k > 0 ? (10.0f + t_r9700_exp_us * static_cast<float>(k)) : 0.0f);
          float t_i = (k == U) ? 0.0f : (usb4_rtt_us + 82.8f + t_igpu_exp_us * static_cast<float>(U - k));
          float t_i2r = exact_reduce
              ? (7.0f + 1.92f * static_cast<float>(n_pairs - cum_r_pairs) * 0.55f)
              : (7.0f + 1.92f * static_cast<float>(n_tokens));
          float tot = fmaxf(t_r, t_i) + t_i2r;
          if (tot < best_t) {
            best_t = tot;
            best_k = k;
          }
        }
        k_r9700 = best_k;
      }
    }

    for (int g = 0; g < k_r9700; ++g) {
      int u = static_cast<int>(sh_hot_u[g]);
      int cnt = static_cast<int>(sh_u_cnt[u]);
      for (int c = 0; c < cnt; ++c) {
        sh_pair_r[static_cast<int>(sh_u_slots[u][c])] = 1;
      }
    }
    sh_k_r9700 = k_r9700;
    r_total_tiles[0] = k_r9700;
    if (prof) {
      prof->r9700_exps = static_cast<uint32_t>(k_r9700);
      prof->igpu_exps  = static_cast<uint32_t>(U - k_r9700);
    }
  }
  __syncthreads();

  // 2) Parallel coalesced global stores of pair_on_r9700, igpu_exp_ids, and r_tile_*!
  for (int p = lane; p < n_pairs; p += 32) {
    uint8_t on_r = sh_pair_r[p];
    pair_on_r9700[p] = on_r;
    igpu_exp_ids[p] = on_r ? -1 : static_cast<int32_t>(sh_in_exp[p]);
  }
  const int k_r = sh_k_r9700;
  for (int g = lane; g < k_r; g += 32) {
    int u = static_cast<int>(sh_hot_u[g]);
    int cnt = static_cast<int>(sh_u_cnt[u]);
    r_tile_exp[g] = static_cast<int32_t>(sh_u_cidx[u]);
    r_tile_cnt[g] = cnt;
    for (int c = 0; c < cnt; ++c) {
      r_sorted_tok[g * 8 + c] = static_cast<int32_t>(sh_u_slots[u][c]);
    }
  }
}

void LaunchSplitPartitionRoutes(const int32_t* exp_ids, const int16_t* hot_map,
                                const MoeGroupedScratch& r9700_sc,
                                uint8_t* pair_on_r9700, int32_t* igpu_exp_ids,
                                int n_tokens, int k_used, int n_experts,
                                bool dynamic_lb, bool exact_reduce,
                                float t_dense_us, float t_r9700_exp_us,
                                float t_igpu_exp_us, float usb4_rtt_us,
                                SplitProfRec* prof_rec, hipStream_t stream) {
  hipLaunchKernelGGL(k_split_partition_routes, dim3(1), dim3(32), 0, stream,
                     exp_ids, hot_map,
                     r9700_sc.tile_exp, r9700_sc.tile_cnt, r9700_sc.sorted_tok, r9700_sc.total_tiles,
                     pair_on_r9700, igpu_exp_ids,
                     n_tokens, k_used, n_experts,
                     dynamic_lb ? 1 : 0, exact_reduce ? 1 : 0,
                     t_dense_us, t_r9700_exp_us, t_igpu_exp_us, usb4_rtt_us,
                     prof_rec);
}

// iGPU 0-ULP left-prefix FMA pre-reduction + contiguous post-prefix pack for EXACT_REDUCE=1.
// Any contiguous prefix s=0..p_t-1 on iGPU collapses into 1 single 3 KB vector in slot_dst->lat_out[tok],
// and post-prefix iGPU vectors s>p_t are packed contiguously into slot_dst->pair_out[tok*k_used + out_k].
__global__ void __launch_bounds__(64)
k_split_igpu_exact_prefix_pack(const float* __restrict__ sorted_lat_out,
                               const int32_t* __restrict__ igpu_exp_ids,
                               const float* __restrict__ exp_w,
                               SplitMoeSlot* __restrict__ slot_dst,
                               int k_used, int lat_dim_f4) {
  const int tok = static_cast<int>(blockIdx.y);
  const int f4i = static_cast<int>(blockIdx.x) * 64 + threadIdx.x;
  if (f4i >= lat_dim_f4) return;
  const int base = tok * k_used;
  const float4* src_f4 = reinterpret_cast<const float4*>(sorted_lat_out);

  int p_t = 0;
  while (p_t < k_used && igpu_exp_ids[base + p_t] >= 0) ++p_t;

  if (p_t > 0) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < p_t; ++s) {
      const int p = base + s;
      const float w = exp_w[p];
      const float4 v = src_f4[static_cast<size_t>(p) * lat_dim_f4 + f4i];
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
      acc.z = fmaf(w, v.z, acc.z);
      acc.w = fmaf(w, v.w, acc.w);
    }
    reinterpret_cast<float4*>(slot_dst->lat_out)[static_cast<size_t>(tok) * lat_dim_f4 + f4i] = acc;
  }

  int out_k = 0;
  float4* dst_pair_f4 = reinterpret_cast<float4*>(slot_dst->pair_out);
  for (int s = p_t + 1; s < k_used; ++s) {
    const int p = base + s;
    if (igpu_exp_ids[p] >= 0) {
      dst_pair_f4[static_cast<size_t>(base + out_k) * lat_dim_f4 + f4i] =
          src_f4[static_cast<size_t>(p) * lat_dim_f4 + f4i];
      ++out_k;
    }
  }
}

void LaunchSplitIgpuExactPrefixPack(const float* sorted_lat_out, const int32_t* igpu_exp_ids,
                                    const float* exp_w, SplitMoeSlot* slot_dst,
                                    int n_tokens, int k_used, int lat_dim, hipStream_t stream) {
  const int lat_dim_f4 = lat_dim >> 2;
  dim3 grid((lat_dim_f4 + 63) / 64, n_tokens);
  hipLaunchKernelGGL(k_split_igpu_exact_prefix_pack, grid, dim3(64), 0, stream,
                     sorted_lat_out, igpu_exp_ids, exp_w, slot_dst, k_used, lat_dim_f4);
}

void LaunchMoePlanarDownGroupedPairOut(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                                       const MoeGroupedScratch& sc, float* pair_out,
                                       int n_tokens, int k_used, int lat_dim, int ff_dim,
                                       hipStream_t stream) {
  if (w_down_exps.col) {
    hipLaunchKernelGGL(k_moe_col_down_grouped, dim3(3, n_tokens * k_used), dim3(256), 0, stream,
                       h.i8, h.sc, w_down_exps.w, w_down_exps.sc, sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles, pair_out);
    return;
  }
  dim3 grid((lat_dim + 7) / 8, n_tokens * k_used);
  hipLaunchKernelGGL(k_moe_planar_down_grouped, grid, dim3(128), 0, stream,
                     h.i8, h.sc, w_down_exps.w, w_down_exps.sc, w_down_exps.stride,
                     sc.tile_exp, sc.tile_cnt, sc.sorted_tok, sc.total_tiles,
                     pair_out, lat_dim, ff_dim);
}

__global__ void __launch_bounds__(256)
k_moe_reduce_slots_masked(const float* __restrict__ slot_out,
                          const float* __restrict__ weights,
                          const int32_t* __restrict__ mask_i32,
                          const uint8_t* __restrict__ mask_u8,
                          float* __restrict__ out_lat,
                          int k_used, int lat_dim) {
  int r = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  int tok = static_cast<int>(blockIdx.y);
  if (r >= lat_dim) return;
  float total = 0.0f;
  int base = tok * k_used;
  for (int s = 0; s < k_used; ++s) {
    int p = base + s;
    bool active = mask_u8 ? (mask_u8[p] != 0) : (mask_i32[p] >= 0);
    if (active) {
      total += weights[p] * slot_out[static_cast<size_t>(p) * lat_dim + r];
    }
  }
  out_lat[static_cast<size_t>(tok) * lat_dim + r] = total;
}

void LaunchMoeReduceSlotsMasked(const float* slot_out, const float* weights,
                                const int32_t* mask_i32, const uint8_t* mask_u8,
                                float* out_lat, int n_tokens, int k_used, int lat_dim,
                                hipStream_t stream) {
  dim3 grid((lat_dim + 255) / 256, n_tokens);
  hipLaunchKernelGGL(k_moe_reduce_slots_masked, grid, dim3(256), 0, stream,
                     slot_out, weights, mask_i32, mask_u8, out_lat, k_used, lat_dim);
}

// 0-ULP exact wait + pipelined multi-WG merge with iGPU left-prefix pre-reduction!
__global__ void __launch_bounds__(64)
k_split_exact_reduce_f4(const SplitMoeSlot* __restrict__ slot_src,
                        const float* __restrict__ r9700_pair_out,
                        const uint8_t* __restrict__ pair_on_r9700,
                        const float* __restrict__ exp_w,
                        float* __restrict__ dst_lat_f32,
                        int k_used, int lat_dim_f4) {
  const int tok = static_cast<int>(blockIdx.y);
  const int f4i = static_cast<int>(blockIdx.x) * 64 + threadIdx.x;
  if (f4i >= lat_dim_f4) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  const int base = tok * k_used;
  const float4* r_src_f4 = reinterpret_cast<const float4*>(r9700_pair_out);
  const float4* i_pair_f4 = reinterpret_cast<const float4*>(slot_src->pair_out);

  int p_t = 0;
  while (p_t < k_used && pair_on_r9700[base + p_t] == 0) ++p_t;

  // Issue all required USB4 + VRAM float4 loads upfront so multiple PCIe reads fly concurrently!
  float4 pref_prefix = (p_t > 0)
      ? reinterpret_cast<const float4*>(slot_src->lat_out)[static_cast<size_t>(tok) * lat_dim_f4 + f4i]
      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  float4 v_reg[10];
  float  w_reg[10];
  int out_k = 0;
  for (int s = p_t; s < k_used; ++s) {
    const int p = base + s;
    w_reg[s] = exp_w[p];
    if (pair_on_r9700[p]) {
      v_reg[s] = r_src_f4[static_cast<size_t>(p) * lat_dim_f4 + f4i];
    } else {
      v_reg[s] = i_pair_f4[static_cast<size_t>(base + out_k) * lat_dim_f4 + f4i];
      ++out_k;
    }
  }

  // Exact left-to-right IEEE-754 FMA chain (0-ULP identical to k_moe_reduce_slots!)
  float4 tot = pref_prefix;
  for (int s = p_t; s < k_used; ++s) {
    const float w = w_reg[s];
    const float4 v = v_reg[s];
    tot.x = fmaf(w, v.x, tot.x);
    tot.y = fmaf(w, v.y, tot.y);
    tot.z = fmaf(w, v.z, tot.z);
    tot.w = fmaf(w, v.w, tot.w);
  }
  reinterpret_cast<float4*>(dst_lat_f32)[static_cast<size_t>(tok) * lat_dim_f4 + f4i] = tot;
}

__global__ void __launch_bounds__(32)
k_split_wait_flag_dense(uint64_t* __restrict__ flag_ptr, uint64_t seq,
                        SplitProfRec* __restrict__ prof, uint64_t* __restrict__ err_flag) {
  if (threadIdx.x == 0) {
    uint64_t t0 = d_gpu_realtime();
    uint32_t iters = 0;
    while (__hip_atomic_load(flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
      if (iters < 8) {
        __builtin_amdgcn_s_sleep(2);
      } else {
        __builtin_amdgcn_s_sleep(16);
        if ((iters & 255u) == 0u) {
          if (iters >= 1024u && err_flag &&
              __hip_atomic_load(err_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0ULL) {
            break;
          }
          if ((d_gpu_realtime() - t0) > 500000000ULL) {
            if (err_flag) {
              __hip_atomic_store(err_flag, seq ? seq : 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
          }
        }
      }
      ++iters;
    }
    if (prof) {
      prof->r_wait_beg = t0;
      prof->r_wait_end = d_gpu_realtime();
    }
  }
}

__global__ void __launch_bounds__(32)
k_split_prof_recv_end(SplitProfRec* __restrict__ prof) {
  if (threadIdx.x == 0 && prof) prof->r_recv_end = d_gpu_realtime();
}

void LaunchSplitWaitRecvExactReduce(const SplitMoeSlot* slot_src, const float* r9700_pair_out,
                                    const uint8_t* pair_on_r9700, const float* exp_w,
                                    float* dst_lat_f32, uint64_t* i2r_flag, uint64_t seq,
                                    int n_tokens, int k_used, int lat_dim,
                                    SplitProfRec* prof_rec, hipStream_t stream,
                                    uint64_t* err_flag) {
  hipLaunchKernelGGL(k_split_wait_flag_dense, dim3(1), dim3(32), 0, stream, i2r_flag, seq, prof_rec, err_flag);
  const int lat_dim_f4 = lat_dim >> 2;
  dim3 grid((lat_dim_f4 + 63) / 64, n_tokens);
  hipLaunchKernelGGL(k_split_exact_reduce_f4, grid, dim3(64), 0, stream,
                     slot_src, r9700_pair_out, pair_on_r9700, exp_w, dst_lat_f32, k_used, lat_dim_f4);
  if (prof_rec) {
    hipLaunchKernelGGL(k_split_prof_recv_end, dim3(1), dim3(32), 0, stream, prof_rec);
  }
}

__global__ void __launch_bounds__(256)
k_split_wait_recv_add_f32(const SplitMoeSlot* __restrict__ src,
                          float* __restrict__ dst_lat_f32,
                          uint64_t* __restrict__ i2r_flag,
                          uint64_t seq,
                          int n_floats,
                          SplitProfRec* __restrict__ prof,
                          uint64_t* __restrict__ err_flag) {
  int tid = threadIdx.x;
  uint64_t t0 = 0, t1 = 0;
  if (tid == 0) {
    t0 = d_gpu_realtime();
    uint32_t iters = 0;
    while (__hip_atomic_load(i2r_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
      if (iters < 8) {
        __builtin_amdgcn_s_sleep(2);
      } else {
        __builtin_amdgcn_s_sleep(16);
        if ((iters & 255u) == 0u) {
          if (iters >= 1024u && err_flag &&
              __hip_atomic_load(err_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0ULL) {
            break;
          }
          if ((d_gpu_realtime() - t0) > 500000000ULL) {
            if (err_flag) {
              __hip_atomic_store(err_flag, seq ? seq : 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
          }
        }
      }
      ++iters;
    }
    if (prof) t1 = d_gpu_realtime();
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  int n_f4 = n_floats >> 2;
  const float4* s4 = reinterpret_cast<const float4*>(src->lat_out);
  float4*       d4 = reinterpret_cast<float4*>(dst_lat_f32);
  for (int i = tid; i < n_f4; i += 256) {
    float4 a = d4[i];
    float4 b = s4[i];
    d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
  if (prof) {
    __syncthreads();
    if (tid == 0) {
      prof->r_wait_beg = t0;
      prof->r_wait_end = t1;
      prof->r_recv_end = d_gpu_realtime();
    }
  }
}

void LaunchSplitWaitRecvAddF32(const SplitMoeSlot* slot_src, float* dst_lat_f32,
                               uint64_t* i2r_flag, uint64_t seq,
                               int n_floats, SplitProfRec* prof_rec, hipStream_t stream,
                               uint64_t* err_flag) {
  hipLaunchKernelGGL(k_split_wait_recv_add_f32, dim3(1), dim3(256), 0, stream,
                     slot_src, dst_lat_f32, i2r_flag, seq, n_floats, prof_rec, err_flag);
}

}  // namespace tobu::nemo
