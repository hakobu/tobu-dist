// tobu (Experiment): siehe loop_hc_kernels.hpp. Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code.
#include "kernels/rocm/loop_hc_kernels.hpp"

#include <cmath>
#include <cstddef>

namespace gufo::models::flash_next_iq::rocm::loop_hc_kernels {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kMaxMultiTargets = 4;
constexpr std::uint32_t kMaxMixRank = 256;

struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

__device__ __forceinline__ float XorLane32(float v, int mask) {
  return __shfl_xor(v, mask, 32);
}

__device__ __forceinline__ int XorLane32(int v, int mask) {
  return __shfl_xor(v, mask, 32);
}

struct MultiTargetArgsI8 {
  LoraUpTargetI8 t[kMaxMultiTargets];
  std::uint32_t cum_quads[kMaxMultiTargets + 1];  // cumulative char4-quad counts across targets
  std::uint32_t n_targets;
};

// Coalesced char4 (4x int8) multi-target LoRA up-projection + add (decode batches):
//   grid.x = blocks over total char4 quads across all targets, grid.y = rows.
// Each thread processes 4 contiguous output channels; per-k scale folds into uk once per k!
template<std::uint32_t kFixedRank>
__global__ void LoraUpAddMultiI8Kernel(const float* __restrict__ u, std::uint32_t u_stride, MultiTargetArgsI8 args,
                                       std::uint32_t rank_arg) {
  const std::uint32_t quad_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t total_quads = args.cum_quads[args.n_targets];
  if (quad_idx >= total_quads)
    return;

  std::uint32_t ti = 0;
#pragma unroll
  for (std::uint32_t m = 1; m < kMaxMultiTargets; ++m) {
    if (m < args.n_targets && quad_idx >= args.cum_quads[m])
      ti = m;
  }
  const LoraUpTargetI8& tg = args.t[ti];
  const std::uint32_t local_quad = quad_idx - args.cum_quads[ti];
  const std::uint32_t o = local_quad * 4;
  const std::uint32_t rank = kFixedRank != 0 ? kFixedRank : rank_arg;
  const float* ur = u + static_cast<std::size_t>(row) * u_stride + tg.u_off;
  const char4* bq4 = reinterpret_cast<const char4*>(tg.b_q8);
  const float* sc = tg.b_scale;
  const std::uint32_t out_quads = tg.out >> 2;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  if constexpr (kFixedRank != 0) {
#pragma unroll
    for (std::uint32_t k = 0; k < kFixedRank; ++k) {
      const float uk = ur[k] * sc[k];
      const char4 bv = bq4[static_cast<std::size_t>(k) * out_quads + local_quad];
      s0 = __fmaf_rn(static_cast<float>(bv.x), uk, s0);
      s1 = __fmaf_rn(static_cast<float>(bv.y), uk, s1);
      s2 = __fmaf_rn(static_cast<float>(bv.z), uk, s2);
      s3 = __fmaf_rn(static_cast<float>(bv.w), uk, s3);
    }
  } else {
    for (std::uint32_t k = 0; k < rank; ++k) {
      const float uk = ur[k] * sc[k];
      const char4 bv = bq4[static_cast<std::size_t>(k) * out_quads + local_quad];
      s0 = __fmaf_rn(static_cast<float>(bv.x), uk, s0);
      s1 = __fmaf_rn(static_cast<float>(bv.y), uk, s1);
      s2 = __fmaf_rn(static_cast<float>(bv.z), uk, s2);
      s3 = __fmaf_rn(static_cast<float>(bv.w), uk, s3);
    }
  }
  float* dst = tg.y + static_cast<std::size_t>(row) * tg.y_stride + tg.y_off + o;
  dst[0] += s0;
  dst[1] += s1;
  dst[2] += s2;
  dst[3] += s3;
}

__global__ void LoraUpAddI8ScalarKernel(const float* __restrict__ u, std::uint32_t u_stride, std::uint32_t u_off,
                                        const std::int8_t* __restrict__ b_q8, const float* __restrict__ b_scale,
                                        std::uint32_t rank, float* __restrict__ y, std::uint32_t y_stride,
                                        std::uint32_t y_off, std::uint32_t out) {
  const std::uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t row = blockIdx.y;
  if (o >= out)
    return;
  const float* ur = u + static_cast<std::size_t>(row) * u_stride + u_off;
  float s = 0.0f;
  for (std::uint32_t k = 0; k < rank; ++k)
    s = __fmaf_rn(static_cast<float>(b_q8[static_cast<std::size_t>(k) * out + o]), ur[k] * b_scale[k], s);
  y[static_cast<std::size_t>(row) * y_stride + y_off + o] += s;
}

// Fused Cross-Pass-Mixer up-projection + combine (int8 per-k-row):
//   b_q8: [rank][dim] int8, b_scale: [rank] float, dim divisible by 4.
__global__ void MixerUpCombineI8Kernel(float* __restrict__ res, const float* __restrict__ u, std::uint32_t u_stride,
                                       std::uint32_t u_off, const std::int8_t* __restrict__ b_q8,
                                       const float* __restrict__ b_scale, std::uint32_t rank,
                                       const float* __restrict__ g, const float* __restrict__ dk, std::uint32_t dim) {
  __shared__ float su[kMaxMixRank];
  const std::uint32_t row = blockIdx.y;
  const float* ur = u + static_cast<std::size_t>(row) * u_stride + u_off;
  for (std::uint32_t k = threadIdx.x; k < rank; k += blockDim.x)
    su[k] = ur[k] * b_scale[k];
  __syncthreads();

  const std::uint32_t quad = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t n_quads = dim >> 2;
  if (quad >= n_quads)
    return;

  const char4* bq4 = reinterpret_cast<const char4*>(b_q8);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (std::uint32_t k = 0; k < rank; ++k) {
    const float uk = su[k];
    const char4 bv = bq4[static_cast<std::size_t>(k) * n_quads + quad];
    a0 = __fmaf_rn(static_cast<float>(bv.x), uk, a0);
    a1 = __fmaf_rn(static_cast<float>(bv.y), uk, a1);
    a2 = __fmaf_rn(static_cast<float>(bv.z), uk, a2);
    a3 = __fmaf_rn(static_cast<float>(bv.w), uk, a3);
  }
  float4* r4 = reinterpret_cast<float4*>(res + static_cast<std::size_t>(row) * dim);
  const float4* g4 = reinterpret_cast<const float4*>(g);
  const float4* dk4 = reinterpret_cast<const float4*>(dk);
  const float4 rv = r4[quad];
  const float4 gv = g4[quad];
  const float4 dkv = dk4[quad];
  r4[quad] = float4{
      __fmaf_rn(gv.x, a0, __fmaf_rn(dkv.x, rv.x, rv.x)),
      __fmaf_rn(gv.y, a1, __fmaf_rn(dkv.y, rv.y, rv.y)),
      __fmaf_rn(gv.z, a2, __fmaf_rn(dkv.z, rv.z, rv.z)),
      __fmaf_rn(gv.w, a3, __fmaf_rn(dkv.w, rv.w, rv.w)),
  };
}

// High-occupancy 640-thread (20 waves/block = 80 waves across 4 streams) fused int8 MixerUp + Combine + RMSNorm + Q8_1!
//   hidden == 2560 = 640 * 4 -> each thread holds 4 contiguous elements (char4 load from b_q8, float4 res/g/dk/gamma/xn).
//   Every 8 consecutive threads hold 32 contiguous elements = 1 exact Q8_1Block (quantized in 3 sub-warp shuffles!).
__global__ void MixerUpCombineNormQ8I8Kernel(float* __restrict__ res, const float* __restrict__ u,
                                             std::uint32_t u_stride, std::uint32_t u_off,
                                             const std::int8_t* __restrict__ b_q8, const float* __restrict__ b_scale,
                                             std::uint32_t rank, const float* __restrict__ g,
                                             const float* __restrict__ dk, const float* __restrict__ next_gamma,
                                             float* __restrict__ xn, void* __restrict__ xn_q8_1, std::uint32_t hidden,
                                             std::uint32_t streams, float eps) {
  constexpr std::uint32_t kBlock = 640;  // 20 warps of 32
  __shared__ float su[kMaxMixRank];
  __shared__ float wsum[kBlock / 32];
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t row = blk / streams;
  const std::uint32_t s = blk % streams;
  const std::uint32_t dim = hidden * streams;
  const std::uint32_t dim4 = dim >> 2;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t quad_in_stream = tid;  // 0..639
  const std::uint32_t quad_in_hc = s * kBlock + quad_in_stream;

  const float* ur = u + static_cast<std::size_t>(row) * u_stride + u_off;
  if (tid < rank)
    su[tid] = ur[tid] * b_scale[tid];
  __syncthreads();

  const char4* bq4 = reinterpret_cast<const char4*>(b_q8);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (std::uint32_t k = 0; k < rank; ++k) {
    const float uk = su[k];
    const char4 bv = bq4[static_cast<std::size_t>(k) * dim4 + quad_in_hc];
    a0 = __fmaf_rn(static_cast<float>(bv.x), uk, a0);
    a1 = __fmaf_rn(static_cast<float>(bv.y), uk, a1);
    a2 = __fmaf_rn(static_cast<float>(bv.z), uk, a2);
    a3 = __fmaf_rn(static_cast<float>(bv.w), uk, a3);
  }

  float4* r4 = reinterpret_cast<float4*>(res + static_cast<std::size_t>(row) * dim);
  const float4 rv = r4[quad_in_hc];
  const float4 gv = reinterpret_cast<const float4*>(g)[quad_in_hc];
  const float4 dkv = reinterpret_cast<const float4*>(dk)[quad_in_hc];
  const float4 nv{
      __fmaf_rn(gv.x, a0, __fmaf_rn(dkv.x, rv.x, rv.x)),
      __fmaf_rn(gv.y, a1, __fmaf_rn(dkv.y, rv.y, rv.y)),
      __fmaf_rn(gv.z, a2, __fmaf_rn(dkv.z, rv.z, rv.z)),
      __fmaf_rn(gv.w, a3, __fmaf_rn(dkv.w, rv.w, rv.w)),
  };
  r4[quad_in_hc] = nv;

  float ss = __fmaf_rn(nv.x, nv.x, __fmaf_rn(nv.y, nv.y, __fmaf_rn(nv.z, nv.z, nv.w * nv.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    ss += XorLane32(ss, off);
  if ((tid & 31) == 0)
    wsum[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (std::uint32_t w = 0; w < kBlock / 32; ++w)
    tot += wsum[w];
  const float scale = rsqrtf(tot / static_cast<float>(hidden) + eps);

  const float4 gam = reinterpret_cast<const float4*>(next_gamma)[quad_in_hc];
  const float4 xv{
      (nv.x * scale) * gam.x,
      (nv.y * scale) * gam.y,
      (nv.z * scale) * gam.z,
      (nv.w * scale) * gam.w,
  };
  reinterpret_cast<float4*>(xn + static_cast<std::size_t>(row) * dim)[quad_in_hc] = xv;

  // Quantize 32 contiguous elements across 8 consecutive threads (lane & 7 == 0..7) into 1 Q8_1Block!
  float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
  amax = fmaxf(amax, XorLane32(amax, 4));
  amax = fmaxf(amax, XorLane32(amax, 2));
  amax = fmaxf(amax, XorLane32(amax, 1));
  const float d = amax / 127.0f;
  const float inv_d = amax == 0.0f ? 0.0f : (127.0f / amax);
  const std::int8_t q0 = static_cast<std::int8_t>(roundf(xv.x * inv_d));
  const std::int8_t q1 = static_cast<std::int8_t>(roundf(xv.y * inv_d));
  const std::int8_t q2 = static_cast<std::int8_t>(roundf(xv.z * inv_d));
  const std::int8_t q3 = static_cast<std::int8_t>(roundf(xv.w * inv_d));
  int sumq = static_cast<int>(q0) + static_cast<int>(q1) + static_cast<int>(q2) + static_cast<int>(q3);
  sumq += XorLane32(sumq, 4);
  sumq += XorLane32(sumq, 2);
  sumq += XorLane32(sumq, 1);

  const std::size_t block_idx = (static_cast<std::size_t>(row) * dim + static_cast<std::size_t>(quad_in_hc) * 4) >> 5;
  const std::uint32_t sub = (tid & 7) * 4;
  Q8_1Block* blocks = static_cast<Q8_1Block*>(xn_q8_1);
  blocks[block_idx].qs[sub + 0] = q0;
  blocks[block_idx].qs[sub + 1] = q1;
  blocks[block_idx].qs[sub + 2] = q2;
  blocks[block_idx].qs[sub + 3] = q3;
  if (sub == 0)
    blocks[block_idx].ds = make_half2(d, d * sumq);
}

// Ein Block je (Zeile, Strom): RMS des Bereichseingangs im Strom, dann die Mischung.
__global__ void EntryCombineKernel(float* __restrict__ res, const float* __restrict__ h0, const float* __restrict__ ns,
                                   const float* __restrict__ delta, const float* __restrict__ gs,
                                   const float* __restrict__ gm, std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float part[kThreads];
  const std::size_t row = blockIdx.x;  // t * streams + s
  const std::size_t base = row * hidden;
  const std::uint32_t s = static_cast<std::uint32_t>(row % streams);
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = h0[base + i];
    ss += v * v;
  }
  part[threadIdx.x] = ss;
  __syncthreads();
  for (std::uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w)
      part[threadIdx.x] += part[threadIdx.x + w];
    __syncthreads();
  }
  const float rms = sqrtf(part[0] / static_cast<float>(hidden) + 1e-6f);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const std::size_t j = std::size_t{s} * hidden + i;  // Index im HC-Vektor (Gatter)
    const float a = h0[base + i];
    res[base + i] = a + gs[j] * (ns[base + i] * rms - a) + gm[j] * delta[base + i];
  }
}

// Open-Channel v4 Eingang je (Zeile, Strom): s_hat = rms_match(ns, h0), delta_hat = rms_match(delta, h0).
__global__ void EntryCombineV4Kernel(float* __restrict__ res, const float* __restrict__ h0,
                                     const float* __restrict__ ns, const float* __restrict__ delta,
                                     const float* __restrict__ gs, const float* __restrict__ gm,
                                     std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float pa[kThreads], pns[kThreads], pd[kThreads];
  const std::size_t row = blockIdx.x;  // t * streams + s
  const std::size_t base = row * hidden;
  const std::uint32_t s = static_cast<std::uint32_t>(row % streams);
  float sa = 0.0f, sns = 0.0f, sd = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float va = h0[base + i];
    const float vns = ns[base + i];
    const float vd = delta[base + i];
    sa += va * va;
    sns += vns * vns;
    sd += vd * vd;
  }
  pa[threadIdx.x] = sa;
  pns[threadIdx.x] = sns;
  pd[threadIdx.x] = sd;
  __syncthreads();
  for (std::uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w) {
      pa[threadIdx.x] += pa[threadIdx.x + w];
      pns[threadIdx.x] += pns[threadIdx.x + w];
      pd[threadIdx.x] += pd[threadIdx.x + w];
    }
    __syncthreads();
  }
  const float inv_h = 1.0f / static_cast<float>(hidden);
  const float rms_a = sqrtf(pa[0] * inv_h + 1e-6f);
  const float s_scale = rms_a / sqrtf(pns[0] * inv_h + 1e-6f);
  const float d_scale = rms_a / sqrtf(pd[0] * inv_h + 1e-6f);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const std::size_t j = std::size_t{s} * hidden + i;
    const float a = h0[base + i];
    res[base + i] = a + gs[j] * (ns[base + i] * s_scale - a) + gm[j] * (delta[base + i] * d_scale);
  }
}

// Open-Channel v4 Cross-Pass-Mixer je (Zeile, Strom): delta_hat = rms_match(delta, res),
// res = (1 + dk) * res + g * delta_hat (dk = one_plus_dkappa_tanh - 1, g = gamma_tanh).
__global__ void MixerCombineV4Kernel(float* __restrict__ res, const float* __restrict__ delta,
                                     const float* __restrict__ g, const float* __restrict__ dk,
                                     std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float px[kThreads], pd[kThreads];
  const std::size_t row = blockIdx.x;  // t * streams + s
  const std::size_t base = row * hidden;
  const std::uint32_t s = static_cast<std::uint32_t>(row % streams);
  float sx = 0.0f, sd = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float vx = res[base + i];
    const float vd = delta[base + i];
    sx += vx * vx;
    sd += vd * vd;
  }
  px[threadIdx.x] = sx;
  pd[threadIdx.x] = sd;
  __syncthreads();
  for (std::uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w) {
      px[threadIdx.x] += px[threadIdx.x + w];
      pd[threadIdx.x] += pd[threadIdx.x + w];
    }
    __syncthreads();
  }
  const float inv_h = 1.0f / static_cast<float>(hidden);
  const float d_scale = sqrtf(px[0] * inv_h + 1e-6f) / sqrtf(pd[0] * inv_h + 1e-6f);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const std::size_t j = std::size_t{s} * hidden + i;
    const float x = res[base + i];
    res[base + i] = (1.0f + dk[j]) * x + g[j] * (delta[base + i] * d_scale);
  }
}

// LoopCD-Hidden, geschützt (Referenz: outlier_guarded_loopcd_hidden): je Token über den ganzen HC-Vektor.
__global__ void LoopCdKernel(float* res, const float* ref, const float* mask, float omega, float thr,
                             std::uint32_t dim) {
  __shared__ float p0[kThreads], p1[kThreads], p2[kThreads];
  const std::size_t base = std::size_t{blockIdx.x} * dim;
  if (mask != nullptr && mask[blockIdx.x] == 0.0f)
    return;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    ss += res[base + i] * res[base + i];
  p0[threadIdx.x] = ss;
  __syncthreads();
  for (std::uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w)
      p0[threadIdx.x] += p0[threadIdx.x + w];
    __syncthreads();
  }
  const float lim = thr * sqrtf(p0[0] / static_cast<float>(dim) + 1e-6f);
  __syncthreads();
  float sm = 0.0f, sh = 0.0f, cnt = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float m = res[base + i];
    if (thr == 0.0f || fabsf(m) <= lim) {
      const float h = m + omega * (m - ref[base + i]);
      sm += m * m;
      sh += h * h;
      cnt += 1.0f;
    }
  }
  p0[threadIdx.x] = sm;
  p1[threadIdx.x] = sh;
  p2[threadIdx.x] = cnt;
  __syncthreads();
  for (std::uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w) {
      p0[threadIdx.x] += p0[threadIdx.x + w];
      p1[threadIdx.x] += p1[threadIdx.x + w];
      p2[threadIdx.x] += p2[threadIdx.x + w];
    }
    __syncthreads();
  }
  const float c = fmaxf(p2[0], 1.0f);
  const float scale = sqrtf(p0[0] / c + 1e-6f) / sqrtf(p1[0] / c + 1e-6f);
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float m = res[base + i];
    if (thr == 0.0f || fabsf(m) <= lim)
      res[base + i] = (m + omega * (m - ref[base + i])) * scale;
  }
}

__global__ void MixerCombineVec4Kernel(float4* __restrict__ res, const float4* __restrict__ delta,
                                       const float4* __restrict__ g, const float4* __restrict__ dk,
                                       std::uint32_t rows, std::uint32_t dim4) {
  const std::size_t n = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (n >= std::size_t{rows} * dim4)
    return;
  const std::uint32_t j = static_cast<std::uint32_t>(n % dim4);
  const float4 x = res[n];
  const float4 d = delta[n];
  const float4 gv = g[j];
  const float4 dkv = dk[j];
  res[n] = float4{
      __fmaf_rn(gv.x, d.x, __fmaf_rn(dkv.x, x.x, x.x)),
      __fmaf_rn(gv.y, d.y, __fmaf_rn(dkv.y, x.y, x.y)),
      __fmaf_rn(gv.z, d.z, __fmaf_rn(dkv.z, x.z, x.z)),
      __fmaf_rn(gv.w, d.w, __fmaf_rn(dkv.w, x.w, x.w)),
  };
}

__global__ void MixerCombineKernel(float* res, const float* delta, const float* g, const float* dk, std::uint32_t rows,
                                   std::uint32_t dim) {
  const std::size_t n = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (n >= std::size_t{rows} * dim)
    return;
  const std::size_t j = n % dim;
  const float x = res[n];
  res[n] = x + dk[j] * x + g[j] * delta[n];
}

__global__ void AddKernel(float* y, const float* x, std::size_t count) {
  const std::size_t n = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (n < count)
    y[n] += x[n];
}

__global__ void CastF32ToF16Vec4Kernel(const float4* __restrict__ src, uint2* __restrict__ dst, std::size_t count4) {
  const std::size_t n = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (n >= count4)
    return;
  const float4 v = src[n];
  const __half2 lo = __float22half2_rn(float2{v.x, v.y});
  const __half2 hi = __float22half2_rn(float2{v.z, v.w});
  uint2 out;
  out.x = *reinterpret_cast<const std::uint32_t*>(&lo);
  out.y = *reinterpret_cast<const std::uint32_t*>(&hi);
  dst[n] = out;
}

__global__ void CastF32ToF16Kernel(const float* __restrict__ src, __half* __restrict__ dst, std::size_t count) {
  const std::size_t n = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (n < count)
    dst[n] = __float2half_rn(src[n]);
}

dim3 Grid(std::size_t count) {
  return dim3(static_cast<std::uint32_t>((count + kThreads - 1) / kThreads));
}

}  // namespace

void LoraUpAddMultiI8(const float* u, std::uint32_t u_stride, const LoraUpTargetI8* targets, std::uint32_t n_targets,
                      std::uint32_t rank, std::uint32_t rows, hipStream_t stream) {
  if (rows == 0 || n_targets == 0 || rank == 0)
    return;
  MultiTargetArgsI8 args{};
  args.cum_quads[0] = 0;
  bool all_mult4 = true;
  for (std::uint32_t i = 0; i < n_targets && i < kMaxMultiTargets; ++i) {
    if (targets[i].b_q8 == nullptr || targets[i].out == 0)
      continue;
    if ((targets[i].out & 3u) != 0)
      all_mult4 = false;
    args.t[args.n_targets] = targets[i];
    args.cum_quads[args.n_targets + 1] = args.cum_quads[args.n_targets] + (targets[i].out >> 2);
    ++args.n_targets;
  }
  if (args.n_targets == 0)
    return;
  if (!all_mult4) {
    for (std::uint32_t i = 0; i < args.n_targets; ++i) {
      const auto& tg = args.t[i];
      hipLaunchKernelGGL(LoraUpAddI8ScalarKernel, dim3((tg.out + kThreads - 1) / kThreads, rows), dim3(kThreads), 0,
                         stream, u, u_stride, tg.u_off, tg.b_q8, tg.b_scale, rank, tg.y, tg.y_stride, tg.y_off,
                         tg.out);
    }
    return;
  }
  const std::uint32_t total_quads = args.cum_quads[args.n_targets];
  const dim3 grid((total_quads + kThreads - 1) / kThreads, rows);
  if (rank == 16) {
    hipLaunchKernelGGL((LoraUpAddMultiI8Kernel<16>), grid, dim3(kThreads), 0, stream, u, u_stride, args, 16);
  } else {
    hipLaunchKernelGGL((LoraUpAddMultiI8Kernel<0>), grid, dim3(kThreads), 0, stream, u, u_stride, args, rank);
  }
}

void MixerUpCombineI8(float* res, const float* u, std::uint32_t u_stride, std::uint32_t u_off,
                      const std::int8_t* b_q8, const float* b_scale, std::uint32_t rank, const float* g,
                      const float* dk, std::uint32_t rows, std::uint32_t dim, hipStream_t stream) {
  if (rows == 0 || dim == 0 || rank == 0)
    return;
  const std::uint32_t n_quads = dim >> 2;
  const dim3 grid((n_quads + kThreads - 1) / kThreads, rows);
  hipLaunchKernelGGL(MixerUpCombineI8Kernel, grid, dim3(kThreads), 0, stream, res, u, u_stride, u_off, b_q8, b_scale,
                     rank, g, dk, dim);
}

bool MixerUpCombineNormQ8I8(float* res, const float* u, std::uint32_t u_stride, std::uint32_t u_off,
                            const std::int8_t* b_q8, const float* b_scale, std::uint32_t rank, const float* g,
                            const float* dk, const float* next_gamma, float* xn, void* xn_q8_1, std::uint32_t rows,
                            std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream) {
  if (rows == 0 || hidden != 2560 || rank == 0 || rank > kMaxMixRank || next_gamma == nullptr || xn == nullptr ||
      xn_q8_1 == nullptr)
    return false;
  hipLaunchKernelGGL(MixerUpCombineNormQ8I8Kernel, dim3(rows * streams), dim3(640), 0, stream, res, u, u_stride, u_off,
                     b_q8, b_scale, rank, g, dk, next_gamma, xn, xn_q8_1, hidden, streams, eps);
  return true;
}

void EntryCombine(float* res, const float* h0, const float* ns, const float* delta, const float* gs, const float* gm,
                  std::uint32_t rows, std::uint32_t hidden, std::uint32_t streams, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(EntryCombineKernel, dim3(rows * streams), dim3(kThreads), 0, stream, res, h0, ns, delta, gs, gm,
                     hidden, streams);
}

void EntryCombineV4(float* res, const float* h0, const float* ns, const float* delta, const float* gs, const float* gm,
                    std::uint32_t rows, std::uint32_t hidden, std::uint32_t streams, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(EntryCombineV4Kernel, dim3(rows * streams), dim3(kThreads), 0, stream, res, h0, ns, delta, gs, gm,
                     hidden, streams);
}

void MixerCombine(float* res, const float* delta, const float* g, const float* dk, std::uint32_t rows,
                  std::uint32_t dim, hipStream_t stream) {
  if (rows == 0)
    return;
  if ((dim & 3u) == 0) {
    const std::uint32_t dim4 = dim >> 2;
    hipLaunchKernelGGL(MixerCombineVec4Kernel, Grid(std::size_t{rows} * dim4), dim3(kThreads), 0, stream,
                       reinterpret_cast<float4*>(res), reinterpret_cast<const float4*>(delta),
                       reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(dk), rows, dim4);
    return;
  }
  hipLaunchKernelGGL(MixerCombineKernel, Grid(std::size_t{rows} * dim), dim3(kThreads), 0, stream, res, delta, g, dk,
                     rows, dim);
}

void MixerCombineV4(float* res, const float* delta, const float* g, const float* dk, std::uint32_t rows,
                    std::uint32_t hidden, std::uint32_t streams, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(MixerCombineV4Kernel, dim3(rows * streams), dim3(kThreads), 0, stream, res, delta, g, dk, hidden,
                     streams);
}

void LoopCd(float* res, const float* ref, const float* mask, float omega, float thr, std::uint32_t rows,
            std::uint32_t dim, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopCdKernel, dim3(rows), dim3(kThreads), 0, stream, res, ref, mask, omega, thr, dim);
}

void AddInPlace(float* y, const float* x, std::size_t count, hipStream_t stream) {
  if (count == 0)
    return;
  hipLaunchKernelGGL(AddKernel, Grid(count), dim3(kThreads), 0, stream, y, x, count);
}

void CastF32ToF16(const float* src, __half* dst, std::size_t count, hipStream_t stream) {
  if (count == 0)
    return;
  if ((count & 3u) == 0) {
    const std::size_t c4 = count >> 2;
    hipLaunchKernelGGL(CastF32ToF16Vec4Kernel, Grid(c4), dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), c4);
    return;
  }
  hipLaunchKernelGGL(CastF32ToF16Kernel, Grid(count), dim3(kThreads), 0, stream, src, dst, count);
}

}  // namespace gufo::models::flash_next_iq::rocm::loop_hc_kernels
