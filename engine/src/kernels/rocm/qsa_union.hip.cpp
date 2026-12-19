// 8-row mask-sorted Union QSA FlashAttention prefill kernel for gfx1151.
// Adapted from Crucible (jaedync/crucible-strix-halo, v0.49.0, commit 6ba3a5246520aad8269f58202a041bceb212e949,
// engine/layers/kernels/prefill_qsa_union.h & qsa_union_lds.h), Apache-2.0.

#include "qsa_union.hpp"

#include <cmath>
#include <cstdint>

namespace gufo::models::flash_next_iq::rocm {
namespace {

using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));
using StageU4 = unsigned int __attribute__((ext_vector_type(4)));
using StageI4 = int __attribute__((ext_vector_type(4)));

constexpr int kQHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kGqa = 8;
constexpr int kHeadDim = 256;
constexpr int kRatio = 4;
constexpr int kSelBlocks = 512;

constexpr int kUnion8Rows = 8;
constexpr int kUnion8Cap = kUnion8Rows * kSelBlocks + 2 * kUnion8Rows;  // 4112 (divisible by 8)
constexpr int kUnionKeys = 32;
constexpr int kUnionPad = kUnionKeys + 8;     // 40 halves
constexpr int kStageKPad = 264;               // 264 halves (528 B, bank-conflict-free)

constexpr int kUnion8M = kUnion8Rows * kGqa;  // 64
constexpr int kUnion8MTiles = kUnion8M / 16;  // 4
constexpr int kStage8Waves = 8;
constexpr int kStage8Loaders = 4;             // 4 compute waves + 4 loader waves
constexpr int kStage8LoaderDims = 64;         // 256 / 4
constexpr int kStage8LoaderVecs = 8;          // 64 / 8

constexpr int kUnion8ScoreBytes = kUnion8M * kUnionKeys * 4;  // 8,192
constexpr int kUnion8PhiBytes   = kUnion8M * kUnionPad * 2;   // 5,120
constexpr int kUnionVtBytes     = kHeadDim * kUnionPad * 2;   // 20,480
constexpr int kStageKBytes      = kUnionKeys * kStageKPad * 2; // 16,896
constexpr int kUnion8LoopBytes  = kUnion8ScoreBytes + kUnion8PhiBytes + kUnionVtBytes;
constexpr int kStage8LoopBytes  = kUnion8LoopBytes + kStageKBytes;  // 50,688 B

constexpr int kBufferWord3 = 0x31004000;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t StreamRsrc(const uint32_t* base, uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<uint32_t*>(base), short(0), int(bytes), kBufferWord3);
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t StageRsrc(const __half* cache, int end) {
  return StreamRsrc(reinterpret_cast<const uint32_t*>(cache), static_cast<uint32_t>(end) * 1024u);
}

__device__ __forceinline__ int FragmentRow(int z) {
  return ((static_cast<int>(threadIdx.x) & 31) >> 4) + 2 * z;
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float DppXor1F(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 0xf, 0xf, true));
}

__device__ __forceinline__ float DppXor2F(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 0xf, 0xf, true));
}

__device__ __forceinline__ void StageBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__host__ __device__ constexpr int QsaUnion8TileMaskOf(unsigned char row_mask) {
  const int m = static_cast<int>(row_mask);
  const int m2 = m | (m >> 1);
  return (m2 & 1) | ((m2 >> 1) & 2) | ((m2 >> 2) & 4) | ((m2 >> 3) & 8);
}

__device__ __forceinline__ int QsaUnionTileMask(int mt) {
  // For kGqa == 8: each 16-row M-tile holds exactly 2 query rows (2*mt and 2*mt+1).
  return 3 << (2 * mt);
}

__host__ __device__ constexpr int QsaStageVPackedCol32(int hi, int lo, int pass) {
  const int key_half = (pass == 0) ? hi : (1 - hi);
  return (key_half << 3) | (lo >> 1);
}

__host__ __device__ constexpr int QsaStageKeyOf(int lane, int i) {
  return (lane & 15) + 16 * (i >> 2);
}

__host__ __device__ constexpr int QsaStageChunkOf(int lane, int i) {
  return 2 * (i & 3) + (lane >> 4);
}

// Build 8-row mask-sorted union block list directly from tobu's per-row bitmask `mask[r, mask_words]`.
// Zero dynamic LDS; supports arbitrary context lengths.
// Output entries in `list[tile * kUnion8Cap + idx]` = block_id | (row_mask_8bit << 24),
// stably bucket-sorted by 4-bit M-tile mask (15 down to 1), ascending block within each bucket.
__global__ void __launch_bounds__(256)
QsaUnionBuild8BitmaskKernel(
    const std::uint32_t* __restrict__ mask,
    std::uint32_t mask_words,
    int* __restrict__ list_base,
    int* __restrict__ count_out,
    std::uint32_t n_tokens,
    std::uint32_t start_pos) {
#if defined(__HIP_DEVICE_COMPILE__)
  __shared__ int cnt[16][256];
  __shared__ int total[16];
  __shared__ int base[16];

  const int tile = static_cast<int>(blockIdx.x);
  const int r0 = tile * kUnion8Rows;
  const int t = static_cast<int>(threadIdx.x);
  const int rows = min(kUnion8Rows, static_cast<int>(n_tokens) - r0);
  if (rows <= 0) return;

  const std::uint32_t max_pos = start_pos + static_cast<std::uint32_t>(r0 + rows - 1);
  const std::uint32_t n_blocks = max_pos / kRatio + 1u;
  const std::uint32_t word_count = (n_blocks + 31u) / 32u;

  // Per-row tail block range: for query at pos p, blocks < (p+1)/4 use `mask`,
  // while incomplete block b = p/4 (when p % 4 < 3, i.e. (p+1)/4 == p/4) is always visible.
  std::uint32_t row_tail_blk[kUnion8Rows];
  std::uint32_t row_end_blk[kUnion8Rows];
#pragma unroll
  for (int r = 0; r < kUnion8Rows; ++r) {
    if (r < rows) {
      const std::uint32_t p = start_pos + static_cast<std::uint32_t>(r0 + r);
      row_tail_blk[r] = (p + 1u) / kRatio;
      row_end_blk[r] = p / kRatio + 1u;
    } else {
      row_tail_blk[r] = 0u;
      row_end_blk[r] = 0u;
    }
  }

  const auto load_word = [&](std::uint32_t w, std::uint32_t (&mw)[kUnion8Rows]) -> std::uint32_t {
    const std::uint32_t b_start = w * 32u;
    std::uint32_t u = 0u;
#pragma unroll
    for (int r = 0; r < kUnion8Rows; ++r) {
      std::uint32_t bits = 0u;
      if (r < rows && b_start < row_end_blk[r]) {
        bits = mask[static_cast<std::size_t>(r0 + r) * mask_words + w];
        // Mask out any bits >= row_end_blk[r]
        const std::uint32_t eb = row_end_blk[r];
        if (b_start + 32u > eb) {
          const std::uint32_t valid = eb - b_start;
          bits &= (valid >= 32u) ? ~0u : ((1u << valid) - 1u);
        }
        // Force on incomplete tail block (if row_tail_blk[r] < row_end_blk[r], i.e. b == p/4)
        const std::uint32_t tb = row_tail_blk[r];
        if (tb < eb && tb >= b_start && tb < b_start + 32u) {
          bits |= (1u << (tb - b_start));
        }
      }
      mw[r] = bits;
      u |= bits;
    }
    return u;
  };

  const std::uint32_t span = (word_count + 255u) / 256u;
  const std::uint32_t w0 = static_cast<std::uint32_t>(t) * span;
  const std::uint32_t w1 = min(word_count, w0 + span);

  int local_cnt[16];
#pragma unroll
  for (int tm = 0; tm < 16; ++tm) local_cnt[tm] = 0;

  for (std::uint32_t w = w0; w < w1; ++w) {
    std::uint32_t mw[kUnion8Rows];
    std::uint32_t u = load_word(w, mw);
    while (u != 0u) {
      const int bit = __ffs(static_cast<int>(u)) - 1;
      unsigned char m = 0;
#pragma unroll
      for (int r = 0; r < kUnion8Rows; ++r) {
        m |= static_cast<unsigned char>(((mw[r] >> bit) & 1u) << r);
      }
      ++local_cnt[QsaUnion8TileMaskOf(m)];
      u &= u - 1u;
    }
  }
#pragma unroll
  for (int tm = 0; tm < 16; ++tm) cnt[tm][t] = local_cnt[tm];
  __syncthreads();

  if (t < 16) {
    int run = 0;
    for (int i = 0; i < 256; ++i) {
      const int c = cnt[t][i];
      cnt[t][i] = run;
      run += c;
    }
    total[t] = run;
  }
  __syncthreads();

  if (t == 0) {
    int run = 0;
    for (int tm = 15; tm >= 1; --tm) {
      base[tm] = run;
      run += total[tm];
    }
    count_out[tile] = min(run, kUnion8Cap);
  }
  __syncthreads();

  int cur_pos[16];
#pragma unroll
  for (int tm = 0; tm < 16; ++tm) cur_pos[tm] = base[tm] + cnt[tm][t];

  int* list = list_base + static_cast<std::size_t>(tile) * kUnion8Cap;
  for (std::uint32_t w = w0; w < w1; ++w) {
    std::uint32_t mw[kUnion8Rows];
    std::uint32_t u = load_word(w, mw);
    const std::uint32_t b_start = w * 32u;
    while (u != 0u) {
      const int bit = __ffs(static_cast<int>(u)) - 1;
      unsigned char m = 0;
#pragma unroll
      for (int r = 0; r < kUnion8Rows; ++r) {
        m |= static_cast<unsigned char>(((mw[r] >> bit) & 1u) << r);
      }
      const int tm = QsaUnion8TileMaskOf(m);
      const int dst = cur_pos[tm]++;
      if (dst < kUnion8Cap) {
        list[dst] = static_cast<int>(b_start + static_cast<std::uint32_t>(bit)) |
                    (static_cast<int>(static_cast<unsigned>(m) << 24));
      }
      u &= u - 1u;
    }
  }
#endif
}

__device__ __forceinline__ void StageKeys8Scalar(
    const int* __restrict__ list, int n, int end, int j, int lo,
    int& pa, int& ma, int& pb, int& mb) {
  const int nb = __builtin_amdgcn_readfirstlane(n >> 2);
  const int b0 = __builtin_amdgcn_readfirstlane(j << 3);
  if (b0 >= nb) {
    pa = -1; ma = 0; pb = -1; mb = 0;
    return;
  }
  const int* base = list + b0;
  StageI4 e0, e1;
  asm volatile(
      "s_load_b128 %0, %2, 0x0\n\t"
      "s_load_b128 %1, %2, 0x10\n\t"
      "s_waitcnt lgkmcnt(0)"
      : "=s"(e0), "=s"(e1)
      : "s"(base)
      : "memory");
  const int ea01 = (lo & 4) ? e0[1] : e0[0], ea23 = (lo & 4) ? e0[3] : e0[2];
  const int ea = (lo & 8) ? ea23 : ea01;
  const int eb01 = (lo & 4) ? e1[1] : e1[0], eb23 = (lo & 4) ? e1[3] : e1[2];
  const int eb = (lo & 8) ? eb23 : eb01;
  const int idxa = (b0 << 2) + lo;
  const int p_a = (ea & 0xffffff) * 4 + (lo & 3);
  pa = (idxa < n && p_a < end) ? p_a : -1;
  ma = (idxa < n) ? static_cast<int>(static_cast<unsigned>(ea) >> 24) : 0;
  const int idxb = (b0 << 2) + 16 + lo;
  const int p_b = (eb & 0xffffff) * 4 + (lo & 3);
  pb = (idxb < n && p_b < end) ? p_b : -1;
  mb = (idxb < n) ? static_cast<int>(static_cast<unsigned>(eb) >> 24) : 0;
}

__device__ __forceinline__ void StageLoadFp16(
    StageU4 (&r)[kStage8LoaderVecs], __amdgpu_buffer_rsrc_t rs, int end,
    int pa, int pb, int g, int slice, int hi) {
  constexpr int kHalfVecs = kStage8LoaderVecs >> 1;  // 4
  constexpr int kSliceBytes = kStage8LoaderDims * 2; // 128
  const int base = g * 512 + slice * kSliceBytes + hi * 16;
  const int out = end * 1024;
  const int va = pa >= 0 ? pa * 1024 + base : out;
  const int vb = pb >= 0 ? pb * 1024 + base : out;
#pragma unroll
  for (int i = 0; i < kStage8LoaderVecs; ++i) {
    r[i] = __builtin_amdgcn_raw_buffer_load_b128(
        rs, i < kHalfVecs ? va : vb, (i & (kHalfVecs - 1)) * 32, 0);
  }
}

__device__ __forceinline__ void StageStoreVFp16(
    _Float16 (*vt)[kUnionPad], const StageU4 (&vr)[kStage8LoaderVecs],
    int slice, int lane) {
  constexpr int kHalfVecs = kStage8LoaderVecs >> 1;
  auto vt32 = reinterpret_cast<uint32_t(*)[kUnionPad / 2]>(vt);
  const int lo = lane & 15, hi = lane >> 4, odd = lo & 1;
  auto emit_packed = [&](const StageU4& v, int d0, int col32) {
    const int row0 = d0 + (odd << 2);
    const uint32_t mine0 = odd ? v[2] : v[0], send0 = odd ? v[0] : v[2];
    const uint32_t peer0 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(send0), 0xb1, 0xf, 0xf, true));
    const uint32_t lo0 = odd ? peer0 : mine0, hi0 = odd ? mine0 : peer0;
    vt32[row0 + 0][col32] = (lo0 & 0xffffu) | (hi0 << 16);
    vt32[row0 + 1][col32] = (lo0 >> 16) | (hi0 & 0xffff0000u);
    const uint32_t mine1 = odd ? v[3] : v[1], send1 = odd ? v[1] : v[3];
    const uint32_t peer1 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(send1), 0xb1, 0xf, 0xf, true));
    const uint32_t lo1 = odd ? peer1 : mine1, hi1 = odd ? mine1 : peer1;
    vt32[row0 + 2][col32] = (lo1 & 0xffffu) | (hi1 << 16);
    vt32[row0 + 3][col32] = (lo1 >> 16) | (hi1 & 0xffff0000u);
  };
#pragma unroll
  for (int j = 0; j < kHalfVecs; ++j) {
    const int d0 = slice * kStage8LoaderDims + j * 16 + hi * 8;
    const StageU4 va = hi ? vr[j + kHalfVecs] : vr[j];
    emit_packed(va, d0, QsaStageVPackedCol32(hi, lo, 0));
    const StageU4 vb = hi ? vr[j] : vr[j + kHalfVecs];
    emit_packed(vb, d0, QsaStageVPackedCol32(hi, lo, 1));
  }
}

__device__ __forceinline__ H16 LoadQHalfFrag(const float* q_row, int c, bool live) {
  H16 frag = {};
  if (!live) return frag;
  const float4* p = reinterpret_cast<const float4*>(q_row + c * 16);
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const float4 f = p[v];
    frag[v * 4 + 0] = static_cast<_Float16>(f.x);
    frag[v * 4 + 1] = static_cast<_Float16>(f.y);
    frag[v * 4 + 2] = static_cast<_Float16>(f.z);
    frag[v * 4 + 3] = static_cast<_Float16>(f.w);
  }
  return frag;
}

__global__ void __launch_bounds__(256, 2)
QsaUnionStage8Kernel(
    const float* __restrict__ q_ptr,
    const float* __restrict__ gate_ptr,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out_ptr,
    const int* __restrict__ list_base,
    const int* __restrict__ count_ptr,
    int n_tokens,
    int start_pos) {
#if defined(__HIP_DEVICE_COMPILE__)
  __shared__ __attribute__((aligned(16))) unsigned char smem[kStage8LoopBytes];
  __shared__ float maxima[kUnion8M], sums[kUnion8M], scale[kUnion8M];
  __shared__ int keypos[4][kUnionKeys], keymask[4][kUnionKeys], stepmask[4];

  auto score = reinterpret_cast<float(*)[kUnionKeys]>(smem);
  auto phi   = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnion8ScoreBytes);
  auto vt    = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnion8ScoreBytes + kUnion8PhiBytes);
  auto kst   = reinterpret_cast<_Float16(*)[kStageKPad]>(smem + kUnion8LoopBytes);

  const int g = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int r0 = tile * kUnion8Rows;
  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int rows = min(kUnion8Rows, n_tokens - r0);
  const int n = count_ptr[tile] * 4;
  const int steps = (n + kUnionKeys - 1) / kUnionKeys;
  const int end = start_pos + n_tokens;
  const int* __restrict__ list = list_base + static_cast<std::size_t>(tile) * kUnion8Cap;

  if (t < kUnion8M) {
    maxima[t] = -INFINITY;
    sums[t] = 0.0f;
  }

  F8 out[kUnion8MTiles][2] = {};

  auto pv = [&](int s) {
    const int sm = stepmask[s & 3];
    if (!sm) return;
#pragma unroll
    for (int d2 = 0; d2 < 2; ++d2) {
      const H16 b0 = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][0]);
      const H16 b1 = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][16]);
#pragma unroll
      for (int m4 = 0; m4 < kUnion8MTiles; ++m4) {
        if (!(sm & QsaUnionTileMask(m4))) continue;
        F8 high = {};
        const H16 ah0 = *reinterpret_cast<const H16*>(&phi[m4 * 16 + (lane & 15)][0]);
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, high);
        const H16 ah1 = *reinterpret_cast<const H16*>(&phi[m4 * 16 + (lane & 15)][16]);
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, high);
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          out[m4][d2][z] = out[m4][d2][z] * scale[m4 * 16 + FragmentRow(z)] + high[z];
        }
      }
    }
  };

  if (wave >= kStage8Waves - kStage8Loaders) {
    // Waves 4..7: dedicated async K/V loader waves (64 dims/wave, 8 raw_buffer_load_b128)
    const int slice = wave - (kStage8Waves - kStage8Loaders);
    const int lo = lane & 15;
    const int hi = lane >> 4;
    const auto krs = StageRsrc(k_cache, end);
    const auto vrs = StageRsrc(v_cache, end);
    StageU4 kr[kStage8LoaderVecs];
    StageU4 vr[kStage8LoaderVecs];
    int ka, kb;

    auto publish = [&](int j, int pos, int mask) {
      if (slice == 0) {
        keypos[j & 3][lane] = pos;
        keymask[j & 3][lane] = mask;
        int km = mask;
        km |= __builtin_amdgcn_mov_dpp(km, 0xb1, 0xf, 0xf, true);
        km |= __builtin_amdgcn_mov_dpp(km, 0x4e, 0xf, 0xf, true);
        km |= __shfl_xor(km, 4);
        km |= __shfl_xor(km, 8);
        km |= __shfl_xor(km, 16);
        if (lane == 0) stepmask[j & 3] = km;
      }
    };
    auto keys = [&](int j, int& pa, int& pb) {
      int ma, mb;
      StageKeys8Scalar(list, n, end, j, lo, pa, ma, pb, mb);
      publish(j, hi ? pb : pa, hi ? mb : ma);
    };
    auto store_k = [&] {
#pragma unroll
      for (int i = 0; i < kStage8LoaderVecs; ++i) {
        *reinterpret_cast<StageU4*>(&kst[QsaStageKeyOf(lane, i)][slice * kStage8LoaderDims + QsaStageChunkOf(lane, i) * 8]) = kr[i];
      }
    };

    int a0, b0, a1, b1;
    keys(0, a0, b0);
    keys(1, a1, b1);
    StageLoadFp16(kr, krs, end, a0, b0, g, slice, hi);
    store_k();
    StageLoadFp16(vr, vrs, end, a0, b0, g, slice, hi);
    ka = a1;
    kb = b1;
    StageLoadFp16(kr, krs, end, ka, kb, g, slice, hi);
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      StageStoreVFp16(vt, vr, slice, lane);
      int a2, b2;
      keys(s + 2, a2, b2);
      StageLoadFp16(vr, vrs, end, ka, kb, g, slice, hi);
      StageBarrier();
      store_k();
      StageLoadFp16(kr, krs, end, ka = a2, kb = b2, g, slice, hi);
      StageBarrier();
      pv(s);
      StageBarrier();
    }
  } else {
    // Waves 0..3: compute waves (1 M-tile x both key-tiles 0..1, reusing all 16 Q fragments)
    const int mt = wave;
    const int qm = mt * 16 + (lane & 15);
    const int qrow = qm / kGqa;
    const int qhead = qm % kGqa;
    const bool qvalid = qrow < rows;
    const std::size_t qi = (static_cast<std::size_t>(r0 + min(qrow, rows - 1)) * kQHeads + g * kGqa + qhead) * kHeadDim;
    H16 qf[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      qf[c] = LoadQHalfFrag(q_ptr + qi, c, qvalid);
    }
    unsigned rowpack = 0;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      rowpack |= static_cast<unsigned>((mt * 16 + FragmentRow(z)) / kGqa) << (4 * z);
    }
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      const int slot = s & 3;
      const int sm = stepmask[slot];
      if (sm & QsaUnionTileMask(mt)) {
        const int k0 = lane & 15;
        const int k1 = 16 + k0;
        const _Float16* kp0 = kst[k0];
        const _Float16* kp1 = kst[k1];
        H16 b0 = *reinterpret_cast<const H16*>(kp0);
        H16 b1 = *reinterpret_cast<const H16*>(kp1);
        F8 h0 = {}, h1 = {};
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          h0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b0, h0);
          h1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b1, h1);
          if (c + 1 < 16) {
            b0 = *reinterpret_cast<const H16*>(kp0 + (c + 1) * 16);
            b1 = *reinterpret_cast<const H16*>(kp1 + (c + 1) * 16);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
        const int pos0 = keypos[slot][k0], km0 = keymask[slot][k0];
        const int pos1 = keypos[slot][k1], km1 = keymask[slot][k1];
        unsigned rz = rowpack;
        asm volatile("" : "+v"(rz));
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = mt * 16 + FragmentRow(z);
          const int row = static_cast<int>((rz >> (4 * z)) & 15u);
          const bool v0 = (pos0 >= 0) & (row < rows) & (((km0 >> row) & 1) != 0) & (pos0 <= start_pos + r0 + row);
          const bool v1 = (pos1 >= 0) & (row < rows) & (((km1 >> row) & 1) != 0) & (pos1 <= start_pos + r0 + row);
          score[m][k0] = v0 ? h0[z] * 0.0625f : -INFINITY;
          score[m][k1] = v1 ? h1[z] * 0.0625f : -INFINITY;
        }
      }
      StageBarrier();
      if (sm & QsaUnionTileMask(mt)) {
        const int part = lane & 3;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int m = mt * 16 + half * 8 + (lane >> 2);
          float maximum = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, score[m][part * 8 + i]);
          maximum = fmaxf(maximum, DppXor1F(maximum));
          maximum = fmaxf(maximum, DppXor2F(maximum));
          const float old_max = maxima[m];
          const float new_max = fmaxf(old_max, maximum);
          const float base_m = (new_max == -INFINITY) ? 0.0f : new_max;
          float sum = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int col = part * 8 + i;
            const float p = __expf(score[m][col] - base_m);
            phi[m][col] = static_cast<_Float16>(p);
            sum += p;
          }
          sum += DppXor1F(sum);
          sum += DppXor2F(sum);
          if (part == 0) {
            const float s_fac = (old_max == -INFINITY) ? 0.0f : __expf(old_max - base_m);
            maxima[m] = new_max;
            scale[m] = s_fac;
            sums[m] = sums[m] * s_fac + sum;
          }
        }
      }
      StageBarrier();
      pv(s);
      StageBarrier();
    }
  }

  // Epilogue: normalize by sums[m] and apply sigmoid output gate directly to float out_ptr
#pragma unroll
  for (int m4 = 0; m4 < kUnion8MTiles; ++m4) {
#pragma unroll
    for (int d2 = 0; d2 < 2; ++d2) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = m4 * 16 + FragmentRow(z);
        const int row = m / kGqa;
        const int head = m % kGqa;
        const int d = wave * 32 + d2 * 16 + (lane & 15);
        if (row < rows) {
          const float denom = sums[m];
          const std::size_t idx = (static_cast<std::size_t>(r0 + row) * kQHeads + g * kGqa + head) * kHeadDim + d;
          float val = (denom > 0.0f) ? (out[m4][d2][z] / denom) : 0.0f;
          if (gate_ptr != nullptr) {
            val *= SigmoidF(gate_ptr[idx]);
          }
          out_ptr[idx] = val;
        }
      }
    }
  }
#endif
}

}  // namespace

std::size_t QsaUnion8ScratchBytes(std::uint32_t n_tokens) {
  const std::size_t tiles = (static_cast<std::size_t>(n_tokens) + kUnion8Rows - 1) / kUnion8Rows;
  // Align list region to 16 bytes; count region immediately follows.
  return tiles * (kUnion8Cap + 1) * sizeof(int);
}

bool LaunchQsaUnion8Attention(
    const float* q, const float* gate,
    const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, void* scratch, std::size_t scratch_bytes,
    std::uint32_t n_tokens, std::uint32_t start_pos,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, hipStream_t stream) {
  if (heads != kQHeads || kv_heads != kKvHeads || d != kHeadDim || ratio != kRatio ||
      mask == nullptr || n_tokens <= 4 || scratch == nullptr) {
    return false;
  }
  const std::uint64_t end = static_cast<std::uint64_t>(start_pos) + n_tokens;
  // Ensure end * 1024 fits in uint32_t for buffer resource bounds and block index fits in 24 bits.
  if (end >= (1ULL << 21)) return false;
  const std::uint64_t live_blocks = (end + kRatio - 1) / kRatio;
  if ((live_blocks + 31) / 32 > mask_words) return false;
  if (scratch_bytes < QsaUnion8ScratchBytes(n_tokens)) return false;

  const std::uint32_t tiles = (n_tokens + kUnion8Rows - 1) / kUnion8Rows;
  int* list_base = static_cast<int*>(scratch);
  int* count_ptr = list_base + static_cast<std::size_t>(tiles) * kUnion8Cap;

  hipLaunchKernelGGL(
      QsaUnionBuild8BitmaskKernel, dim3(tiles), dim3(256), 0, stream,
      mask, mask_words, list_base, count_ptr, n_tokens, start_pos);
  hipLaunchKernelGGL(
      QsaUnionStage8Kernel, dim3(kKvHeads, tiles), dim3(256), 0, stream,
      q, gate, k_cache, v_cache, out, list_base, count_ptr,
      static_cast<int>(n_tokens), static_cast<int>(start_pos));
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::flash_next_iq::rocm
