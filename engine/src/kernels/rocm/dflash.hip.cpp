// tobu (TOB-71): siehe dflash_kernels.hpp. Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code; Rechenweg nach der
// Modellbeschreibung in z-lab/dflash (MIT) und llama.cpp (MIT). Jeder Thread schreibt genau seine eigenen Ausgaben
// (keine Barrieren, kein gemeinsamer Speicher).
#include "kernels/rocm/dflash_kernels.hpp"

#include <cmath>
#include <cstddef>

namespace gufo::models::flash_next_iq::rocm::dflash_kernels {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr float kMasked = -1e30f;

__device__ std::uint32_t Index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void MeanKernel(const float* res, float* out, std::uint32_t rows, std::uint32_t streams,
                           std::uint32_t hidden) {
  const std::uint32_t n = Index();
  if (n >= rows * hidden)
    return;
  const std::size_t t = n / hidden, i = n % hidden;
  float sum = 0.0f;
  for (std::uint32_t s = 0; s < streams; ++s)
    sum += res[(t * streams + s) * hidden + i];
  out[n] = sum / static_cast<float>(streams);
}

__global__ void HoldKernel(const float* taps, float* hold, std::uint32_t tap_stride, std::uint32_t hold_stride,
                           std::uint32_t at, std::uint32_t count, std::uint32_t rows, std::uint32_t hidden) {
  const std::uint32_t n = Index(), per = rows * hidden;
  if (n >= count * per)
    return;
  const std::size_t t = n / per, i = n % per;
  hold[(t * hold_stride + at) * hidden + i] = taps[t * tap_stride * hidden + i];
}

__global__ void AddKernel(float* acc, const float* x, std::uint32_t count) {
  const std::uint32_t n = Index();
  if (n < count)
    acc[n] += x[n];
}

__global__ void ConvKernel(const float* x, const float* dyn, const float* base, float* out, std::uint32_t side,
                           std::uint32_t rows, std::uint32_t hidden, std::uint32_t group) {
  const std::uint32_t n = Index();
  if (n >= rows * hidden)
    return;
  const std::uint32_t t = n / hidden, i = n % hidden, groups = hidden / group, g = i / group;
  const float* d = dyn + (std::size_t{t} * 4 + side * 2) * groups;
  const float* b = base + std::size_t{side} * 2 * hidden;
  float v = x[n] * (b[i] + d[g]);
  if (t > 0)
    v += x[n - hidden] * (b[hidden + i] + d[groups + g]);
  out[n] = v;
}

__global__ void RopeKernel(float* x, const float* inv_freq, std::uint32_t pos0, std::uint32_t rows,
                           std::uint32_t heads, std::uint32_t dim) {
  const std::uint32_t n = Index(), half = dim / 2;
  if (n >= rows * heads * half)
    return;
  const std::uint32_t i = n % half, rh = n / half;
  float* v = x + std::size_t{rh} * dim;
  const float a = static_cast<float>(pos0 + rh / heads) * inv_freq[i];
  const float c = cosf(a), s = sinf(a);
  const float p = v[i], q = v[half + i];
  v[i] = p * c - q * s;
  v[half + i] = q * c + p * s;
}

__global__ void RopeCtrlKernel(float* x, const float* inv_freq, const DraftControl* ctrl, std::uint32_t rows,
                               std::uint32_t heads, std::uint32_t dim) {
  const std::uint32_t n = Index(), half = dim / 2;
  if (n >= rows * heads * half)
    return;
  const std::uint32_t pos0 = ctrl->end;
  const std::uint32_t i = n % half, rh = n / half;
  float* v = x + std::size_t{rh} * dim;
  const float a = static_cast<float>(pos0 + rh / heads) * inv_freq[i];
  const float c = cosf(a), s = sinf(a);
  const float p = v[i], q = v[half + i];
  v[i] = p * c - q * s;
  v[half + i] = q * c + p * s;
}

// k_ring-Lage: k_ring[(kv * dim + d) * KeyRingPitch(window) + platz] (vermeidet 4-KB-L0V-Aliasing auf RDNA 3.5).
// v_ring-Lage: v_ring[platz * (kv_heads * dim) + kv * dim + d] (AttendPart liest benachbarte d-Spuren zusammenhängend,
// vermeidet 4-KB-L0V-Cache-Set-Konflikte bei window=2048 auf RDNA 3.5).
__global__ void StoreKernel(const float* k, const float* v, __half* k_ring, __half* v_ring, std::uint32_t pos0,
                            std::uint32_t rows, std::uint32_t dim, std::uint32_t window) {
  const std::uint32_t n = Index();
  if (n >= rows * dim)
    return;
  const std::uint32_t col = n % dim;
  const std::uint32_t slot = (pos0 + n / dim) % window;
  const std::size_t kpitch = KeyRingPitch(window);
  k_ring[std::size_t{col} * kpitch + slot] = __float2half(k[n]);
  v_ring[std::size_t{slot} * dim + col] = __float2half(v[n]);
}

/// Ein Thread je (Zeile, KV-Kopf, Platz): liest den Schlüssel einmal und bewertet ihn für alle Köpfe der Gruppe.
template <std::uint32_t kGroup>
__global__ void ScoreRingKernel(const float* q, const __half* k_ring, float* score, Window w, std::uint32_t slots,
                                std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim,
                                float scale) {
  const std::uint32_t n = Index(), keys = slots + rows, group = kGroup ? kGroup : (heads / kv_heads);
  if (n >= rows * kv_heads * slots)
    return;
  const std::uint32_t key = n % slots, kv = (n / slots) % kv_heads, row = n / slots / kv_heads;
  float* out = score + std::size_t{row * heads + kv * group} * keys + key;
  // Platz `key` hält die größte Position < end mit Position % window == key.
  const std::uint32_t last = w.end - 1;
  const std::uint32_t last_slot = last % w.window;
  const std::uint32_t age = last_slot >= key ? last_slot - key : last_slot + w.window - key;
  const bool seen = age <= last && last - age >= w.lo && w.end + row - (last - age) < w.window;
  constexpr std::uint32_t kG = kGroup ? kGroup : kMaxGroup;
  if (!seen) {
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      out[std::size_t{g} * keys] = kMasked;
    }
    return;
  }
  const float* query = q + std::size_t{row * heads + kv * group} * dim;
  const std::size_t kpitch = KeyRingPitch(w.window);
  const __half* kr = k_ring + std::size_t{kv} * dim * kpitch + key;
  float dot[kG] = {};
  for (std::uint32_t d = 0; d < dim; ++d) {
    const float x = __half2float(kr[std::size_t{d} * kpitch]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      dot[g] += query[g * dim + d] * x;
    }
  }
#pragma unroll
  for (std::uint32_t g = 0; g < kG; ++g) {
    if constexpr (kGroup == 0)
      if (g >= group) break;
    out[std::size_t{g} * keys] = dot[g] * scale;
  }
}

/// Die `rows` Schlüssel des Blocks selbst (hinter den Ring-Plätzen): ein Thread je (Zeile, Kopf, Blockzeile).
__global__ void ScoreBlockKernel(const float* q, const float* k_block, float* score, std::uint32_t slots,
                                 std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim,
                                 float scale, bool causal) {
  const std::uint32_t n = Index(), keys = slots + rows;
  if (n >= rows * heads * rows)
    return;
  const std::uint32_t key = n % rows, rh = n / rows, row = rh / heads;
  if (causal && key > row) {
    score[std::size_t{rh} * keys + slots + key] = kMasked;
    return;
  }
  const std::uint32_t kv = (rh % heads) / (heads / kv_heads);
  const float* query = q + std::size_t{rh} * dim;
  const float* kb = k_block + (std::size_t{key} * kv_heads + kv) * dim;
  float dot = 0.0f;
  for (std::uint32_t d = 0; d < dim; ++d)
    dot += query[d] * kb[d];
  score[std::size_t{rh} * keys + slots + key] = dot * scale;
}

// softmax je (Zeile, Kopf) einmal statt je Ausgabewert, in zwei Schritten ohne Barrieren: jede Zeile ist in kSoftLanes
// Spuren geteilt (Schlüssel % kSoftLanes), ein Thread je Spur. Erst das Maximum je Spur, dann exp(score - Maximum der
// Zeile) am Platz und die Summe je Spur. Geteilt wird erst in AttendKernel.
__global__ void SoftMaxKernel(const float* score, float* top_part, std::uint32_t lines, std::uint32_t keys) {
  const std::uint32_t n = Index();
  if (n >= lines * kSoftLanes)
    return;
  const float* sc = score + std::size_t{n / kSoftLanes} * keys;
  float top = kMasked;
  for (std::uint32_t k = n % kSoftLanes; k < keys; k += kSoftLanes)
    top = fmaxf(top, sc[k]);
  top_part[n] = top;
}

__global__ void SoftExpKernel(float* score, const float* top_part, float* sum_part, std::uint32_t lines,
                              std::uint32_t keys) {
  const std::uint32_t n = Index();
  if (n >= lines * kSoftLanes)
    return;
  const std::uint32_t line = n / kSoftLanes;
  float* sc = score + std::size_t{line} * keys;
  float top = kMasked;
  for (std::uint32_t l = 0; l < kSoftLanes; ++l)
    top = fmaxf(top, top_part[line * kSoftLanes + l]);
  float sum = 0.0f;
  for (std::uint32_t k = n % kSoftLanes; k < keys; k += kSoftLanes) {
    const float p = sc[k] <= 0.5f * kMasked ? 0.0f : expf(sc[k] - top);  // unsichtbare Schlüssel: Gewicht 0
    sc[k] = p;
    sum += p;
  }
  sum_part[n] = sum;
}

/// 2-Pass-Split-K Attend (barrierenfrei, 1D-Grid, coalesced v_ring[slot][kv][d], VGPR-Akkumulatoren).
template <std::uint32_t kGroup>
__global__ void AttendPartKernel(const float* weight, const __half* v_ring, float* acc_part, std::uint32_t slots,
                                 std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim) {
  const std::uint32_t n = Index();
  if (slots == 0 || n >= rows * kv_heads * kAttendSplits * dim)
    return;
  const std::uint32_t d = n % dim;
  const std::uint32_t tmp = n / dim;
  const std::uint32_t split = tmp % kAttendSplits;
  const std::uint32_t rk = tmp / kAttendSplits;
  const std::uint32_t kv = rk % kv_heads;
  const std::uint32_t row = rk / kv_heads;
  const std::uint32_t chunk = (slots + kAttendSplits - 1) / kAttendSplits;
  const std::uint32_t k0 = split * chunk;
  if (k0 >= slots)
    return;
  const std::uint32_t k1 = k0 + chunk < slots ? k0 + chunk : slots;
  const std::uint32_t keys = slots + rows;
  const std::uint32_t group = kGroup ? kGroup : (heads / kv_heads);
  const std::uint32_t line0 = row * heads + kv * group;
  const float* w = weight + std::size_t{line0} * keys;
  const std::size_t kv_stride = std::size_t{kv_heads} * dim;
  const __half* vr = v_ring + std::size_t{kv} * dim + d;
  constexpr std::uint32_t kG = kGroup ? kGroup : kMaxGroup;
  float acc[kG] = {};
  std::uint32_t k = k0;
  for (; k + 4 <= k1; k += 4) {
    const float x0 = __half2float(vr[std::size_t{k} * kv_stride]);
    const float x1 = __half2float(vr[std::size_t{k + 1} * kv_stride]);
    const float x2 = __half2float(vr[std::size_t{k + 2} * kv_stride]);
    const float x3 = __half2float(vr[std::size_t{k + 3} * kv_stride]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      const float* wg = w + std::size_t{g} * keys + k;
      acc[g] += wg[0] * x0 + wg[1] * x1 + wg[2] * x2 + wg[3] * x3;
    }
  }
  for (; k < k1; ++k) {
    const float x = __half2float(vr[std::size_t{k} * kv_stride]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      acc[g] += w[std::size_t{g} * keys + k] * x;
    }
  }
#pragma unroll
  for (std::uint32_t g = 0; g < kG; ++g) {
    if constexpr (kGroup == 0)
      if (g >= group) break;
    acc_part[(std::size_t{line0 + g} * kAttendSplits + split) * dim + d] = acc[g];
  }
}

__global__ void AttendReduceKernel(const float* weight, const float* sum_part, const float* acc_part,
                                   const float* v_block, float* out, std::uint32_t slots, std::uint32_t rows,
                                   std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim) {
  const std::uint32_t n = Index();
  if (n >= rows * heads * dim)
    return;
  const std::uint32_t d = n % dim, line = n / dim;
  const std::uint32_t kv = (line % heads) / (heads / kv_heads);
  const std::uint32_t keys = slots + rows;
  float acc = 0.0f;
  if (slots != 0) {
    const std::uint32_t chunk = (slots + kAttendSplits - 1) / kAttendSplits;
    const std::uint32_t active = (slots + chunk - 1) / chunk;
    const float* ap = acc_part + std::size_t{line} * kAttendSplits * dim + d;
    for (std::uint32_t s = 0; s < active; ++s)
      acc += ap[std::size_t{s} * dim];
  }
  const float* wb = weight + std::size_t{line} * keys + slots;
  const float* vb = v_block + std::size_t{kv} * dim + d;
  const std::size_t kv_stride = std::size_t{kv_heads} * dim;
  for (std::uint32_t k = 0; k < rows; ++k)
    acc += wb[k] * vb[std::size_t{k} * kv_stride];
  float sum = 0.0f;
  const float* sp = sum_part + std::size_t{line} * kSoftLanes;
  for (std::uint32_t l = 0; l < kSoftLanes; ++l)
    sum += sp[l];
  out[n] = acc / sum;
}

template <std::uint32_t kGroup>
__global__ void ScoreRingCtrlKernel(const float* q, const __half* k_ring, float* score, const DraftControl* ctrl,
                                    std::uint32_t window, std::uint32_t rows, std::uint32_t heads,
                                    std::uint32_t kv_heads, std::uint32_t dim, float scale) {
  const std::uint32_t slots = ctrl->slots;
  const std::uint32_t n = Index(), keys = slots + rows, group = kGroup ? kGroup : (heads / kv_heads);
  if (slots == 0 || n >= rows * kv_heads * slots)
    return;
  const std::uint32_t key = n % slots, kv = (n / slots) % kv_heads, row = n / slots / kv_heads;
  float* out = score + std::size_t{row * heads + kv * group} * keys + key;
  const std::uint32_t lo = ctrl->lo, end = ctrl->end;
  const std::uint32_t last = end - 1;
  const std::uint32_t last_slot = last % window;
  const std::uint32_t age = last_slot >= key ? last_slot - key : last_slot + window - key;
  const bool seen = age <= last && last - age >= lo && end + row - (last - age) < window;
  constexpr std::uint32_t kG = kGroup ? kGroup : kMaxGroup;
  if (!seen) {
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      out[std::size_t{g} * keys] = kMasked;
    }
    return;
  }
  const float* query = q + std::size_t{row * heads + kv * group} * dim;
  const std::size_t kpitch = KeyRingPitch(window);
  const __half* kr = k_ring + std::size_t{kv} * dim * kpitch + key;
  float dot[kG] = {};
  for (std::uint32_t d = 0; d < dim; ++d) {
    const float x = __half2float(kr[std::size_t{d} * kpitch]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      dot[g] += query[g * dim + d] * x;
    }
  }
#pragma unroll
  for (std::uint32_t g = 0; g < kG; ++g) {
    if constexpr (kGroup == 0)
      if (g >= group) break;
    out[std::size_t{g} * keys] = dot[g] * scale;
  }
}

__global__ void ScoreBlockCtrlKernel(const float* q, const float* k_block, float* score, const DraftControl* ctrl,
                                     std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
                                     std::uint32_t dim, float scale, bool causal) {
  const std::uint32_t slots = ctrl->slots;
  const std::uint32_t n = Index(), keys = slots + rows;
  if (n >= rows * heads * rows)
    return;
  const std::uint32_t key = n % rows, rh = n / rows, row = rh / heads;
  if (causal && key > row) {
    score[std::size_t{rh} * keys + slots + key] = kMasked;
    return;
  }
  const std::uint32_t kv = (rh % heads) / (heads / kv_heads);
  const float* query = q + std::size_t{rh} * dim;
  const float* kb = k_block + (std::size_t{key} * kv_heads + kv) * dim;
  float dot = 0.0f;
  for (std::uint32_t d = 0; d < dim; ++d)
    dot += query[d] * kb[d];
  score[std::size_t{rh} * keys + slots + key] = dot * scale;
}

__global__ void SoftMaxCtrlKernel(const float* score, float* top_part, const DraftControl* ctrl, std::uint32_t rows,
                                  std::uint32_t lines) {
  const std::uint32_t n = Index();
  if (n >= lines * kSoftLanes)
    return;
  const std::uint32_t keys = ctrl->slots + rows;
  const float* sc = score + std::size_t{n / kSoftLanes} * keys;
  float top = kMasked;
  for (std::uint32_t k = n % kSoftLanes; k < keys; k += kSoftLanes)
    top = fmaxf(top, sc[k]);
  top_part[n] = top;
}

__global__ void SoftExpCtrlKernel(float* score, const float* top_part, float* sum_part, const DraftControl* ctrl,
                                  std::uint32_t rows, std::uint32_t lines) {
  const std::uint32_t n = Index();
  if (n >= lines * kSoftLanes)
    return;
  const std::uint32_t keys = ctrl->slots + rows;
  const std::uint32_t line = n / kSoftLanes;
  float* sc = score + std::size_t{line} * keys;
  float top = kMasked;
  for (std::uint32_t l = 0; l < kSoftLanes; ++l)
    top = fmaxf(top, top_part[line * kSoftLanes + l]);
  float sum = 0.0f;
  for (std::uint32_t k = n % kSoftLanes; k < keys; k += kSoftLanes) {
    const float p = sc[k] <= 0.5f * kMasked ? 0.0f : expf(sc[k] - top);
    sc[k] = p;
    sum += p;
  }
  sum_part[n] = sum;
}

template <std::uint32_t kGroup>
__global__ void AttendPartCtrlKernel(const float* weight, const __half* v_ring, float* acc_part,
                                     const DraftControl* ctrl, std::uint32_t rows, std::uint32_t heads,
                                     std::uint32_t kv_heads, std::uint32_t dim) {
  const std::uint32_t slots = ctrl->slots;
  const std::uint32_t n = Index();
  if (slots == 0 || n >= rows * kv_heads * kAttendSplits * dim)
    return;
  const std::uint32_t d = n % dim;
  const std::uint32_t tmp = n / dim;
  const std::uint32_t split = tmp % kAttendSplits;
  const std::uint32_t rk = tmp / kAttendSplits;
  const std::uint32_t kv = rk % kv_heads;
  const std::uint32_t row = rk / kv_heads;
  const std::uint32_t chunk = (slots + kAttendSplits - 1) / kAttendSplits;
  const std::uint32_t k0 = split * chunk;
  if (k0 >= slots)
    return;
  const std::uint32_t k1 = k0 + chunk < slots ? k0 + chunk : slots;
  const std::uint32_t keys = slots + rows;
  const std::uint32_t group = kGroup ? kGroup : (heads / kv_heads);
  const std::uint32_t line0 = row * heads + kv * group;
  const float* w = weight + std::size_t{line0} * keys;
  const std::size_t kv_stride = std::size_t{kv_heads} * dim;
  const __half* vr = v_ring + std::size_t{kv} * dim + d;
  constexpr std::uint32_t kG = kGroup ? kGroup : kMaxGroup;
  float acc[kG] = {};
  std::uint32_t k = k0;
  for (; k + 4 <= k1; k += 4) {
    const float x0 = __half2float(vr[std::size_t{k} * kv_stride]);
    const float x1 = __half2float(vr[std::size_t{k + 1} * kv_stride]);
    const float x2 = __half2float(vr[std::size_t{k + 2} * kv_stride]);
    const float x3 = __half2float(vr[std::size_t{k + 3} * kv_stride]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      const float* wg = w + std::size_t{g} * keys + k;
      acc[g] += wg[0] * x0 + wg[1] * x1 + wg[2] * x2 + wg[3] * x3;
    }
  }
  for (; k < k1; ++k) {
    const float x = __half2float(vr[std::size_t{k} * kv_stride]);
#pragma unroll
    for (std::uint32_t g = 0; g < kG; ++g) {
      if constexpr (kGroup == 0)
        if (g >= group) break;
      acc[g] += w[std::size_t{g} * keys + k] * x;
    }
  }
#pragma unroll
  for (std::uint32_t g = 0; g < kG; ++g) {
    if constexpr (kGroup == 0)
      if (g >= group) break;
    acc_part[(std::size_t{line0 + g} * kAttendSplits + split) * dim + d] = acc[g];
  }
}

__global__ void AttendReduceCtrlKernel(const float* weight, const float* sum_part, const float* acc_part,
                                       const float* v_block, float* out, const DraftControl* ctrl, std::uint32_t rows,
                                       std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim) {
  const std::uint32_t n = Index();
  if (n >= rows * heads * dim)
    return;
  const std::uint32_t slots = ctrl->slots;
  const std::uint32_t d = n % dim, line = n / dim;
  const std::uint32_t kv = (line % heads) / (heads / kv_heads);
  const std::uint32_t keys = slots + rows;
  float acc = 0.0f;
  if (slots != 0) {
    const std::uint32_t chunk = (slots + kAttendSplits - 1) / kAttendSplits;
    const std::uint32_t active = (slots + chunk - 1) / chunk;
    const float* ap = acc_part + std::size_t{line} * kAttendSplits * dim + d;
    for (std::uint32_t s = 0; s < active; ++s)
      acc += ap[std::size_t{s} * dim];
  }
  const float* wb = weight + std::size_t{line} * keys + slots;
  const float* vb = v_block + std::size_t{kv} * dim + d;
  const std::size_t kv_stride = std::size_t{kv_heads} * dim;
  for (std::uint32_t k = 0; k < rows; ++k)
    acc += wb[k] * vb[std::size_t{k} * kv_stride];
  float sum = 0.0f;
  const float* sp = sum_part + std::size_t{line} * kSoftLanes;
  for (std::uint32_t l = 0; l < kSoftLanes; ++l)
    sum += sp[l];
  out[n] = acc / sum;
}

/// 2-Pass barrierenfreies TopK mit reinen VGPR-Registern (volle CU-Auslastung auf 40 CUs).
__global__ void TopKPartKernel(const float* logits, dflash::Candidate* scratch, std::uint32_t rows,
                               std::uint32_t vocab) {
  const std::uint32_t n = Index();
  if (n >= rows * kTopPartLanes)
    return;
  const std::uint32_t lane = n % kTopPartLanes;
  const std::uint32_t r = n / kTopPartLanes;
  const float* row = logits + std::size_t{r} * vocab;
  float v[kTopK];
  std::int32_t id[kTopK];
#pragma unroll
  for (std::uint32_t k = 0; k < kTopK; ++k) {
    v[k] = -INFINITY;
    id[k] = -1;
  }
  float min_v = -INFINITY;
  std::uint32_t low = 0;
  std::int32_t low_id = -1;
  for (std::uint32_t t = lane; t < vocab; t += kTopPartLanes) {
    const float x = row[t];
    if (!std::isfinite(x) || !(x > min_v))
      continue;
#pragma unroll
    for (std::uint32_t k = 0; k < kTopK; ++k) {
      if (k == low) {
        v[k] = x;
        id[k] = static_cast<std::int32_t>(t);
      }
    }
    min_v = v[0];
    low = 0;
    low_id = id[0];
#pragma unroll
    for (std::uint32_t k = 1; k < kTopK; ++k) {
      if (v[k] < min_v || (v[k] == min_v && (id[k] < 0 || (low_id >= 0 && id[k] > low_id)))) {
        min_v = v[k];
        low = k;
        low_id = id[k];
      }
    }
  }
#pragma unroll
  for (std::uint32_t k = 0; k < kTopK; ++k)
    scratch[(std::size_t{r} * kTopK + k) * kTopPartLanes + lane] =
        id[k] >= 0 ? dflash::Candidate{v[k], id[k]} : dflash::Candidate{kMasked, -1};
}

__global__ void TopKReduceKernel(const dflash::Candidate* scratch, dflash::Candidate* out, std::uint32_t rows) {
  const std::uint32_t n = Index();
  if (n >= rows * kTopLanes)
    return;
  const std::uint32_t out_lane = n % kTopLanes;
  const std::uint32_t r = n / kTopLanes;
  float v[kTopK];
  std::int32_t id[kTopK];
#pragma unroll
  for (std::uint32_t k = 0; k < kTopK; ++k) {
    v[k] = -INFINITY;
    id[k] = -1;
  }
  float min_v = -INFINITY;
  std::uint32_t low = 0;
  std::int32_t low_id = -1;
  for (std::uint32_t s = 0; s < kTopK; ++s) {
    const dflash::Candidate* slice = scratch + (std::size_t{r} * kTopK + s) * kTopPartLanes;
    for (std::uint32_t p = out_lane; p < kTopPartLanes; p += kTopLanes) {
      const dflash::Candidate c = slice[p];
      if (c.id < 0 || !std::isfinite(c.logit))
        continue;
      if (!(c.logit > min_v || (c.logit == min_v && (low_id < 0 || c.id < low_id))))
        continue;
#pragma unroll
      for (std::uint32_t k = 0; k < kTopK; ++k) {
        if (k == low) {
          v[k] = c.logit;
          id[k] = c.id;
        }
      }
      min_v = v[0];
      low = 0;
      low_id = id[0];
#pragma unroll
      for (std::uint32_t k = 1; k < kTopK; ++k) {
        if (v[k] < min_v || (v[k] == min_v && (id[k] < 0 || (low_id >= 0 && id[k] > low_id)))) {
          min_v = v[k];
          low = k;
          low_id = id[k];
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t k = 0; k < kTopK; ++k)
    out[(std::size_t{r} * kTopK + k) * kTopLanes + out_lane] =
        id[k] >= 0 ? dflash::Candidate{v[k], id[k]} : dflash::Candidate{kMasked, -1};
}

dim3 Grid(std::size_t count, std::uint32_t threads = kThreads) {
  return dim3(static_cast<std::uint32_t>((count + threads - 1) / threads));
}

}  // namespace

void MeanStreams(const float* res, float* out, std::uint32_t rows, std::uint32_t streams, std::uint32_t hidden,
                 hipStream_t stream) {
  hipLaunchKernelGGL(MeanKernel, Grid(std::size_t{rows} * hidden), dim3(kThreads), 0, stream, res, out, rows, streams,
                     hidden);
}
void HoldTaps(const float* taps, float* hold, std::uint32_t tap_stride, std::uint32_t hold_stride, std::uint32_t at,
              std::uint32_t count, std::uint32_t rows, std::uint32_t hidden, hipStream_t stream) {
  hipLaunchKernelGGL(HoldKernel, Grid(std::size_t{count} * rows * hidden), dim3(kThreads), 0, stream, taps, hold,
                     tap_stride, hold_stride, at, count, rows, hidden);
}
void AddInto(float* acc, const float* x, std::uint32_t count, hipStream_t stream) {
  hipLaunchKernelGGL(AddKernel, Grid(count), dim3(kThreads), 0, stream, acc, x, count);
}
void Conv(const float* x, const float* dyn, const float* base, float* out, std::uint32_t side, std::uint32_t rows,
          std::uint32_t hidden, std::uint32_t group, hipStream_t stream) {
  hipLaunchKernelGGL(ConvKernel, Grid(std::size_t{rows} * hidden), dim3(kThreads), 0, stream, x, dyn, base, out, side,
                     rows, hidden, group);
}
void Rope(float* x, const float* inv_freq, std::uint32_t pos0, std::uint32_t rows, std::uint32_t heads,
          std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(RopeKernel, Grid(std::size_t{rows} * heads * (dim / 2)), dim3(kThreads), 0, stream, x, inv_freq,
                     pos0, rows, heads, dim);
}
void RopeCtrl(float* x, const float* inv_freq, const DraftControl* ctrl, std::uint32_t rows, std::uint32_t heads,
              std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(RopeCtrlKernel, Grid(std::size_t{rows} * heads * (dim / 2)), dim3(kThreads), 0, stream, x,
                     inv_freq, ctrl, rows, heads, dim);
}
void StoreKv(const float* k, const float* v, __half* k_ring, __half* v_ring, std::uint32_t pos0, std::uint32_t rows,
             std::uint32_t dim, std::uint32_t window, hipStream_t stream) {
  hipLaunchKernelGGL(StoreKernel, Grid(std::size_t{rows} * dim), dim3(kThreads), 0, stream, k, v, k_ring, v_ring, pos0,
                     rows, dim, window);
}
void Scores(const float* q, const __half* k_ring, const float* k_block, float* score, Window w, std::uint32_t slots,
            std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim, hipStream_t stream,
            bool causal) {
  const float scale = 1.0f / sqrtf(static_cast<float>(dim));
  if (slots != 0) {
    const dim3 grid = Grid(std::size_t{rows} * kv_heads * slots);
    const std::uint32_t g = heads / kv_heads;
    if (g == 12)
      hipLaunchKernelGGL((ScoreRingKernel<12>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
    else if (g == 8)
      hipLaunchKernelGGL((ScoreRingKernel<8>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
    else if (g == 4)
      hipLaunchKernelGGL((ScoreRingKernel<4>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
    else if (g == 2)
      hipLaunchKernelGGL((ScoreRingKernel<2>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
    else if (g == 1)
      hipLaunchKernelGGL((ScoreRingKernel<1>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
    else
      hipLaunchKernelGGL((ScoreRingKernel<0>), grid, dim3(kThreads), 0, stream, q, k_ring, score, w, slots, rows, heads, kv_heads, dim, scale);
  }
  hipLaunchKernelGGL(ScoreBlockKernel, Grid(std::size_t{rows} * heads * rows), dim3(kThreads), 0, stream, q, k_block,
                     score, slots, rows, heads, kv_heads, dim, scale, causal);
}
void ScoresCtrl(const float* q, const __half* k_ring, const float* k_block, float* score, const DraftControl* ctrl,
                std::uint32_t window, std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t dim, hipStream_t stream, bool causal) {
  const float scale = 1.0f / sqrtf(static_cast<float>(dim));
  const dim3 grid = Grid(std::size_t{rows} * kv_heads * window);
  const std::uint32_t g = heads / kv_heads;
  if (g == 12)
    hipLaunchKernelGGL((ScoreRingCtrlKernel<12>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  else if (g == 8)
    hipLaunchKernelGGL((ScoreRingCtrlKernel<8>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  else if (g == 4)
    hipLaunchKernelGGL((ScoreRingCtrlKernel<4>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  else if (g == 2)
    hipLaunchKernelGGL((ScoreRingCtrlKernel<2>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  else if (g == 1)
    hipLaunchKernelGGL((ScoreRingCtrlKernel<1>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  else
    hipLaunchKernelGGL((ScoreRingCtrlKernel<0>), grid, dim3(kThreads), 0, stream, q, k_ring, score, ctrl, window, rows, heads, kv_heads, dim, scale);
  hipLaunchKernelGGL(ScoreBlockCtrlKernel, Grid(std::size_t{rows} * heads * rows), dim3(kThreads), 0, stream, q,
                     k_block, score, ctrl, rows, heads, kv_heads, dim, scale, causal);
}
void Attend(float* score, float* parts, const __half* v_ring, const float* v_block, float* out, std::uint32_t slots,
            std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim, std::uint32_t,
            hipStream_t stream) {
  const std::uint32_t lines = rows * heads, keys = slots + rows;
  float* sums = parts + std::size_t{lines} * kSoftLanes;
  float* acc_part = parts + std::size_t{lines} * (2 * kSoftLanes);
  const dim3 sgrid = Grid(std::size_t{lines} * kSoftLanes);
  hipLaunchKernelGGL(SoftMaxKernel, sgrid, dim3(kThreads), 0, stream, score, parts, lines, keys);
  hipLaunchKernelGGL(SoftExpKernel, sgrid, dim3(kThreads), 0, stream, score, parts, sums, lines, keys);
  if (slots != 0) {
    const dim3 pgrid = Grid(std::size_t{rows} * kv_heads * kAttendSplits * dim, 128);
    const std::uint32_t g = heads / kv_heads;
    if (g == 12)
      hipLaunchKernelGGL((AttendPartKernel<12>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
    else if (g == 8)
      hipLaunchKernelGGL((AttendPartKernel<8>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
    else if (g == 4)
      hipLaunchKernelGGL((AttendPartKernel<4>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
    else if (g == 2)
      hipLaunchKernelGGL((AttendPartKernel<2>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
    else if (g == 1)
      hipLaunchKernelGGL((AttendPartKernel<1>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
    else
      hipLaunchKernelGGL((AttendPartKernel<0>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, slots, rows, heads, kv_heads, dim);
  }
  hipLaunchKernelGGL(AttendReduceKernel, Grid(std::size_t{rows} * heads * dim, 128), dim3(128), 0, stream, score, sums,
                     acc_part, v_block, out, slots, rows, heads, kv_heads, dim);
}
void AttendCtrl(float* score, float* parts, const __half* v_ring, const float* v_block, float* out,
                const DraftControl* ctrl, std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t dim, std::uint32_t, hipStream_t stream) {
  const std::uint32_t lines = rows * heads;
  float* sums = parts + std::size_t{lines} * kSoftLanes;
  float* acc_part = parts + std::size_t{lines} * (2 * kSoftLanes);
  const dim3 sgrid = Grid(std::size_t{lines} * kSoftLanes);
  hipLaunchKernelGGL(SoftMaxCtrlKernel, sgrid, dim3(kThreads), 0, stream, score, parts, ctrl, rows, lines);
  hipLaunchKernelGGL(SoftExpCtrlKernel, sgrid, dim3(kThreads), 0, stream, score, parts, sums, ctrl, rows, lines);
  const dim3 pgrid = Grid(std::size_t{rows} * kv_heads * kAttendSplits * dim, 128);
  const std::uint32_t g = heads / kv_heads;
  if (g == 12)
    hipLaunchKernelGGL((AttendPartCtrlKernel<12>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  else if (g == 8)
    hipLaunchKernelGGL((AttendPartCtrlKernel<8>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  else if (g == 4)
    hipLaunchKernelGGL((AttendPartCtrlKernel<4>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  else if (g == 2)
    hipLaunchKernelGGL((AttendPartCtrlKernel<2>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  else if (g == 1)
    hipLaunchKernelGGL((AttendPartCtrlKernel<1>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  else
    hipLaunchKernelGGL((AttendPartCtrlKernel<0>), pgrid, dim3(128), 0, stream, score, v_ring, acc_part, ctrl, rows, heads, kv_heads, dim);
  hipLaunchKernelGGL(AttendReduceCtrlKernel, Grid(std::size_t{rows} * heads * dim, 128), dim3(128), 0, stream, score,
                     sums, acc_part, v_block, out, ctrl, rows, heads, kv_heads, dim);
}
void TopK(const float* logits, dflash::Candidate* scratch, dflash::Candidate* out, std::uint32_t rows,
          std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(TopKPartKernel, Grid(std::size_t{rows} * kTopPartLanes, 128), dim3(128), 0, stream, logits,
                     scratch, rows, vocab);
  hipLaunchKernelGGL(TopKReduceKernel, Grid(std::size_t{rows} * kTopLanes, 32), dim3(32), 0, stream, scratch, out, rows);
}

}  // namespace gufo::models::flash_next_iq::rocm::dflash_kernels
