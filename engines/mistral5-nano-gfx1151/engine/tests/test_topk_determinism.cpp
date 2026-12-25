// GPU determinism & CPU-reference parity test for streaming DSA Top-K (k_topk_select_merge_row).
// Catches cross-wave WAR races on sh_rem in select_bin_parallel across cached, uncached,
// multi-token, branched TreeFork, and heavy-tie distributions.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels.hpp"

using namespace tobu::nemo;

namespace {

void CheckHip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::fprintf(stderr, "[FAIL] HIP error in %s: %s\n", what, hipGetErrorString(err));
    std::exit(1);
  }
}

uint32_t FloatToOrderedU32(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

uint16_t FloatToFp16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant >> 13));
}

float SplitMixFloat(uint64_t& s) {
  s += 0x9E3779B97F4A7C15ULL;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return static_cast<float>(static_cast<int32_t>(z >> 40) - (1 << 23)) / static_cast<float>(1 << 23);
}

// Independent CPU reference for exact ascending Top-K indices matching k_topk_select_merge_row.
std::vector<int32_t> CpuRefTopK(const float* scores, int n_kv, int top_k) {
  struct Item {
    uint32_t key;
    int32_t idx;
  };
  std::vector<Item> items;
  items.reserve(static_cast<size_t>(n_kv));
  for (int i = 0; i < n_kv; ++i) {
    float v = scores[i];
    if (std::isfinite(v)) {
      items.push_back(Item{FloatToOrderedU32(v), i});
    }
  }
  std::vector<int32_t> out(static_cast<size_t>(top_k), -1);
  if (static_cast<int>(items.size()) <= top_k) {
    for (size_t i = 0; i < items.size(); ++i) out[i] = items[i].idx;
    return out;
  }
  // Exact descending score key, tie-breaking by ascending index (identical to radix eq_budget scan).
  std::nth_element(items.begin(), items.begin() + top_k, items.end(),
                   [](const Item& a, const Item& b) {
                     return (a.key != b.key) ? (a.key > b.key) : (a.idx < b.idx);
                   });
  out.resize(static_cast<size_t>(top_k));
  for (int i = 0; i < top_k; ++i) out[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].idx;
  std::sort(out.begin(), out.end());
  return out;
}

struct GpuBufs {
  DsaStreamScratch sc{};
  float* d_q = nullptr;
  uint16_t* d_k = nullptr;
  float* d_w = nullptr;
  float* d_ref_scores = nullptr;
  int32_t* d_ref_topk = nullptr;
  int32_t* d_out_topk = nullptr;
  hipStream_t stream = nullptr;

  void Alloc(int max_q, int max_kv, int top_k) {
    CheckHip(hipStreamCreate(&stream), "hipStreamCreate");
    CheckHip(hipMalloc(&sc.scores, static_cast<size_t>(DsaStreamScratch::kScoresCap) * sizeof(float)), "sc.scores");
    for (int i = 0; i < 2; ++i) {
      CheckHip(hipMalloc(&sc.keep_scores[i], static_cast<size_t>(DsaStreamScratch::kQBlk) * top_k * sizeof(float)), "sc.keep_scores");
      CheckHip(hipMalloc(&sc.keep_ids[i], static_cast<size_t>(DsaStreamScratch::kQBlk) * top_k * sizeof(int32_t)), "sc.keep_ids");
    }
    CheckHip(hipMalloc(&sc.split_hist, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * DsaStreamScratch::kTopKMaxSplit * DsaStreamScratch::kTopKRadixBin * sizeof(uint32_t)), "sc.split_hist");
    CheckHip(hipMalloc(&sc.split_cnt, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * DsaStreamScratch::kTopKMaxSplit * 2 * sizeof(uint32_t)), "sc.split_cnt");
    CheckHip(hipMalloc(&sc.split_state, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * 4 * sizeof(uint32_t)), "sc.split_state");
    CheckHip(hipMalloc(&d_q, static_cast<size_t>(max_q) * 4 * 128 * sizeof(float)), "d_q");
    CheckHip(hipMalloc(&d_k, static_cast<size_t>(max_kv) * 128 * sizeof(uint16_t)), "d_k");
    CheckHip(hipMalloc(&d_w, static_cast<size_t>(max_q) * 4 * sizeof(float)), "d_w");
    CheckHip(hipMalloc(&d_ref_scores, static_cast<size_t>(max_q) * max_kv * sizeof(float)), "d_ref_scores");
    CheckHip(hipMalloc(&d_ref_topk, static_cast<size_t>(max_q) * top_k * sizeof(int32_t)), "d_ref_topk");
    CheckHip(hipMalloc(&d_out_topk, static_cast<size_t>(max_q) * top_k * sizeof(int32_t)), "d_out_topk");
  }

  void Free() {
    if (d_out_topk) (void)hipFree(d_out_topk);
    if (d_ref_topk) (void)hipFree(d_ref_topk);
    if (d_ref_scores) (void)hipFree(d_ref_scores);
    if (d_w) (void)hipFree(d_w);
    if (d_k) (void)hipFree(d_k);
    if (d_q) (void)hipFree(d_q);
    if (sc.split_state) (void)hipFree(sc.split_state);
    if (sc.split_cnt) (void)hipFree(sc.split_cnt);
    if (sc.split_hist) (void)hipFree(sc.split_hist);
    for (int i = 0; i < 2; ++i) {
      if (sc.keep_ids[i]) (void)hipFree(sc.keep_ids[i]);
      if (sc.keep_scores[i]) (void)hipFree(sc.keep_scores[i]);
    }
    if (sc.scores) (void)hipFree(sc.scores);
    if (stream) (void)hipStreamDestroy(stream);
  }
};

void RunCase(GpuBufs& g, const char* name, int n_tokens, int pos_start, int top_k,
             int reps, uint64_t seed, bool tie_heavy, bool pos_bias, bool wide_mag,
             const TreeFork& fork) {
  const int n_kv = pos_start + n_tokens;
  const int n_heads = 4;
  const int idx_dim = 128;
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * idx_dim));

  std::vector<float> h_q(static_cast<size_t>(n_tokens) * n_heads * idx_dim);
  std::vector<uint16_t> h_k(static_cast<size_t>(n_kv) * idx_dim);
  std::vector<float> h_w(static_cast<size_t>(n_tokens) * n_heads);

  // Positive bias keeps >95% of ReLU indexer scores strictly positive; wide_mag spreads scores
  // across many exponents/mantissas so all 8 waves have non-empty histogram bins in passes 0..3.
  const float bias = pos_bias ? 0.35f : 0.0f;
  for (float& x : h_q) x = SplitMixFloat(seed) + bias;
  if (tie_heavy) {
    // Only 6 distinct key patterns -> forces massive score ties at the Top-K threshold.
    std::vector<uint16_t> patterns(6 * idx_dim);
    for (uint16_t& x : patterns) x = FloatToFp16(SplitMixFloat(seed) + bias);
    for (int ik = 0; ik < n_kv; ++ik) {
      int p = ik % 6;
      std::memcpy(&h_k[static_cast<size_t>(ik) * idx_dim], &patterns[static_cast<size_t>(p) * idx_dim],
                  static_cast<size_t>(idx_dim) * sizeof(uint16_t));
    }
  } else {
    for (int ik = 0; ik < n_kv; ++ik) {
      float k_scale = wide_mag ? std::exp(SplitMixFloat(seed) * 3.5f) : 1.0f;
      for (int d = 0; d < idx_dim; ++d) {
        h_k[static_cast<size_t>(ik) * idx_dim + d] = FloatToFp16((SplitMixFloat(seed) + bias) * k_scale);
      }
    }
  }
  for (float& x : h_w) x = 0.5f + std::fabs(SplitMixFloat(seed));

  CheckHip(hipMemcpyAsync(g.d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice, g.stream), "H2D q");
  CheckHip(hipMemcpyAsync(g.d_k, h_k.data(), h_k.size() * sizeof(uint16_t), hipMemcpyHostToDevice, g.stream), "H2D k");
  CheckHip(hipMemcpyAsync(g.d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice, g.stream), "H2D w");

  // Compute reference GPU scores (causal linear) and compare against CPU reference + LaunchTopKSelect.
  std::vector<std::vector<int32_t>> cpu_refs(static_cast<size_t>(n_tokens));
  std::vector<int32_t> ref_gpu_topk(static_cast<size_t>(n_tokens) * top_k);
  if (!fork.branched) {
    LaunchLightningIndexer(g.d_q, g.d_k, g.d_w, g.d_ref_scores, n_tokens, pos_start, n_kv,
                           n_heads, idx_dim, w_scale, g.stream);
    LaunchTopKSelect(g.d_ref_scores, g.d_ref_topk, n_tokens, n_kv, top_k, g.stream);
    std::vector<float> h_scores(static_cast<size_t>(n_tokens) * n_kv);
    CheckHip(hipMemcpyAsync(h_scores.data(), g.d_ref_scores, h_scores.size() * sizeof(float),
                            hipMemcpyDeviceToHost, g.stream), "D2H scores");
    CheckHip(hipMemcpyAsync(ref_gpu_topk.data(), g.d_ref_topk, ref_gpu_topk.size() * sizeof(int32_t),
                            hipMemcpyDeviceToHost, g.stream), "D2H ref_topk");
    CheckHip(hipStreamSynchronize(g.stream), "sync ref");
    for (int t = 0; t < n_tokens; ++t) {
      cpu_refs[static_cast<size_t>(t)] = CpuRefTopK(h_scores.data() + static_cast<size_t>(t) * n_kv, n_kv, top_k);
      // LaunchTopKSelect (k_topk_select_row) emits (> thresh) in Pass 1 then (== thresh) in Pass 2,
      // so compare it as a sorted set against CpuRefTopK; k_topk_select_merge_row below is checked
      // directly in exact ascending order without sorting.
      std::vector<int32_t> sorted_legacy(
          ref_gpu_topk.begin() + static_cast<ptrdiff_t>(t) * top_k,
          ref_gpu_topk.begin() + static_cast<ptrdiff_t>(t + 1) * top_k);
      std::sort(sorted_legacy.begin(), sorted_legacy.end());
      for (int k = 0; k < top_k; ++k) {
        if (sorted_legacy[static_cast<size_t>(k)] != cpu_refs[static_cast<size_t>(t)][static_cast<size_t>(k)]) {
          std::fprintf(stderr, "[FAIL] %s: LaunchTopKSelect set mismatch vs CPU ref at row=%d k=%d (got=%d exp=%d)\n",
                       name, t, k, sorted_legacy[static_cast<size_t>(k)],
                       cpu_refs[static_cast<size_t>(t)][static_cast<size_t>(k)]);
          std::exit(1);
        }
      }
    }
  } else {
    // For branched TreeFork, compute full GPU scores via LaunchLightningIndexer, mask non-ancestor
    // window keys to -INFINITY on host, and verify exact match against independent CPU Top-K!
    LaunchLightningIndexer(g.d_q, g.d_k, g.d_w, g.d_ref_scores, n_tokens, pos_start, n_kv,
                           n_heads, idx_dim, w_scale, g.stream);
    std::vector<float> h_scores(static_cast<size_t>(n_tokens) * n_kv);
    CheckHip(hipMemcpyAsync(h_scores.data(), g.d_ref_scores, h_scores.size() * sizeof(float),
                            hipMemcpyDeviceToHost, g.stream), "D2H branch scores");
    CheckHip(hipStreamSynchronize(g.stream), "sync branch scores");
    for (int t = 0; t < n_tokens; ++t) {
      float* row_s = h_scores.data() + static_cast<size_t>(t) * n_kv;
      for (int ik = pos_start; ik < n_kv; ++ik) {
        if (!fork.IsAncestor(ik - pos_start, t)) row_s[ik] = -INFINITY;
      }
      cpu_refs[static_cast<size_t>(t)] = CpuRefTopK(row_s, n_kv, top_k);
    }
  }

  std::vector<int32_t> h_out(static_cast<size_t>(n_tokens) * top_k);
  for (int r = 0; r < reps; ++r) {
    CheckHip(hipMemsetAsync(g.d_out_topk, 0xFF, h_out.size() * sizeof(int32_t), g.stream), "memset out");
    LaunchStreamingDsaTopK(g.d_q, g.d_k, g.d_w, g.sc, g.d_out_topk, n_tokens, pos_start, n_kv, top_k,
                           n_heads, idx_dim, w_scale, g.stream, fork, nullptr);
    CheckHip(hipMemcpyAsync(h_out.data(), g.d_out_topk, h_out.size() * sizeof(int32_t),
                            hipMemcpyDeviceToHost, g.stream), "D2H out");
    CheckHip(hipStreamSynchronize(g.stream), "sync out");
    for (int t = 0; t < n_tokens; ++t) {
      const auto& exp = cpu_refs[static_cast<size_t>(t)];
      for (int k = 0; k < top_k; ++k) {
        int32_t got = h_out[static_cast<size_t>(t) * top_k + k];
        if (got != exp[static_cast<size_t>(k)]) {
          std::fprintf(stderr,
                       "[FAIL] %s: mismatch at rep=%d/%d row=%d k=%d (got=%d exp=%d) — non-deterministic Top-K!\n",
                       name, r, reps, t, k, got, exp[static_cast<size_t>(k)]);
          std::exit(1);
        }
      }
    }
  }
  std::printf("[PASS] %s (n_tokens=%d n_kv=%d top_k=%d reps=%d)\n", name, n_tokens, n_kv, top_k, reps);
}

void RunBatchedCase(GpuBufs& g, const char* name, const std::vector<int>& slot_pos,
                    int top_k, int reps, uint64_t seed, bool tie_heavy, bool pos_bias, bool wide_mag) {
  const int B = static_cast<int>(slot_pos.size());
  const int n_heads = 4;
  const int idx_dim = 128;
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * idx_dim));
  int max_kv = 0;
  for (int p : slot_pos) max_kv = std::max(max_kv, p + 1);

  std::vector<float> h_q(static_cast<size_t>(B) * n_heads * idx_dim);
  std::vector<uint16_t> h_k(static_cast<size_t>(max_kv) * idx_dim);
  std::vector<float> h_w(static_cast<size_t>(B) * n_heads);
  const float bias = pos_bias ? 0.35f : 0.0f;
  for (float& x : h_q) x = SplitMixFloat(seed) + bias;
  if (tie_heavy) {
    std::vector<uint16_t> patterns(6 * idx_dim);
    for (uint16_t& x : patterns) x = FloatToFp16(SplitMixFloat(seed) + bias);
    for (int ik = 0; ik < max_kv; ++ik) {
      int p = ik % 6;
      std::memcpy(&h_k[static_cast<size_t>(ik) * idx_dim], &patterns[static_cast<size_t>(p) * idx_dim],
                  static_cast<size_t>(idx_dim) * sizeof(uint16_t));
    }
  } else {
    for (int ik = 0; ik < max_kv; ++ik) {
      float k_scale = wide_mag ? std::exp(SplitMixFloat(seed) * 3.5f) : 1.0f;
      for (int d = 0; d < idx_dim; ++d) {
        h_k[static_cast<size_t>(ik) * idx_dim + d] = FloatToFp16((SplitMixFloat(seed) + bias) * k_scale);
      }
    }
  }
  for (float& x : h_w) x = 0.5f + std::fabs(SplitMixFloat(seed));

  CheckHip(hipMemcpyAsync(g.d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice, g.stream), "H2D bq");
  CheckHip(hipMemcpyAsync(g.d_k, h_k.data(), h_k.size() * sizeof(uint16_t), hipMemcpyHostToDevice, g.stream), "H2D bk");
  CheckHip(hipMemcpyAsync(g.d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice, g.stream), "H2D bw");

  // Compute independent per-slot CPU references via LaunchLightningIndexer (1-row at a time).
  std::vector<std::vector<int32_t>> cpu_refs(static_cast<size_t>(B));
  std::vector<float> h_row_scores(static_cast<size_t>(max_kv));
  for (int b = 0; b < B; ++b) {
    int n_kv = slot_pos[b] + 1;
    if (n_kv <= top_k) continue;  // dense slot (untouched by batched sparse Top-K)
    LaunchLightningIndexer(g.d_q + static_cast<size_t>(b) * n_heads * idx_dim,
                           g.d_k,
                           g.d_w + static_cast<size_t>(b) * n_heads,
                           g.d_ref_scores, 1, slot_pos[b], n_kv, n_heads, idx_dim, w_scale, g.stream);
    CheckHip(hipMemcpyAsync(h_row_scores.data(), g.d_ref_scores, static_cast<size_t>(n_kv) * sizeof(float),
                            hipMemcpyDeviceToHost, g.stream), "D2H brow");
    CheckHip(hipStreamSynchronize(g.stream), "sync brow");
    cpu_refs[static_cast<size_t>(b)] = CpuRefTopK(h_row_scores.data(), n_kv, top_k);
  }

  BatchKvArgs bargs{};
  bargs.count = B;
  for (int b = 0; b < B; ++b) {
    bargs.pos[b] = slot_pos[b];
    bargs.page_table[b] = nullptr;  // linear KV
  }

  std::vector<int32_t> h_out(static_cast<size_t>(B) * top_k);
  for (int r = 0; r < reps; ++r) {
    CheckHip(hipMemsetAsync(g.d_out_topk, 0xFF, h_out.size() * sizeof(int32_t), g.stream), "memset bout");
    LaunchStreamingDsaTopKBatched(g.d_q, g.d_k, g.d_w, g.sc, g.d_out_topk, bargs, top_k,
                                  n_heads, idx_dim, w_scale, g.stream);
    CheckHip(hipMemcpyAsync(h_out.data(), g.d_out_topk, h_out.size() * sizeof(int32_t),
                            hipMemcpyDeviceToHost, g.stream), "D2H bout");
    CheckHip(hipStreamSynchronize(g.stream), "sync bout");
    for (int b = 0; b < B; ++b) {
      if (slot_pos[b] + 1 <= top_k) continue;
      const auto& exp = cpu_refs[static_cast<size_t>(b)];
      for (int k = 0; k < top_k; ++k) {
        int32_t got = h_out[static_cast<size_t>(b) * top_k + k];
        if (got != exp[static_cast<size_t>(k)]) {
          std::fprintf(stderr,
                       "[FAIL] %s: batched mismatch at rep=%d/%d slot=%d (pos=%d) k=%d (got=%d exp=%d)\n",
                       name, r, reps, b, slot_pos[b], k, got, exp[static_cast<size_t>(k)]);
          std::exit(1);
        }
      }
    }
  }
  std::printf("[PASS] %s (B=%d max_kv=%d top_k=%d reps=%d)\n", name, B, max_kv, top_k, reps);
}

}  // namespace

int main() {
  int dev_cnt = 0;
  hipError_t derr = hipGetDeviceCount(&dev_cnt);
  if (derr != hipSuccess || dev_cnt <= 0) {
    std::fprintf(stderr, "[SKIP] No HIP GPU device available\n");
    return 0;
  }

  constexpr int kTopK = 2048;
  GpuBufs g;
  g.Alloc(/*max_q=*/256, /*max_kv=*/65544, kTopK);

  TreeFork linear{};
  // 1) Exact j_long_none regime: continuous wide-range positive scores across all 8 waves (n_kv=3125)
  RunCase(g, "TestCachedDecodeSingleRow", 1, 3124, kTopK, 250, 0x123456789ABCDEF0ULL, false, true, true, linear);

  // 2) Mixed zero/positive ReLU scores (threshold at 0.0f -> tie eq_budget path)
  RunCase(g, "TestCachedDecodeZeroThresh", 1, 3124, kTopK, 100, 0x123456789ABCDEF0ULL, false, false, false, linear);

  // 3) Multi-token verify batch (8 concurrent workgroups of k_topk_select_merge_row<true>)
  RunCase(g, "TestCachedVerify8Rows", 8, 3124, kTopK, 100, 0x23456789ABCDEF01ULL, false, true, true, linear);

  // 4) Branched TreeFork 8-row speculative tree (rows 4..7 forked off root/row1)
  TreeFork branched{};
  branched.branched = true;
  branched.parent[0] = -1;
  branched.parent[1] = 0;
  branched.parent[2] = 1;
  branched.parent[3] = 2;
  branched.parent[4] = 0;
  branched.parent[5] = 4;
  branched.parent[6] = 1;
  branched.parent[7] = 6;
  RunCase(g, "TestCachedBranchedTree8Rows", 8, 3124, kTopK, 100, 0x3456789ABCDEF012ULL, false, true, true, branched);

  // 5) Uncached path (n_kv=10240 > 8192 -> k_topk_select_merge_row<false>)
  RunCase(g, "TestUncachedLongCtx", 1, 10239, kTopK, 50, 0x456789ABCDEF0123ULL, false, true, true, linear);

  // 6) Heavy tie-breaking at threshold (eq_budget across 8 waves)
  RunCase(g, "TestTieHeavyDeterministic", 4, 3072, kTopK, 100, 0x56789ABCDEF01234ULL, true, true, false, linear);

  // 7) Multi-slice ping-pong merge (force k_step=1024 -> 4 streaming slices)
  setenv("TOBU_NEMO_DSA_KSTEP", "1024", 1);
  RunCase(g, "TestMultiSliceMerge", 2, 4094, kTopK, 40, 0x6789ABCDEF012345ULL, false, true, true, linear);
  unsetenv("TOBU_NEMO_DSA_KSTEP");

  // 8) High-occupancy 256-WG stress (6.4 WGs/CU on 40 CUs + wide-range scores populating all 8 waves
  //    in passes 0..3 -> triggers cross-wave sh_rem WAR race reliably on unfixed kernels)
  RunCase(g, "TestHighOccupancyWaveRace", 256, 3124, kTopK, 250, 0x789ABCDEF0123456ULL, false, true, true, linear);

  // 9) High-occupancy 256-WG multi-slice merge (512 workgroups/rep across 2 streaming slices)
  setenv("TOBU_NEMO_DSA_KSTEP", "1728", 1);
  RunCase(g, "TestHighOccupancyMultiSliceRace", 256, 3124, kTopK, 100, 0x89ABCDEF01234567ULL, false, true, true, linear);
  unsetenv("TOBU_NEMO_DSA_KSTEP");

  // 10) Multi-WG 3-pass parallel radix Top-K (1-slot & 4-slot at 32K & 65K ctx, plus heavy ties)
  RunCase(g, "TestMultiWgLong32K", 1, 32767, kTopK, 25, 0x9ABCDEF012345678ULL, false, true, true, linear);
  RunCase(g, "TestMultiWgLong65K", 1, 65535, kTopK, 15, 0xABCDEF0123456789ULL, false, true, true, linear);
  RunCase(g, "TestMultiWgLong4Rows32K", 4, 32764, kTopK, 15, 0xBCDEF0123456789AULL, false, true, true, linear);
  RunCase(g, "TestMultiWgTieHeavy32K", 4, 32764, kTopK, 15, 0xCDEF0123456789ABULL, true, true, false, linear);
  RunCase(g, "TestMultiWgZeroThresh32K", 2, 32766, kTopK, 15, 0xDEF0123456789ABCULL, false, false, false, linear);

  // 11) Batched multi-slot LaunchStreamingDsaTopKBatched (mixed dense+sparse, 4x30K, 4x60K, ties)
  RunBatchedCase(g, "TestBatchedMixed4Slots", {120, 1500, 30000, 60000}, kTopK, 20, 0x1111222233334444ULL, false, true, true);
  RunBatchedCase(g, "TestBatched4x30K", {30000, 30500, 31000, 31500}, kTopK, 20, 0x2222333344445555ULL, false, true, true);
  RunBatchedCase(g, "TestBatched4x60K", {58000, 59000, 60000, 61000}, kTopK, 10, 0x3333444455556666ULL, false, true, true);
  RunBatchedCase(g, "TestBatched4xTieHeavy", {12000, 15000, 20000, 25000}, kTopK, 20, 0x4444555566667777ULL, true, true, false);
  RunBatchedCase(g, "TestBatched4xShortCached", {2500, 3100, 4000, 5000}, kTopK, 25, 0x5555666677778888ULL, false, true, true);

  // 12) Prefill FP16 WMMA Q-reuse (4x & 8x) + 3-pass 11+11+10-bit uncached k_topk_select_merge_row<false>
  RunCase(g, "TestPrefillWmmaQReuse4x", 64, 8192, kTopK, 5, 0x6666777788889999ULL, false, true, true, linear);
  RunCase(g, "TestPrefillWmmaQReuse8xMultiSlice", 256, 20000, kTopK, 3, 0x777788889999AAAAULL, false, true, true, linear);

  g.Free();
  std::printf("ALL GPU TOP-K DETERMINISM TESTS PASSED!\n");
  return 0;
}
