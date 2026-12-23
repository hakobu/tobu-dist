// tobu-nemochonk: clean-room cost-model adaptive speculative tree planner (Apache-2.0).
// Uses a measured (rows x context) verify latency table + per-slot online decile
// acceptance calibration to choose tree depth (0..7) and width maximizing E[tok]/ms.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kernels.hpp"
#include "lookup.hpp"

namespace tobu::nemo {

// Measured verify latency table T_verify(rows=1..8, ctx) in ms on gfx1151 (85 W).
// Linearly interpolated across context buckets and extrapolated gently beyond 32K.
struct VerifyCostModel {
  static constexpr int kNumCtx = 4;
  static constexpr int kCtxPts[kNumCtx] = {128, 4096, 16384, 32768};
  // Measured median verify ms for rows = 1..8 at each context length:
  static constexpr float kMs[kNumCtx][kTreeMaxRows] = {
      {27.8f, 33.1f, 33.2f, 35.1f, 37.1f, 40.1f, 43.0f, 45.9f},  // ctx =   128
      {28.4f, 34.3f, 34.0f, 36.7f, 38.8f, 41.1f, 43.3f, 46.2f},  // ctx =  4096
      {28.9f, 35.1f, 35.4f, 37.7f, 40.1f, 42.3f, 44.3f, 48.0f},  // ctx = 16384
      {29.8f, 35.9f, 36.3f, 38.9f, 41.4f, 43.6f, 45.8f, 49.7f},  // ctx = 32768
  };
  // Measured MTP draft call costs (blk.40 body + compact IQ4 head + rank):
  static constexpr float kDraftOneMs  = 1.05f;
  static constexpr float kDraftPairMs = 1.35f;  // m=2 shares weights (+0.30 ms over single)

  static float VerifyMs(int rows, int ctx) noexcept {
    rows = std::max(1, std::min(rows, kTreeMaxRows));
    const int r = rows - 1;
    if (ctx <= kCtxPts[0]) return kMs[0][r];
    for (int i = 0; i < kNumCtx - 1; ++i) {
      if (ctx <= kCtxPts[i + 1]) {
        const float t = static_cast<float>(ctx - kCtxPts[i]) /
                        static_cast<float>(kCtxPts[i + 1] - kCtxPts[i]);
        return kMs[i][r] + t * (kMs[i + 1][r] - kMs[i][r]);
      }
    }
    // Extrapolate smoothly past 32K using the 16K->32K DSA indexer slope.
    const float slope_per_tok = (kMs[kNumCtx - 1][r] - kMs[kNumCtx - 2][r]) /
                                static_cast<float>(kCtxPts[kNumCtx - 1] - kCtxPts[kNumCtx - 2]);
    return kMs[kNumCtx - 1][r] + slope_per_tok * static_cast<float>(ctx - kCtxPts[kNumCtx - 1]);
  }
};

// Online per-decile acceptance rate calibrator (10 confidence buckets, Beta prior + EMA decay).
// Strictly per-slot: cleared on slot reset / snapshot load (zero cross-tenant leakage).
class ProbDeciles {
 public:
  static constexpr int kBins = 10;

  ProbDeciles() { Reset(); }

  void Reset() {
    // Weakly informative calibrated priors (weight=6) so turn 1 starts close to empirical truth.
    static constexpr float kPriInit[kBins] = {
        0.06f, 0.16f, 0.26f, 0.36f, 0.46f, 0.56f, 0.66f, 0.76f, 0.85f, 0.94f};
    static constexpr float kAltInit[kBins] = {
        0.05f, 0.13f, 0.22f, 0.31f, 0.40f, 0.49f, 0.58f, 0.67f, 0.76f, 0.84f};
    constexpr float kW = 6.0f;
    for (int i = 0; i < kBins; ++i) {
      pri_a_[i] = kPriInit[i] * kW;
      pri_b_[i] = (1.0f - kPriInit[i]) * kW;
      alt_a_[i] = kAltInit[i] * kW;
      alt_b_[i] = (1.0f - kAltInit[i]) * kW;
    }
    step0_ema_ = 0.65f;
    rounds_ = 0;
    skip_cd_ = 0;
  }

  static int Bin(float conf) noexcept {
    if (!(conf > 0.0f)) return 0;
    int b = static_cast<int>(conf * static_cast<float>(kBins));
    return std::max(0, std::min(kBins - 1, b));
  }

  float CalPrimary(float conf) const noexcept {
    int b = Bin(conf);
    return pri_a_[b] / (pri_a_[b] + pri_b_[b]);
  }

  float CalAlt(float conf) const noexcept {
    int b = Bin(conf);
    return alt_a_[b] / (alt_a_[b] + alt_b_[b]);
  }

  void ObservePrimary(float conf, bool accepted) noexcept {
    int b = Bin(conf);
    UpdateBin(pri_a_[b], pri_b_[b], accepted);
  }

  void ObserveAlt(float conf, bool accepted) noexcept {
    int b = Bin(conf);
    UpdateBin(alt_a_[b], alt_b_[b], accepted);
  }

  void ObserveStep0(bool accepted) noexcept {
    ++rounds_;
    step0_ema_ = 0.85f * step0_ema_ + 0.15f * (accepted ? 1.0f : 0.0f);
    if (accepted) skip_cd_ = 0;
  }

  // Decide whether to skip even the first MTP draft call (when sustained acceptance is below
  // the 2-row vs 1-row break-even threshold, with periodic probe every 6 rounds).
  bool ShouldSkipDraft(int ctx) noexcept {
    if (rounds_ < 16) return false;
    const float t1 = VerifyCostModel::VerifyMs(1, ctx);
    const float t2 = VerifyCostModel::VerifyMs(2, ctx) + VerifyCostModel::kDraftOneMs;
    const float breakeven = (t2 - t1) / std::max(t1, 1.0f);  // ~0.23 at short ctx
    if (step0_ema_ < breakeven * 0.65f) {
      if (skip_cd_ > 0) {
        --skip_cd_;
        return true;
      }
      // Probe once, then skip up to 5 rounds if still unspeculatable.
      skip_cd_ = 5;
      return false;
    }
    skip_cd_ = 0;
    return false;
  }

  float Step0Ema() const noexcept { return step0_ema_; }
  int   Rounds()   const noexcept { return rounds_; }

 private:
  static void UpdateBin(float& a, float& b, bool hit) noexcept {
    constexpr float kDecay = 0.985f;
    a = a * kDecay + (hit ? 1.0f : 0.0f);
    b = b * kDecay + (hit ? 0.0f : 1.0f);
    const float tot = a + b;
    if (tot > 80.0f) {
      const float s = 80.0f / tot;
      a *= s;
      b *= s;
    }
  }

  float pri_a_[kBins]{};
  float pri_b_[kBins]{};
  float alt_a_[kBins]{};
  float alt_b_[kBins]{};
  float step0_ema_{0.65f};
  int   rounds_{0};
  int   skip_cd_{0};
};

// Metadata recorded per planned tree row so post-verify calibration can update ProbDeciles accurately.
struct AdaptiveNodeMeta {
  float   raw_conf = 0.0f;
  uint8_t is_mtp   = 0;
  uint8_t is_alt   = 0;
};

struct AdaptivePlanMeta {
  AdaptiveNodeMeta nodes[kTreeMaxRows]{};
  bool ran_step0_mtp = false;
  float step0_raw_conf = 0.0f;
  int32_t step0_tok = -1;
};

// Candidate pool entry before exact cost-optimal subtree pruning.
struct CandNode {
  int     parent   = -1;    // index into CandNode pool (0 = root)
  int32_t tok      = -1;
  float   reach    = 0.0f;  // calibrated probability of reaching & accepting this node
  float   raw_conf = 0.0f;
  uint8_t is_mtp   = 0;
  uint8_t is_alt   = 0;
  uint8_t depth    = 0;
};

// Compute optimal expected tokens/ms achievable by picking the best rooted subtree of size <= budget
// from `pool` (pool[0] is the root with reach=1.0). Also outputs selected pool indices in order.
inline float SelectOptimalSubtree(const std::vector<CandNode>& pool, int budget, int ctx,
                                  float draft_ms, std::vector<int>& out_selected,
                                  int min_rows = 1) {
  out_selected.clear();
  if (pool.empty()) return 0.0f;
  budget = std::max(1, std::min(budget, kTreeMaxRows));

  std::array<uint8_t, 32> picked{};
  picked[0] = 1;
  int order[kTreeMaxRows]{};
  float cum_r[kTreeMaxRows]{};
  order[0] = 0;
  cum_r[0] = 1.0f;
  int n_ord = 1;

  const int pool_n = static_cast<int>(std::min<size_t>(pool.size(), 32));
  while (n_ord < budget) {
    int best_idx = -1;
    float best_r = -1.0f;
    for (int i = 1; i < pool_n; ++i) {
      if (picked[i]) continue;
      if (pool[i].parent >= 0 && pool[i].parent < pool_n && picked[pool[i].parent]) {
        if (pool[i].reach > best_r) {
          best_r = pool[i].reach;
          best_idx = i;
        }
      }
    }
    if (best_idx < 0 || best_r <= 0.0f) break;
    picked[best_idx] = 1;
    order[n_ord] = best_idx;
    cum_r[n_ord] = cum_r[n_ord - 1] + best_r;
    ++n_ord;
  }

  const int start_k = std::max(1, std::min(min_rows, n_ord));
  int best_k = start_k;
  float best_rate = cum_r[start_k - 1] / (VerifyCostModel::VerifyMs(start_k, ctx) + draft_ms);
  for (int k = start_k + 1; k <= n_ord; ++k) {
    float rate = cum_r[k - 1] / (VerifyCostModel::VerifyMs(k, ctx) + draft_ms);
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
    }
  }
  out_selected.reserve(static_cast<size_t>(best_k));
  for (int i = 0; i < best_k; ++i) out_selected.push_back(order[i]);
  return best_rate;
}

// Evaluate whether adding one hypothetical candidate of reach `hyp_reach` at extra draft cost
// `extra_draft_ms` improves the optimal E[tok]/ms over the current pool.
inline bool WorthDraftingMore(const std::vector<CandNode>& pool, int parent_idx, float hyp_reach,
                              int budget, int ctx, float cur_draft_ms, float extra_draft_ms) {
  if (hyp_reach <= 0.02f) return false;
  std::vector<int> sel;
  const float base_rate = SelectOptimalSubtree(pool, budget, ctx, cur_draft_ms, sel);
  std::vector<CandNode> trial = pool;
  CandNode cn;
  cn.parent = parent_idx;
  cn.tok = 0;
  cn.reach = hyp_reach;
  cn.depth = static_cast<uint8_t>(pool[parent_idx].depth + 1);
  trial.push_back(cn);
  const float new_rate = SelectOptimalSubtree(trial, budget, ctx, cur_draft_ms + extra_draft_ms, sel);
  return new_rate > base_rate;
}

// Feed verified outcomes along the accepted tree path back into ProbDeciles.
inline void UpdateDecilesAfterVerify(ProbDeciles& dec,
                                     const AdaptivePlanMeta& meta,
                                     const int8_t* accepted_rows,
                                     const int32_t* committed_ids,
                                     int depth_acc,
                                     int32_t next_pred,
                                     const int32_t* w_tokens,
                                     const TreeFork& fork,
                                     int w_count) {
  if (meta.ran_step0_mtp && meta.step0_tok >= 0) {
    const int32_t target_at_0 = (depth_acc >= 1) ? committed_ids[1] : next_pred;
    const bool hit0 = (target_at_0 == meta.step0_tok);
    dec.ObserveStep0(hit0);
  }
  // Observe every MTP child whose parent was verified along the accepted path.
  for (int d = 0; d <= depth_acc; ++d) {
    const int parent_row = static_cast<int>(accepted_rows[d]);
    const int32_t target_tok = (d < depth_acc) ? committed_ids[d + 1] : next_pred;
    bool pri_hit = false;
    int alt_row = -1;
    for (int r = parent_row + 1; r < w_count; ++r) {
      if (fork.Parent(r) != parent_row) continue;
      if (!meta.nodes[r].is_mtp) continue;
      if (!meta.nodes[r].is_alt) {
        const bool hit = (w_tokens[r] == target_tok);
        dec.ObservePrimary(meta.nodes[r].raw_conf, hit);
        if (hit) pri_hit = true;
      } else {
        alt_row = r;
      }
    }
    if (alt_row >= 0 && !pri_hit) {
      dec.ObserveAlt(meta.nodes[alt_row].raw_conf, w_tokens[alt_row] == target_tok);
    }
  }
}

}  // namespace tobu::nemo
