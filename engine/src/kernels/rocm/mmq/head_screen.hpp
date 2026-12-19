#pragma once
// Provably lossless Cauchy-Schwarz Q2/Q3 target lm_head screen (exact Q6_K rescore).
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0,
// and llama.cpp/ggml (MIT).

#include <hip/hip_runtime.h>
#include <cstdint>

namespace fniq_mmq {

struct Q6kHeadScreen {
  uint64_t* q2_w{nullptr};     // [M, K/32] low 2-bit stripe-packed quants
  uint32_t* q3_hi{nullptr};    // [M, K/32] optional high 1-bit stripe-packed quants (mode Q3)
  uint16_t* q_sc{nullptr};     // [M, K/32] BF16 per-group scales
  float*    radius{nullptr};   // [M] exact Cauchy-Schwarz L2 error bound
  uint32_t  rows{0};
  uint32_t  cols{0};
  bool      is_q3{false};
};

struct Q6kHeadScreenScratch {
  static constexpr uint32_t kSeeds = 64;
  float*   rough{nullptr};   // [max_tokens, M]
  float*   peaks{nullptr};   // [max_tokens, kSeeds]
  float2*  cutoff{nullptr};  // [max_tokens] {peak, x_norm}
  uint32_t max_tokens{0};
};

// Build Q2-g32 or Q3-g32 coarse weights + exact Cauchy-Schwarz radius on GPU from Q6_K output.weight.
void fniq_head_screen_build_q6k(const void* w_q6k, const Q6kHeadScreen& hs,
                                hipStream_t stream);

// Run provably lossless Cauchy-Schwarz screen + exact Q6_K rescore for n_tokens in [1, 8].
// Input `x_q8_1` has `n_tokens` rows with stride `input_stride` block_q8_1 blocks.
// Writes exact Q6_K logits for every row with upper_bound >= peak + margin, and -INFINITY for pruned rows.
void fniq_head_screen_q6k_run(const void* w_q6k, const Q6kHeadScreen& hs,
                              const Q6kHeadScreenScratch& sc,
                              const void* x_q8_1, float* out_logits,
                              int n_tokens, int input_stride, double margin,
                              hipStream_t stream);

// Score draft logits [0, prefix_rows) + optional remapped tail remap_ids[0..remap_rows)
// using the already-resident Q3-g32 head_screen weights (zero extra VRAM, streaming aux=6).
// Invalid remap_ids (< 0 or >= hs.rows) receive -INFINITY.
void fniq_head_screen_draft_q3(const Q6kHeadScreen& hs, const void* x_q8_1,
                               float* out_logits, int n_tokens,
                               int input_stride, int prefix_rows,
                               const int32_t* remap_ids, int remap_rows,
                               hipStream_t stream);

}  // namespace fniq_mmq
