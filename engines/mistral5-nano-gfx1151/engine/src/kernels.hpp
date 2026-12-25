// tobu-nemochonk: HIP kernel declarations for Mistral 5 Nano (gfx1151).
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>

#include "quant.hpp"

namespace tobu::nemo {

// Planar Q8 weight tensor (16B-aligned int8 + ROW_GAP + pre-swizzled BF16 scales for 22+ TOPS WMMA & coalesced GEMV!)
struct PlanarQ8 {
  int8_t*   w{nullptr};   // [rows, stride] (stride = cols + 128)
  uint16_t* sc{nullptr};  // [rows/32, cols/32, 32] BF16 scales, slot_of(r) = (r&1)*16 + (r>>1)
  int       stride{0};
};

// Planar IQ4_NL weight tensor (16B-aligned packed 4-bit nibbles + ROW_GAP + pre-swizzled BF16 scales!)
struct PlanarIq4Nl {
  uint8_t*  w{nullptr};   // [rows, stride] (stride = cols/2 + 128; lo=0..15, hi=16..31)
  uint16_t* sc{nullptr};  // [rows/32, cols/32, 32] BF16 scales, slot_of(r)
  int       stride{0};
};

// Planar MXFP4 expert weight tensor (16B-aligned packed nibbles + pre-swizzled UE8M0 scales, 0 re-quant!)
struct PlanarMxfp4 {
  uint8_t* w{nullptr};    // [E * rows, stride] (stride = cols/2 + row_gap)
  uint8_t* sc{nullptr};   // [E, rows/32, cols/32, 32] UE8M0 scales, slot_of(r)
  int      stride{0};
  bool     col{false};    // second expert matrix by column: w [E, 3, cols, 128 B], sc [E, 3, cols/32, 256]
};

// Planar dynamic Q8 activation buffer (16B-aligned int8 + FP32 scales)
struct PlanarActQ8 {
  int8_t* i8{nullptr};    // [N, K]
  float*  sc{nullptr};    // [N, K/32]
};

// Load-time GPU repack: BF16 [rows, cols] -> Q8_0 / PlanarQ8 / Q6_K / IQ4_NL; BlockMxfp4 -> PlanarMxfp4
void LaunchRepackBf16ToQ8_0(const uint16_t* src_bf16, BlockQ8_0* dst_q8,
                            int rows, int cols, hipStream_t stream);
void LaunchRepackBf16ToPlanarQ8(const uint16_t* src_bf16, const PlanarQ8& dst,
                                int rows, int cols, hipStream_t stream);
void LaunchRepackBf16ToPlanarIq4(const uint16_t* src_bf16, const PlanarIq4Nl& dst,
                                 int rows, int cols, hipStream_t stream);
// 768-row expert matrix -> column layout; low_scales counts scale codes below 2, which the reading kernel does not take.
void LaunchRepackMxfp4ToCol(const BlockMxfp4* src, const PlanarMxfp4& dst, uint32_t* low_scales,
                            int n_experts, int cols, hipStream_t stream);
void LaunchRepackMxfp4ToPlanar(const BlockMxfp4* src, const PlanarMxfp4& dst,
                               int n_experts, int rows, int cols, hipStream_t stream);
void LaunchRepackBf16ToQ6_K(const uint16_t* src_bf16, BlockQ6_K* dst_q6,
                            int rows, int cols, hipStream_t stream);
void LaunchRepackBf16ToIq4Nl(const uint16_t* src_bf16, BlockIq4Nl* dst_q4,
                             int rows, int cols, hipStream_t stream);
void LaunchRepackF32ToBf16(const float* src_f32, uint16_t* dst_bf16,
                           int rows, int cols, hipStream_t stream);

void LaunchQuantizePlanarQ8(const float* x, const PlanarActQ8& out, int n_tokens, int K, hipStream_t stream);

void LaunchLinearPlanarQ8(const PlanarQ8& W, const PlanarActQ8& X, float* out_f32,
                          int M, int N, int K, hipStream_t stream,
                          bool apply_act = false, float relu_clamp = 16.0f);

// Fused multi-output decode PlanarQ8 GEMV (N=1..8, Cols=2, streaming aux=6): 1 launch for wq+wk+wv(+wg)!
void LaunchLinearPlanarQ8Quad(const PlanarQ8& W0, int M0, float* out0,
                              const PlanarQ8& W1, int M1, float* out1,
                              const PlanarQ8& W2, int M2, float* out2,
                              const PlanarQ8& W3, int M3, float* out3,
                              const PlanarActQ8& X, int N, int K, hipStream_t stream);
void LaunchLinearPlanarQ8Triple(const PlanarQ8& W0, int M0, float* out0,
                                const PlanarQ8& W1, int M1, float* out1,
                                const PlanarQ8& W2, int M2, float* out2,
                                const PlanarActQ8& X, int N, int K, hipStream_t stream);

// Native BF16 WMMA TileProduct<128|256> dense prefill GEMM (zero extra VRAM via existing bf16 scratch;
// Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
void LaunchPackF32ToBf16Panel(const float* x_f32, uint16_t* dst_panel,
                              int n_tokens, int K, hipStream_t stream);
void LaunchExpandPlanarQ8ToBf16Panel(const PlanarQ8& W, uint16_t* dst_panel,
                                     int M, int K, hipStream_t stream);
void LaunchGemmBf16TileProduct(const uint16_t* x_panel, const uint16_t* w_panel,
                               float* out_f32, int n_tokens, int M, int K,
                               bool apply_act, float relu_clamp, hipStream_t stream);
void LaunchGemmBf16TileProductPanelOut(const uint16_t* x_panel, const uint16_t* w_panel,
                                       uint16_t* out_panel, int n_tokens, int M, int K,
                                       float relu_clamp, hipStream_t stream);
void LaunchGemmBf16TileProductCompactOut(const uint16_t* x_panel, const uint16_t* w_panel,
                                         uint16_t* out_bf16, int n_tokens, int M, int K,
                                         hipStream_t stream);

void LaunchLinearPlanarIq4(const PlanarIq4Nl& W, const PlanarActQ8& X, float* out_f32,
                           int M, int N, int K, hipStream_t stream,
                           bool apply_act = false, float relu_clamp = 16.0f);

// Provably lossless Cauchy-Schwarz Q4 lm_head screen (exact PlanarQ8 rescore of survivors)
struct HeadScreenScratch {
  static constexpr int kSeeds = 256;
  float*  radius{nullptr};     // [M] per-row Cauchy-Schwarz error radius
  float*  rough{nullptr};      // [4 * M] coarse IQ4 logits
  float*  peaks{nullptr};      // [4 * kSeeds] per-shard exact PlanarQ8 peak seeds
  float2* cutoff{nullptr};     // [4] {peak, 1.0005 * ||x_q||_2}
  uint32_t* picks{nullptr};    // [kPickHead + rows * kPickCap * 2] counts, then the {id, score} pairs above the cutoff
  static constexpr int kPickHead = 16;    // per row {tokens rescored, tokens above the cutoff}
  static constexpr int kPickCap  = 1024;  // pairs per row; a row with more falls back to its full scores
};

struct HeadPick {
  int32_t id;
  float   score;
};

void LaunchHeadScreenBuildRadius(const PlanarQ8& exact_q8, const PlanarIq4Nl& coarse_q4,
                                 float* out_radius, int M, int K, hipStream_t stream);

// Every row has its own margin: a request that keeps many tokens does not slow the others in the batch down.
struct HeadRowMargins { static constexpr int kRows = 8; double m[kRows]; };

void LaunchLmHeadCauchyScreen(const PlanarQ8& exact_q8, const PlanarIq4Nl& coarse_q4,
                              const PlanarActQ8& X, const HeadScreenScratch& sc,
                              float* out_logits, int M, int N, int K,
                              double margin, hipStream_t stream,
                              bool pick = false,
                              const HeadRowMargins* row_margins = nullptr);

// 32K Prefix + 32-token Band-Selected Draft LM Head (provably lossless for MTP speculation;
// Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
void LaunchDraftHeadPrefixBands(const PlanarIq4Nl& draft_q4, const PlanarActQ8& X,
                                const float* prior_logits, float* out_logits,
                                int M, int K, int prefix, hipStream_t stream, int n_tokens = 1);

// Load-time gather of selected rows into a compact contiguous PlanarIq4Nl draft head (dst_rows % 32 == 0).
void LaunchGatherPlanarIq4Rows(const PlanarIq4Nl& src, const PlanarIq4Nl& dst,
                               const int32_t* d_id_map, int dst_rows, int cols,
                               hipStream_t stream);

// Compact frequency-ordered Draft LM Head (+ optional dynamic context-extra rows + optional
// dense 64-token prior tail bands), writing densely to out_logits[t * (compact_rows + n_ctx + n_bands) + idx].
// When prior_logits != nullptr && tail_start < full_M, writes winning tail IDs into d_id_map[compact_rows + n_ctx ..].
void LaunchDraftHeadCompact(const PlanarIq4Nl& compact_q4, const PlanarIq4Nl& full_q4,
                            const PlanarActQ8& X, const int32_t* d_ctx_ids, int n_ctx,
                            const float* prior_logits, int tail_start, int n_bands,
                            int32_t* d_id_map, float* out_logits,
                            int compact_rows, int full_M, int K,
                            hipStream_t stream, int n_tokens = 1);

void LaunchHcReadRmsNormDualQ8(const float* streams, const float* w_read, const float* norm,
                               float* out_f32, const PlanarActQ8& out_pq8, BlockQ8_1* out_q8_opt,
                               int n_tokens, int n_embd, float eps, hipStream_t stream,
                               bool bf16_streams = false, bool write_q8 = true);

void LaunchHcReadRmsNormDualPair(const float* streams,
                                 const float* w_read_a, const float* norm_a,
                                 float* out_a_f32, const PlanarActQ8& out_a_pq8, BlockQ8_1* out_a_q8_opt,
                                 const float* w_read_b, const float* norm_b,
                                 float* out_b_f32, const PlanarActQ8& out_b_pq8, BlockQ8_1* out_b_q8_opt,
                                 int n_tokens, int n_embd, float eps, hipStream_t stream,
                                 bool bf16_streams = false, bool write_q8 = true);

void LaunchHcMixWriteReadDualQ8(float* streams,
                                const float* mix, const float* w_write, const float* update,
                                const float* w_read, const float* norm,
                                float* out_f32, const PlanarActQ8& out_pq8, BlockQ8_1* out_q8_opt,
                                int n_tokens, int n_embd, float eps, hipStream_t stream,
                                const float* update_extra = nullptr,
                                bool bf16_streams = false, bool write_q8 = true);

void LaunchHcMixWriteReadDualPair(float* streams,
                                  const float* mix, const float* w_write, const float* update,
                                  const float* w_read_a, const float* norm_a,
                                  float* out_a_f32, const PlanarActQ8& out_a_pq8, BlockQ8_1* out_a_q8_opt,
                                  const float* w_read_b, const float* norm_b,
                                  float* out_b_f32, const PlanarActQ8& out_b_pq8, BlockQ8_1* out_b_q8_opt,
                                  int n_tokens, int n_embd, float eps, hipStream_t stream,
                                  const float* update_extra = nullptr,
                                  bool bf16_streams = false, bool write_q8 = true);

void LaunchLinearBf16PairHipblas(hipblasHandle_t blas,
                                 const uint16_t* Wa, const uint16_t* Wb,
                                 const float* X_f32, uint16_t* scratch_bf16_x,
                                 float* out_a, float* out_b,
                                 int Ma, int Mb, int N, int K, hipStream_t stream);
void LaunchBf16ToF32(const uint16_t* src_bf16, float* dst_f32, int n_elems, hipStream_t stream);

// Fused multi-column BF16 pair GEMV (e.g. ssm_alpha + ssm_beta in 1 launch, N=1..8, streaming aux=6)
void LaunchLinearBf16PairMc(const uint16_t* Wa, int Ma, float* out_a,
                            const uint16_t* Wb, int Mb, float* out_b,
                            const float* X_f32, int N, int K, hipStream_t stream);

// Embedding lookup (BF16 / Q8_0 / F32) -> F32 [n_tokens, n_embd]
void LaunchEmbedLookup(const void* embd, GgmlType type, const int32_t* token_ids,
                       float* out, int n_tokens, int n_embd, hipStream_t stream);

void LaunchScatterBf16RowsToF32(const uint16_t* src_bf16, const int32_t* dst_rows,
                                float* out_f32, int n_rows, int n_embd, hipStream_t stream);

// Replicate x [n_tokens, n_embd] -> streams [n_tokens, 3, n_embd] (FP32 or BF16)
void LaunchInitStreams3(const float* x, float* streams, int n_tokens, int n_embd,
                        hipStream_t stream, bool bf16_streams = false);

// Fused 3-stream HC read + RMSNorm: out[t, j] = RMSNorm(sum_r w[r]*streams[t, r, j], norm[j], eps)
void LaunchHcReadRmsNorm(const float* streams, const float* w_read, const float* norm,
                         float* out, int n_tokens, int n_embd, float eps, hipStream_t stream);

// Fused 3-stream HC read + RMSNorm + Q8_1 quantization (saves 112+ kernel launches/token!)
void LaunchHcReadRmsNormQ8_1(const float* streams, const float* w_read, const float* norm,
                             float* out_f32, BlockQ8_1* out_q8, int n_tokens, int n_embd, float eps,
                             hipStream_t stream);

// Fused 3-stream HC mix + write (in-place on streams[t, 3, n_embd]):
// new_s[r] = sum_c mix[r*3 + c] * s[c] + w_write[r] * update
void LaunchHcMixWrite(float* streams, const float* mix, const float* w_write,
                      const float* update, int n_tokens, int n_embd, hipStream_t stream,
                      const float* update_extra = nullptr, bool bf16_streams = false);

// Standard RMSNorm / LayerNorm / Residual / Activation / Concat / Argmax
void LaunchRmsNorm(const float* x, const float* w, float* out,
                   int n_tokens, int dim, float eps, hipStream_t stream);

void LaunchLayerNorm(const float* x, const float* w, const float* b, float* out,
                     int n_tokens, int dim, float eps, hipStream_t stream);

void LaunchReluTanhSqrInplace(float* x, int n_elems, float limit, hipStream_t stream);

void LaunchAddInplace(float* dst, const float* src, int n_elems, hipStream_t stream);

void LaunchConcat2(const float* a, const float* b, float* out,
                   int n_tokens, int dim_a, int dim_b, hipStream_t stream);

void LaunchArgmax(const float* logits, float* tmp_vals, int32_t* tmp_ids,
                  int32_t* out_id, int vocab, hipStream_t stream);

// Quantize F32 [n_tokens, K] -> BlockQ8_1 [n_tokens, K/32]
void LaunchQuantizeQ8_1(const float* x, BlockQ8_1* out, int n_tokens, int K, hipStream_t stream);

// Dequantize Q8_0 / Q6_K / IQ4_NL -> BF16 [M, K] (for hipBLAS prefill GEMM)
void LaunchDequantQ8_0ToBf16(const BlockQ8_0* src, uint16_t* dst_bf16,
                             int M, int K, hipStream_t stream);
void LaunchDequantQ6_KToBf16(const BlockQ6_K* src, uint16_t* dst_bf16,
                             int M, int K, hipStream_t stream);
void LaunchDequantIq4NlToBf16(const BlockIq4Nl* src, uint16_t* dst_bf16,
                              int M, int K, hipStream_t stream);

// Selective BF16 lm_head rescore for top-K candidate token rows (4-bit head + exact BF16 rescore!)
void LaunchLmHeadRescoreBf16(const uint16_t* w_bf16, const float* x_f32,
                             const int32_t* topk_ids, float* logits_inout,
                             int n_tokens, int top_k, int vocab, int K, hipStream_t stream);

// F32 -> BF16 / BF16 -> F32 conversions for hipBLAS GEMM
void LaunchF32ToBf16(const float* src, uint16_t* dst, int n_elems, hipStream_t stream);

// Linear projection: out[N, M] = X[N, K] * W[M, K]^T (optional fused relu_tanh_sqr on WMMA prefill!)
void LaunchLinear(hipblasHandle_t blas,
                  const void* W, GgmlType w_type,
                  const float* X_f32, const BlockQ8_1* X_q8_opt,
                  float* out_f32,
                  uint16_t* scratch_bf16_w, uint16_t* scratch_bf16_x,
                  int M, int N, int K, hipStream_t stream,
                  bool apply_act = false, float relu_clamp = 16.0f);

// GDP: causal depthwise conv1d (kernel=4) + SiLU, updates rolling conv_state[3, C]
// Optional rb_conv_out (stride rb_conv_stride): saves post-token conv state for t=0..n_tokens-2 (zero-replay MTP!)
void LaunchGdpConv1dSilu(const float* q_in, const float* k_in, const float* v_in,
                         float* conv_state, const float* conv_w, float* out_mixed,
                         int n_tokens, int h, int d, int v, int r, hipStream_t stream,
                         float* rb_conv_out = nullptr, size_t rb_conv_stride = 0);

// GDP: fused 3-Householder rectangular state update (S[h=24, v=64, d=128]) in VGPR registers!
// Optional rb_state_out (stride rb_state_stride): saves post-token GDP state for t=0..n_tokens-2 (zero-replay MTP!)
void LaunchGdpStepR3(const float* mixed, const float* alpha_raw, const float* beta_raw,
                     const float* ssm_a, const float* ssm_dt_b, float decay_min,
                     float* state, float* out_gdp,
                     int n_tokens, int h, int d, int v, int r, hipStream_t stream,
                     float* rb_state_out = nullptr, size_t rb_state_stride = 0);

// GDP: out = RMSNorm_per_head(gdp_out * silu(gate), v_dim=64, eps) * ssm_norm
void LaunchGdpGateRmsNorm(const float* gdp_out, const float* gate, const float* ssm_norm,
                          float* out, int n_tokens, int h, int v, float eps, hipStream_t stream);

// Bit-exact single-kernel Fused GDP Prefill (conv1d+SiLU + L2-norm + r=3 recurrence + gate+RMSNorm + optional PlanarActQ8)
void LaunchGdpFusedPrefill(const float* q_in, const float* k_in, const float* v_in,
                           const float* gate, const float* alpha_raw, const float* beta_raw,
                           const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                           const float* ssm_norm, float decay_min, float eps,
                           float* conv_state, float* state,
                           float* out_f32, const PlanarActQ8* out_pq8,
                           int n_tokens, int h, hipStream_t stream);

// 8-lane/row Compact-BF16 FusedScan GDP Prefill (values=2 key reuse, 3-step DPP, direct BF16-panel wo output;
// Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
void LaunchGdpFusedPrefill8Lane(const void* q_in, const void* k_in, const void* v_in,
                                const void* gate, bool compact_bf16_in,
                                const float* alpha_raw, const float* beta_raw,
                                const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                                const float* ssm_norm, float decay_min, float eps,
                                float* conv_state, float* state,
                                float* out_f32, uint16_t* out_bf16_panel,
                                int n_tokens, int h, hipStream_t stream);

// Rooted speculative verification tree & zero-copy GDP bank indirection (kTreeMaxRows=8;
// Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
inline constexpr int kTreeDepth     = 5;
inline constexpr int kTreeMaxRows   = 8;
inline constexpr int kGdpWindowRows = 8;

inline constexpr int TreeRows(int depth) {
  return depth <= 0 ? 1 : (depth <= 2 ? (1 + depth) : ((1 + depth + 2) < kTreeMaxRows ? (1 + depth + 2) : kTreeMaxRows));
}

struct DraftPair {
  int32_t first     = -1;
  int32_t second    = -1;
  float   primary   = 0.0f;
  float   alternate = 0.0f;
};

// Fast GPU top-2 + tempered confidence ranker for PlanTree2 (16 bytes D2H per row, 0 logit copy!).
// Optional id_map maps compact indices [0..vocab-1] back to full vocabulary token IDs.
void LaunchDraftRankTop2(const float* logits, void* tmp_partials_dev, DraftPair* out_pairs_dev,
                         int n_rows, int vocab, float beta, hipStream_t stream,
                         const int32_t* id_map = nullptr);

struct TreeFork {
  int8_t parent[kTreeMaxRows] = {-1, 0, 1, 2, 3, 4, 5, 6};
  bool branched = false;

  static constexpr TreeFork Siblings() {
    TreeFork f;
    f.branched = true;
    for (int i = 0; i < kTreeMaxRows; ++i) f.parent[i] = -1;
    return f;
  }

  __host__ __device__ int Parent(int row) const {
    return (row >= 0 && row < kTreeMaxRows) ? static_cast<int>(parent[row]) : -1;
  }
  __host__ __device__ int Depth(int row) const {
    if (!branched) return row;
    int d = 0;
    for (int cur = row; cur >= 0 && d < kTreeMaxRows; cur = Parent(cur)) {
      if (Parent(cur) < 0) break;
      ++d;
    }
    return d;
  }
  __host__ __device__ int Key(int row, int rank) const {
    if (!branched || rank < 0) return rank;
    const int d = Depth(row);
    if (rank > d) return -1;
    int cur = row;
    for (int step = d - rank; step > 0; --step) cur = Parent(cur);
    return cur;
  }
  __host__ __device__ bool IsAncestor(int cand, int row) const {
    if (cand < 0 || cand > row) return false;
    if (!branched) return true;
    int cur = row;
    for (int step = 0; step < kTreeMaxRows && cur >= cand; ++step) {
      if (cur == cand) return true;
      cur = Parent(cur);
    }
    return false;
  }
  __host__ __device__ void HistorySlots(int u, int& h0, int& h1, int& h2) const {
    h2 = u + 2;
    const int p1 = Parent(u);
    h1 = (p1 >= 0) ? (p1 + 2) : 1;
    const int p2 = (p1 >= 0) ? Parent(p1) : -1;
    h0 = (p2 >= 0) ? (p2 + 2) : ((p1 >= 0) ? 1 : 0);
  }
};

struct GdpBankMap {
  int8_t live_mat = kGdpWindowRows;
  int8_t live_hist[3] = {kGdpWindowRows + 2, kGdpWindowRows + 3, kGdpWindowRows + 4};
  int8_t snap_hist[kGdpWindowRows + 2] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  uint8_t pad[2] = {};

  __host__ __device__ bool Canonical() const {
    return live_mat == kGdpWindowRows &&
           live_hist[0] == kGdpWindowRows + 2 &&
           live_hist[1] == kGdpWindowRows + 3 &&
           live_hist[2] == kGdpWindowRows + 4;
  }
  __host__ __device__ int PhysMat(int t) const { return (t == live_mat) ? kGdpWindowRows : t; }
  void Reset() {
    live_mat = kGdpWindowRows;
    live_hist[0] = kGdpWindowRows + 2;
    live_hist[1] = kGdpWindowRows + 3;
    live_hist[2] = kGdpWindowRows + 4;
    for (int i = 0; i < kGdpWindowRows + 2; ++i) snap_hist[i] = static_cast<int8_t>(i);
  }
  void Commit(int kept, int last = -1, TreeFork fork = {}) {
    const int row = (last < 0) ? (kept - 1) : last;
    if (row < 0 || row >= kGdpWindowRows) return;
    live_mat = static_cast<int8_t>(PhysMat(row));
    int s0 = 0, s1 = 1, s2 = 2;
    fork.HistorySlots(row, s0, s1, s2);
    const int8_t h0 = snap_hist[s0];
    const int8_t h1 = snap_hist[s1];
    const int8_t h2 = snap_hist[s2];
    live_hist[0] = h0;
    live_hist[1] = h1;
    live_hist[2] = h2;
    int k = 0;
    for (int i = 0; i < kGdpWindowRows + 5; ++i) {
      if (i != h0 && i != h1 && i != h2) snap_hist[k++] = static_cast<int8_t>(i);
    }
  }
};

// Bit-exact single-kernel Fused GDP Decode (n=1..8, zero-copy GdpBankMap, optional TreeFork reload,
// direct PlanarActQ8 wo output; Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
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
                          int n_tokens, int h, hipStream_t stream);

// Multi-slot batched Fused GDP Decode (1 launch across all B slots x h heads -> 0-ULP vs per-slot loop!)
struct BatchGdpArgs {
  float* conv_base[kTreeMaxRows]{};
  float* state_base[kTreeMaxRows]{};
  int    count{0};
};

void LaunchGdpFusedDecodeBatched(const float* q_in, const float* k_in, const float* v_in,
                                 const float* gate, const float* alpha_raw, const float* beta_raw,
                                 const float* conv_w, const float* ssm_a, const float* ssm_dt_b,
                                 const float* ssm_norm, float decay_min, float eps,
                                 const BatchGdpArgs& args, int gdp_layer,
                                 float* out_f32, const PlanarActQ8* out_pq8,
                                 int h, hipStream_t stream);

// Canonicalize mapped GDP bank back to canonical live slots (called only before prefill/snapshot if !Canonical()).
void LaunchGdpCanonicalize(float* live_conv_base, float* live_mat_base,
                           const float* snap_conv_base, const float* snap_mat_base,
                           int n_gdp_layers, size_t gdp_layer_elems, int C,
                           const GdpBankMap& map, hipStream_t stream);

// Shared paged KV pool parameters (256 tokens/page = 2.8125 MiB across 9 attention layers).
inline constexpr int kKvPageSize  = 256;
inline constexpr int kKvPageShift = 8;
inline constexpr int kKvPageMask  = kKvPageSize - 1;

// MQA + DSA KV/Indexer cache append (FP16 storage, optional paged KV table) + single-row compaction copy
void LaunchKvAppend(const float* k_in, const float* v_in, const float* idx_k_in,
                    uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                    int n_tokens, int pos_start, int head_dim, int idx_dim, hipStream_t stream,
                    const int32_t* page_table = nullptr);

// Multi-slot batched KV/Indexer append (1 launch across B slots with per-slot pos & page_table)
struct BatchKvArgs {
  int            pos[kTreeMaxRows]{};
  const int32_t* page_table[kTreeMaxRows]{};
  int            count{0};
};

void LaunchKvAppendBatched(const float* k_in, const float* v_in, const float* idx_k_in,
                           uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                           const BatchKvArgs& args, int head_dim, int idx_dim, hipStream_t stream);
void LaunchKvCopyRow(uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                     int dst_pos, int src_pos, int head_dim, int idx_dim, hipStream_t stream,
                     const int32_t* page_table = nullptr);

// DSA Lightning Indexer scoring: scores[t, ik] = sum_h max(dot(q[t,h], k[ik]), 0) * w[t,h] * scale (causal masked)
void LaunchLightningIndexer(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                            float* scores, int n_tokens, int pos_start, int n_kv,
                            int n_heads, int idx_dim, float w_scale, hipStream_t stream);

// Top-K selection per query row (top_k = 2048) -> int32 indices [n_tokens, top_k]
void LaunchTopKSelect(const float* scores, int32_t* out_idx,
                      int n_tokens, int n_kv, int top_k, hipStream_t stream);

// Blockwise Streaming DSA Indexer + Top-K (24 MiB fixed scratch + 2 MiB multi-WG radix split scratch!)
struct DsaStreamScratch {
  static constexpr int kQBlk         = 256;
  static constexpr int kScoresCap    = 256 * 16384; // 4,194,304 floats = 16 MiB (fits in 32 MiB Infinity Cache)
  static constexpr int kTopKMaxRows  = kTreeMaxRows;
  static constexpr int kTopKMaxSplit = 64;
  static constexpr int kTopKRadixBin = 2048;        // 11-bit radix pass (11 + 11 + 10 = 32 bits in 3 passes)
  float*    scores{nullptr};                        // [kScoresCap]
  float*    keep_scores[2]{nullptr, nullptr};       // 2 * [kQBlk * top_k]
  int32_t*  keep_ids[2]{nullptr, nullptr};          // 2 * [kQBlk * top_k]
  uint32_t* split_hist{nullptr};                    // [kTopKMaxRows * kTopKMaxSplit * kTopKRadixBin] = 4.0 MiB
  uint32_t* split_cnt{nullptr};                     // [kTopKMaxRows * kTopKMaxSplit * 2] = 4 KiB
  uint32_t* split_state{nullptr};                   // [kTopKMaxRows * 4] = 128 B
};

void LaunchStreamingDsaTopK(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                            const DsaStreamScratch& sc, int32_t* out_topk,
                            int n_tokens, int pos_start, int n_kv, int top_k,
                            int n_heads, int idx_dim, float w_scale, hipStream_t stream,
                            const TreeFork& fork = {}, const int32_t* page_table = nullptr);

// Multi-slot batched DSA Indexer + multi-WG parallel radix Top-K (1 launch per phase across all B slots!)
void LaunchStreamingDsaTopKBatched(const float* idx_q, const uint16_t* idx_k_cache, const float* idx_w,
                                   const DsaStreamScratch& sc, int32_t* out_topk,
                                   const BatchKvArgs& args, int top_k,
                                   int n_heads, int idx_dim, float w_scale, hipStream_t stream);

// MQA NoPE FlashAttention (n_heads=16, n_kv_heads=1, head_dim=256), dense or sparse (topk_idx != nullptr)
void LaunchMqaAttention(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                        const int32_t* topk_idx, float* out, float* splitk_buf,
                        int n_tokens, int pos_start, int n_kv, int top_k,
                        int n_heads, int head_dim, hipStream_t stream,
                        const TreeFork& fork = {}, const int32_t* page_table = nullptr,
                        int kv_pool_cap = 0);

// Multi-slot batched MQA decode attention (1 launch across all B slots, mixed dense/sparse/short/long!)
struct BatchMqaArgs {
  int            pos[kTreeMaxRows]{};
  const int32_t* page_table[kTreeMaxRows]{};
  uint8_t        use_topk[kTreeMaxRows]{};
  int            count{0};
};

void LaunchMqaAttentionBatched(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                               const int32_t* topk_idx, float* out, float* splitk_buf,
                               const BatchMqaArgs& args, int top_k,
                               int n_heads, int head_dim, hipStream_t stream);

// MoE Router: sigmoid(logits) [+ score bias] -> top-10 -> normalized * scale (3.16)
void LaunchMoeRouteTopK(const float* logits, const float* bias, bool bias_on_logits,
                        float w_scale, bool norm_w,
                        int32_t* out_ids, float* out_weights,
                        int n_tokens, int n_experts, int k_used, hipStream_t stream);

// Fused Latent MXFP4 MoE up-projection + tanh-clamped relu^2 (limit=16.0):
// out[t, s, ff] = act(lat[t] @ w_up_exps[ids[t,s]]^T)
void LaunchMoeMxfp4UpAct(const BlockQ8_1* lat_q8, const BlockMxfp4* w_up_exps,
                         const int32_t* ids, float* out_h,
                         int n_tokens, int k_used, int ff_dim, int lat_dim,
                         float relu_clamp, hipStream_t stream);

// Fused Latent MXFP4 MoE down-projection + weighted reduction over top-K experts:
// out_lat[t, lat_dim] = sum_s weights[t, s] * (h_q8[t, s] @ w_down_exps[ids[t,s]]^T)
void LaunchMoeMxfp4DownReduce(const BlockQ8_1* h_q8, const BlockMxfp4* w_down_exps,
                              const int32_t* ids, const float* weights, float* out_lat,
                              int n_tokens, int k_used, int lat_dim, int ff_dim,
                              hipStream_t stream);

// Grouped-Expert MXFP4 iu8 WMMA MoE Prefill (Planar MXFP4 + PlanarActQ8, EBM=256, BN=64, BK=64!)
struct MoeGroupedScratch {
  int32_t*    exp_cnt{nullptr};        // [512]
  int32_t*    exp_off{nullptr};        // [512]
  int32_t*    exp_cur{nullptr};        // [512]
  int32_t*    tile_exp{nullptr};       // [max_tiles]
  int32_t*    tile_off{nullptr};       // [max_tiles]
  int32_t*    tile_cnt{nullptr};       // [max_tiles]
  int32_t*    total_tiles{nullptr};    // [1]
  int32_t*    unsort_pos{nullptr};      // [B * k_used]
  int32_t*    sorted_tok{nullptr};      // [B * k_used] token index per sorted route slot
  BlockQ8_1*  sorted_lat_q8{nullptr};   // [B * k_used * (lat_dim / 32)] (legacy fallback)
  PlanarActQ8 sorted_lat_pq8{};         // [B * k_used, lat_dim] planar int8 + fp32 scales
  PlanarActQ8 sorted_h_pq8{};           // [B * k_used, 4096] fused up-proj ACT+requant output!
  uint16_t*   sorted_lat_bf16{nullptr}; // [96, B * k_used, 8] striped BF16 input for native BF16 WMMA W1
  uint16_t*   sorted_h_bf16{nullptr};   // [64, B * k_used, 64] striped BF16 intermediate for native BF16 WMMA W2
  float*      sorted_lat_out{nullptr};  // [B * k_used * lat_dim]
};

void LaunchMoeGroupedPrepareBf16(const int32_t* ids, const float* lat_f32,
                                 const MoeGroupedScratch& sc,
                                 int n_tokens, int k_used, int n_experts, int lat_dim,
                                 hipStream_t stream);
void LaunchMoeGroupedPrepareBf16FromBf16(const int32_t* ids, const uint16_t* lat_bf16,
                                         const MoeGroupedScratch& sc,
                                         int n_tokens, int k_used, int n_experts, int lat_dim,
                                         hipStream_t stream, bool partial = false);
// Reading prompts: the card takes a share of its hot experts; -1 in an id list = the other GPU has this order.
void LaunchPfCardSplit(const int32_t* ids, const int16_t* hot_map, const MoeGroupedScratch& sc, int16_t* card_of,
                       int32_t* ids_igpu, int32_t* ids_card, int n_pairs, int n_experts, int cap, hipStream_t stream);
void LaunchPfCardPrepare(const int32_t* ids_card, const uint16_t* lat_bf16, const MoeGroupedScratch& sc, int n_pairs, int k_used,
                         int n_hot, int slots, hipStream_t stream);
void LaunchPfCardAdd(float* lat, const float* add, int n, hipStream_t stream);
void LaunchMoeGroupedBf16W1Slots(const uint16_t* sorted_lat_bf16, const PlanarMxfp4& w, const MoeGroupedScratch& sc,
                                 uint16_t* sorted_h_bf16, int slots, int n_experts, float relu_clamp, hipStream_t stream);
void LaunchMoeGroupedBf16W2Slots(const uint16_t* sorted_h_bf16, const PlanarMxfp4& w, const MoeGroupedScratch& sc, float* out_sorted,
                                 int slots, int n_experts, hipStream_t stream);
void LaunchMoeGroupedReduceBf16(const float* sorted_lat_out, const int32_t* unsort_pos,
                                const float* exp_weights, uint16_t* out_lat_bf16,
                                int n_tokens, int k_used, int lat_dim, hipStream_t stream);

void LaunchMoeGroupedBf16W1(const uint16_t* sorted_lat_bf16, const PlanarMxfp4& w_up_exps,
                            const MoeGroupedScratch& sc, uint16_t* sorted_h_bf16,
                            int n_tokens, int k_used, int n_experts, float relu_clamp,
                            hipStream_t stream);

void LaunchMoeGroupedBf16W2(const uint16_t* sorted_h_bf16, const PlanarMxfp4& w_down_exps,
                            const MoeGroupedScratch& sc, float* out_sorted,
                            int n_tokens, int k_used, int n_experts,
                            hipStream_t stream);

void LaunchMoePlanarUpAct(const PlanarActQ8& lat, const PlanarMxfp4& w_up_exps,
                          const int32_t* ids, float* out_h,
                          int n_tokens, int k_used, int ff_dim, int lat_dim,
                          float relu_clamp, hipStream_t stream);

void LaunchMoePlanarDownReduce(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                               const int32_t* ids, const float* weights, float* out_lat,
                               int n_tokens, int k_used, int lat_dim, int ff_dim,
                               hipStream_t stream,
                               float* slot_out = nullptr);

// Grouped-Verify Expert Dedup for decode/verify n=2..8 (1-block route dedup + streaming aux=6 MXFP4;
// Portions adapted from Crucible jaedync/crucible-strix-halo, Apache-2.0).
void LaunchMoeDecodeDedupRoutes(const int32_t* ids, const MoeGroupedScratch& sc,
                                int n_tokens, int k_used, int n_experts, hipStream_t stream);
void LaunchMoePlanarUpActGrouped(const PlanarActQ8& lat, const PlanarMxfp4& w_up_exps,
                                 const MoeGroupedScratch& sc, const PlanarActQ8& out_h_pq8,
                                 int n_tokens, int k_used, int ff_dim, int lat_dim,
                                 float relu_clamp, hipStream_t stream);
void LaunchMoePlanarDownGroupedReduce(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                                      const MoeGroupedScratch& sc, const float* weights, float* out_lat,
                                      int n_tokens, int k_used, int lat_dim, int ff_dim,
                                      hipStream_t stream);

void LaunchMoeGroupedPreparePlanar(const int32_t* ids, const PlanarActQ8& lat,
                                   const MoeGroupedScratch& sc,
                                   int n_tokens, int k_used, int n_experts, int lat_dim,
                                   hipStream_t stream);

void LaunchMoeGroupedPlanarMxfp4Wmma(const PlanarActQ8& x_sorted, const PlanarMxfp4& w_exps,
                                     const MoeGroupedScratch& sc,
                                     float* out_sorted, const PlanarActQ8* out_sorted_pq8,
                                     int n_tokens, int k_used, int n_experts,
                                     int M, int K, bool apply_act, float relu_clamp,
                                     hipStream_t stream);

void LaunchMoeGroupedPrepare(const int32_t* ids, const BlockQ8_1* lat_q8,
                             const MoeGroupedScratch& sc,
                             int n_tokens, int k_used, int n_experts, int lat_dim,
                             hipStream_t stream);

void LaunchMoeGroupedMxfp4Wmma(const BlockQ8_1* x_sorted_q8, const BlockMxfp4* w_exps,
                               const MoeGroupedScratch& sc,
                               float* out_sorted, BlockQ8_1* out_sorted_q8,
                               int n_tokens, int k_used, int n_experts,
                               int M, int K, bool apply_act, float relu_clamp,
                               hipStream_t stream);

void LaunchMoeGroupedReduce(const float* sorted_lat_out, const int32_t* unsort_pos,
                            const float* exp_weights, float* out_lat,
                            int n_tokens, int k_used, int lat_dim, hipStream_t stream);

// Dual-GPU split (R9700 dense + iGPU routed MXFP4 experts) coherent zero-copy handoff (n_tokens <= 8).
constexpr int kSplitRingSlots = 16;
struct alignas(64) SplitMoeSlot {
  int8_t   lat_i8[kTreeMaxRows * 768];        // 6144 B (16B aligned)
  float    lat_sc[kTreeMaxRows * 24];         //  768 B
  int32_t  exp_ids[kTreeMaxRows * 10];        //  320 B
  float    exp_w[kTreeMaxRows * 10];          //  320 B
  uint8_t  pad_r2i[8192 - (kTreeMaxRows * 768 + kTreeMaxRows * 24 * 4 + kTreeMaxRows * 10 * 8)];
  float    lat_out[kTreeMaxRows * 768];       // 24576 B (64B aligned, used in n=1 & fast-reduce)
  float    pair_out[kTreeMaxRows * 10 * 768]; // 245760 B (used in 0-ULP exact-reduce dual-GPU split)
  uint32_t pad_tail[16];
};

// Zero-distortion per-layer hardware RTC (100 MHz wall_clock64) telemetry record (TOBU_NEMO_SPLIT_PROF=1).
constexpr int kSplitProfCap = 16384;
struct alignas(64) SplitProfRec {
  uint64_t r_send_beg;
  uint64_t r_send_end;
  uint64_t r_wait_beg;
  uint64_t r_wait_end;
  uint64_t r_recv_end;
  uint64_t i_wait_beg;
  uint64_t i_wait_end;
  uint64_t i_sig_end;
  uint32_t n_tokens;
  uint32_t layer_id;
  uint32_t r9700_exps;
  uint32_t igpu_exps;
  uint32_t pad[12];
};

// R9700 -> coherent host: pack PlanarActQ8(lat) + exp_ids + exp_w, system fence all waves, store *r2i_flag = seq.
void LaunchSplitSendMoeInput(const PlanarActQ8& lat_pq8,
                             const int32_t* exp_ids, const float* exp_w,
                             SplitMoeSlot* slot_dst, uint64_t* r2i_flag, uint64_t seq,
                             int n_tokens, int k_used, int lat_dim,
                             SplitProfRec* prof_rec, hipStream_t stream);

// iGPU GPU-side acquire spin-wait until *r2i_flag >= seq (2-tier s_sleep backoff + 5s watchdog).
// On timeout (>5s), stores non-zero seq into *err_flag (dedicated coherent cache line) so the host aborts cleanly.
void LaunchSplitWaitFlag(uint64_t* flag_ptr, uint64_t seq,
                         SplitProfRec* prof_rec, hipStream_t stream,
                         uint64_t* err_flag = nullptr);

// iGPU -> coherent host: system fence, store *i2r_flag = seq.
void LaunchSplitSignalFlag(uint64_t* flag_ptr, uint64_t seq,
                           SplitProfRec* prof_rec, hipStream_t stream);

// R9700 GPU-side acquire spin-wait until *i2r_flag >= seq, system acquire fence all waves, copy slot->lat_out -> dst_lat_f32.
void LaunchSplitWaitRecvF32(const SplitMoeSlot* slot_src, float* dst_lat_f32,
                            uint64_t* i2r_flag, uint64_t seq,
                            int n_floats, SplitProfRec* prof_rec, hipStream_t stream,
                            uint64_t* err_flag = nullptr);

// Per-layer routing frequency collector (atomically increments counts[exp_id]).
void LaunchRecordRouteCounts(const int32_t* exp_ids, uint32_t* counts, int n_pairs, hipStream_t stream);

// Dynamic / static hot-expert partitioner on R9700 (n_tokens <= 8): builds R9700 cached groups + masked iGPU ids.
void LaunchSplitPartitionRoutes(const int32_t* exp_ids, const int16_t* hot_map,
                                const MoeGroupedScratch& r9700_sc,
                                uint8_t* pair_on_r9700, int32_t* igpu_exp_ids,
                                int n_tokens, int k_used, int n_experts,
                                bool dynamic_lb, bool exact_reduce,
                                float t_dense_us, float t_r9700_exp_us,
                                float t_igpu_exp_us, float usb4_rtt_us,
                                SplitProfRec* prof_rec, hipStream_t stream);

// iGPU 0-ULP left-prefix FMA pre-reduction + contiguous post-prefix pack for EXACT_REDUCE=1.
void LaunchSplitIgpuExactPrefixPack(const float* sorted_lat_out, const int32_t* igpu_exp_ids,
                                    const float* exp_w, SplitMoeSlot* slot_dst,
                                    int n_tokens, int k_used, int lat_dim, hipStream_t stream);

// Decode grouped down-projection writing per-pair outputs [p, 768] without reducing (for 0-ULP exact merge).
void LaunchMoePlanarDownGroupedPairOut(const PlanarActQ8& h, const PlanarMxfp4& w_down_exps,
                                       const MoeGroupedScratch& sc, float* pair_out,
                                       int n_tokens, int k_used, int lat_dim, int ff_dim,
                                       hipStream_t stream);

// Masked slot reduction: reduces only pairs where (use_u8_mask ? mask_u8[p]!=0 : mask_i32[p]>=0).
void LaunchMoeReduceSlotsMasked(const float* slot_out, const float* weights,
                                const int32_t* mask_i32, const uint8_t* mask_u8,
                                float* out_lat, int n_tokens, int k_used, int lat_dim,
                                hipStream_t stream);

// R9700 wait + 0-ULP exact 0..k_used-1 reduction combining r9700_pair_out and slot_src->pair_out.
void LaunchSplitWaitRecvExactReduce(const SplitMoeSlot* slot_src, const float* r9700_pair_out,
                                    const uint8_t* pair_on_r9700, const float* exp_w,
                                    float* dst_lat_f32, uint64_t* i2r_flag, uint64_t seq,
                                    int n_tokens, int k_used, int lat_dim,
                                    SplitProfRec* prof_rec, hipStream_t stream,
                                    uint64_t* err_flag = nullptr);

// R9700 wait + fast accumulate dst_lat_f32[i] += slot_src->lat_out[i] (for exact_reduce=0 mode).
void LaunchSplitWaitRecvAddF32(const SplitMoeSlot* slot_src, float* dst_lat_f32,
                               uint64_t* i2r_flag, uint64_t seq,
                               int n_floats, SplitProfRec* prof_rec, hipStream_t stream,
                               uint64_t* err_flag = nullptr);

}  // namespace tobu::nemo
