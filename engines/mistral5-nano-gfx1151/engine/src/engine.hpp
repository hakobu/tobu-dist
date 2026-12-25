// tobu-nemochonk: NemoChonk-Nano-95B-A7B HIP inference engine (single-halo gfx1151).
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "adaptive_tree.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "lookup.hpp"
#include "split_fence.hpp"
#include "vision.hpp"

namespace tobu::nemo {

struct DevTensor {
  void*       ptr{nullptr};
  GgmlType    type{GgmlType::F32};
  int         rows{1};
  int         cols{1};
  size_t      nbytes{0};
  PlanarQ8    pq8{};
  PlanarIq4Nl piq4{};
  PlanarMxfp4 pmx{};
};

struct DevLayer {
  bool is_recr{false};
  bool is_draft{false};
  bool has_ffn{false};
  bool has_moe{false};
  int  attn_idx{-1};   // 0..8
  int  gdp_idx{-1};    // 0..31

  DevTensor attn_norm;
  DevTensor hc_attn_read, hc_attn_write, hc_attn_mix;
  DevTensor hc_ffn_read, hc_ffn_write, hc_ffn_mix;
  DevTensor hc_moe_read;

  DevTensor nextn_enorm, nextn_hnorm, nextn_eh_proj, nextn_shared_head_norm;

  DevTensor wq, wk, wv, wo, wg;
  DevTensor ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm;

  DevTensor idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
  DevTensor idx_attn_q_b, idx_attn_k, idx_proj;

  DevTensor ffn_norm;
  DevTensor ffn_up, ffn_down;

  DevTensor ffn_pre_exp_norm;
  DevTensor ffn_gate_inp, ffn_exp_probs_b;
  DevTensor ffn_latent_down, ffn_latent_up, ffn_routed_norm;
  DevTensor ffn_up_exps, ffn_down_exps;
  DevTensor ffn_up_shexp, ffn_down_shexp;

  // Optional R9700 hot-expert cache (subset of ffn_up_exps / ffn_down_exps mirrored on dev_dense_)
  PlanarMxfp4 hot_up_exps{};
  PlanarMxfp4 hot_down_exps{};
  int16_t*    d_hot_map{nullptr};  // [512] -> cache slot [0..hot_count-1] or -1
  int         hot_count{0};
};

struct SlotSnapshot {
  int pos{0};
  std::vector<int32_t> tokens;
  std::vector<uint8_t> gdp_bytes;
  std::vector<uint8_t> conv_bytes;
  std::vector<uint8_t> kv_k_bytes;
  std::vector<uint8_t> kv_v_bytes;
  std::vector<uint8_t> idx_k_bytes;
  std::vector<float>   h_last;
  std::vector<float>   logits;
  bool has_logits{false};
};

struct StepStats {
  std::vector<int32_t> tokens;
  bool     stopped{false};
  bool     pool_full{false};
  uint64_t cycles{0};
  uint64_t drafted{0};
  uint64_t accepted{0};
  double   elapsed_us{0.0};
};

struct SampleParams {
  float    temperature{0.0f};       // <= 1e-5 => greedy argmax
  float    top_p{1.0f};             // (0, 1]
  float    min_p{0.0f};             // [0, 1)
  int      top_k{0};                // <= 0 => disabled
  uint64_t seed{0};
  bool     reseed{false};
  float    presence_penalty{0.0f};  // subtracted once per unique token generated in current turn
  float    frequency_penalty{0.0f}; // subtracted * count in current turn's generated tokens
  float    repeat_penalty{1.0f};    // multiplicative penalty over last repeat_last_n tokens
  int      repeat_last_n{64};       // window for repeat_penalty (0 => disabled)
};

enum class QuantMode : int {
  NATIVE = 0,  // keep GGUF native (BF16 / F32)
  BF16   = 1,  // force BF16 (e.g. repack F32 router -> BF16)
  Q8_0   = 2,  // load-time RTN Q8_0
  Q6_K   = 3,  // load-time RTN Q6_K
  IQ4_NL = 4,  // load-time least-squares IQ4_NL (18 B / 32 weights)
};

struct EngineOptions {
  uint32_t  max_context{65536};
  uint32_t  max_batch{4096};     // prefill chunk rows (4096 amortizes 45 GB MoE weights 2x vs 2048)
  int       num_slots{1};        // concurrent slots (1 = single-slot/CLI default, 4 = multi-slot server)
  uint32_t  kv_pool_tokens{0};   // 0 = auto (unpaged max_context if slots==1; paged 1M-token pool if slots>1)
  int       draft_depth{1};      // 0 = no MTP, 1..3 = built-in MTP
  bool      q8_non_experts{true}; // default legacy toggle (sets all groups to Q8_0 unless overridden)
  bool      fast_mode{false};    // --fast / TOBU_NEMO_FAST=1: validated T5_planar (IQ4 GDP K/V/Q + IQ4 head+rescore1024)
  QuantMode quant_gdp{QuantMode::Q8_0};
  QuantMode quant_gdp_k{QuantMode::Q8_0};
  QuantMode quant_gdp_v{QuantMode::Q8_0};
  QuantMode quant_gdp_q{QuantMode::Q8_0};
  QuantMode quant_gdp_og{QuantMode::Q8_0}; // wo + wg
  QuantMode quant_attn{QuantMode::Q8_0};
  QuantMode quant_dense{QuantMode::Q8_0};  // dense FFN
  QuantMode quant_shexp{QuantMode::Q8_0};  // shared expert up/down
  QuantMode quant_latent{QuantMode::Q8_0}; // MoE latent down/up (can be kept BF16 separately!)
  QuantMode quant_lmhead{QuantMode::Q8_0};
  QuantMode quant_router{QuantMode::NATIVE}; // ffn_gate_inp (F32 native, or BF16/Q8_0)
  int       head_rescore_k{0};   // >0 (e.g. 1024): exact BF16 rescore of top-K lm_head candidates!
  bool      draft_q4_head{true}; // keep PlanarIq4Nl lm_head copy for fast MTP draft prediction (0 KL impact)
  bool      head_screen{true};   // provably lossless Cauchy-Schwarz Q4 lm_head screen (exact Q8 rescore)
  bool      overlap_moe{true};   // run routed-MoE on 2nd HIP stream concurrently with GDP/MQA mixer (n<=4)
  bool      moe_bf16{true};      // native gfx1151 BF16 WMMA MoE (v_perm_b32 E2M1->BF16, 16-24 KB LDS)
  int       device_id{0};
  std::string mmproj_path;       // optional path to mmproj-NemoChonk-Nano-*-BF16.gguf for Pixtral vision
};

enum class ProfPhase : int {
  EMBED_HC = 0,
  GDP_PROJ,
  GDP_CONV,
  GDP_STEP,
  GDP_GATE_NORM,
  MQA_PROJ,
  DSA_IDX_PROJ,
  DSA_IDX_SCORE,
  DSA_TOPK,
  MQA_ATTN,
  DENSE_FFN,
  MOE_ROUTER_LATENT,
  MOE_EXPERTS_UP,
  MOE_EXPERTS_DOWN,
  MOE_SHEXP,
  LM_HEAD,
  MTP_DRAFT,
  MTP_HEAD,
  MTP_ROLLBACK,
  MEMCPY_OTHER,
  COUNT
};

struct PoolInfo {
  int    num_slots{1};
  int    max_context{65536};
  int    total_pages{0};
  int    used_pages{0};
  int    free_pages{0};
  int    page_size{kKvPageSize};
  int    kv_bytes_per_tok{0};
};

struct BatchStepOut {
  int32_t status{0};   // 0 = ok, -3 = POOL_FULL (retry when pages free)
  bool    stopped{false};
  int32_t token{0};
};

struct BatchSpecOut {
  int32_t status{0};   // 0 = ok, -1 = invalid slot, -3 = POOL_FULL
  bool    stopped{false};
  int32_t n_tokens{0};
  int32_t tokens[kTreeMaxRows]{};
  int32_t drafted{0};
  int32_t accepted{0};
};

struct SplitVramInfo {
  uint64_t hot_bytes{0};
  int      hot_experts_per_layer{0};
  uint64_t vram_free{0};
  uint64_t vram_total{0};
  double   target_gb{0.0};
  bool     split_enabled{false};
};

class NemoEngine {
 public:
  NemoEngine() = default;
  ~NemoEngine();
  NemoEngine(const NemoEngine&) = delete;
  NemoEngine& operator=(const NemoEngine&) = delete;

  bool Load(const std::string& gguf_path, const EngineOptions& opts, std::string* err = nullptr);
  void Unload();

  const NemoConfig& Config() const { return cfg_; }
  int Position() const { return pos_; }
  bool HasMtp() const { return cfg_.n_layer_nextn > 0; }
  bool HasVision() const { return vision_.IsLoaded(); }
  const VisionConfig& VisionCfg() const { return vision_.Config(); }
  size_t WeightBytesGpu() const { return weight_bytes_gpu_; }

  // Encode image bytes (or return cached content-addressed img_id + n_vis_tokens)
  bool EncodeOrGetImage(uint64_t hash_lo, uint64_t hash_hi,
                        const uint8_t* bytes, size_t nbytes,
                        int32_t* out_img_id, int32_t* out_n_vis,
                        int32_t* out_w, int32_t* out_h,
                        std::string* err = nullptr);

  // Multi-slot & shared paged KV pool control
  int  NumSlots() const { return opts_.num_slots; }
  int  ActiveSlot() const { return active_slot_; }
  bool SelectSlot(int slot_id);
  SplitVramInfo GetSplitVramInfo() const;
  SplitFence& Fence() { return fence_; }
  PoolInfo GetPoolInfo() const;
  int  SlotUsedPages(int slot_id) const;
  // Append a prefill chunk to slot_id (returns 0 ok, -1 err/max_ctx, -3 POOL_FULL)
  int  AppendTokensChunk(int slot_id, const int32_t* ids, int n_ids, bool compute_logits, double* out_us = nullptr);
  // Continuous-batched AR decode step across k active slots (1..kTreeMaxRows)
  bool DecodeBatchStep(const std::vector<int32_t>& slot_ids,
                       const std::vector<int32_t>& max_lefts,
                       const std::vector<SampleParams>& sps,
                       std::vector<BatchStepOut>& outs,
                       double* out_us = nullptr);
  // Joint multi-slot speculative draft + verify across k active slots (sum of rows <= kTreeMaxRows = 8)
  bool DecodeBatchSpecStep(const std::vector<int32_t>& slot_ids,
                           const std::vector<int32_t>& max_lefts,
                           const std::vector<SampleParams>& sps,
                           const std::vector<int32_t>& budget_hints,
                           const std::vector<uint8_t>& prio_flags,
                           std::vector<BatchSpecOut>& outs,
                           double* out_us = nullptr);

  void Reset();
  // Prefill / synchronize prompt tokens (reuses matching prefix automatically!)
  bool SyncPrompt(const std::vector<int32_t>& ids, double* out_us = nullptr);
  // Append single forced token (EVAL)
  bool EvalToken(int32_t tok);
  // Greedy decode up to max_tokens (uses MTP if draft_depth > 0 && HasMtp())
  StepStats DecodeGreedy(int max_tokens, int draft_depth_override = -1);
  // Single verify cycle (1..depth+1 tokens) for low-latency streaming with exact speculative sampling!
  StepStats DecodeCycle(int max_tokens_left, int draft_depth_override, const SampleParams& sp);
  // Copy current logits[vocab] to host
  bool CopyLogits(std::vector<float>& out);
  int32_t ArgmaxCurrentLogits();

  // Host & SSD prefix snapshots (SAVE / LOAD / DROP / PERSIST / RESTORE)
  size_t SaveSnapshot(int slot_id);
  bool LoadSnapshot(int slot_id);
  void DropSnapshot(int slot_id);
  bool PersistSnapshotToFile(int snap_id, const std::string& path);
  bool RestoreSnapshotFromFile(int snap_id, const std::string& path, std::vector<int32_t>* out_tokens = nullptr);
  uint64_t ModelStateHash() const;

  // Lifetime counters
  uint64_t TotalCycles() const { return total_cycles_; }
  uint64_t TotalDrafted() const { return total_drafted_; }
  uint64_t TotalAccepted() const { return total_accepted_; }

 private:
  void RunLinear(const DevTensor& w, const float* x_f32, const BlockQ8_1* x_q8,
                 float* out_f32, int n_tokens, bool apply_act = false,
                 const PlanarActQ8* x_pq8 = nullptr,
                 const uint16_t* x_bf16_panel = nullptr);
  void RunLinearOn(hipStream_t s, hipblasHandle_t blas,
                   BlockQ8_1* q8_scratch, const PlanarActQ8& pq8_scratch,
                   uint16_t* bf16_w, uint16_t* bf16_x,
                   const DevTensor& w, const float* x_f32, const BlockQ8_1* x_q8,
                   const PlanarActQ8* x_pq8,
                   float* out_f32, int n_tokens, bool apply_act = false,
                   const uint16_t* x_bf16_panel = nullptr);
  void RunLmHead(const float* h_f32, const BlockQ8_1* h_q8, const PlanarActQ8* h_pq8,
                 int n_tokens, float* out_logits, bool use_screen = false, double screen_margin = 0.0);
  // Real sampling cutoff in the output head (TOBU_NEMO_HEAD_CUT): 0 = off, 1 = on, 2 = on and only the picked tokens
  // travel to the host (default).
  double HeadMargin(const SampleParams& sp) const;
  void   RunVerifyHead(int rows, bool screen, double margin, bool any_sampled, const double* row_margins = nullptr);
  float* HeadRowFull(int row);
  bool   FetchHeadPicks(int rows);                    // true: head_picks_host_ holds this step's rows
  const HeadPick* HeadRowPicks(int row, int& n);      // sorted by id; nullptr: use the row's full scores
  void   RestoreFullLogits(const SampleParams& sp);   // host_logits_buf_ was cut by an earlier request: score again
  int       head_cut_{2};
  bool      head_picks_ok_{false}, head_ran_pick_{false};
  uint32_t* head_picks_host_{nullptr};                // pinned copy of head_sc_.picks
  bool      head_row_sorted_[kTreeMaxRows]{}, head_row_ok_[kTreeMaxRows]{};
  bool      head_row_cut_{false};                     // TOBU_NEMO_HEAD_ROW_CUT (only with HEAD_CUT=2): every row its own margin, only a row that overflows travels in full
  HeadRowMargins     head_margins_{};
  std::vector<float> head_row_full_;
  float     lb_igpu_exp_us_{14.0f}, lb_dense_sub_us_{0.0f};   // cost model of the split: TOBU_NEMO_SPLIT_LB_IGPU_US / _DENSE_SUB_US
  // Reading prompts: share of the orders the card computes from its hot experts, 0 = none (TOBU_NEMO_SPLIT_PF_CARD)
  float     pf_card_share_{0.0f};
  int       pf_card_slots_{0}, pf_card_rows_{0};       // rows of the buffers; rows used by this block
  size_t    pf_card_bytes_{0};
  std::vector<void*> pf_card_allocs_;
  bool AllocPfCard(size_t batch);
  void FreePfCard();
  bool      pf_card_now_{false};
  MoeGroupedScratch pf_card_sc_{};
  int16_t*  d_pf_card_of_{nullptr};
  int32_t*  d_pf_ids_igpu_{nullptr};
  int32_t*  d_pf_ids_card_{nullptr};
  float*    d_pf_card_lat_{nullptr};
  hipEvent_t ev_pf_card_ready_{nullptr};
  void RunRoutedMoe(const DevLayer& l, const float* routed, const BlockQ8_1* routed_q8,
                    const PlanarActQ8* routed_pq8,
                    float* out_moe, int n_tokens, hipStream_t s, bool profile_phases);
  uint64_t SplitMoeEnqueueSend(uint32_t il, const DevLayer& l, const float* routed, const BlockQ8_1* routed_q8,
                               const PlanarActQ8* routed_pq8, int n_tokens, bool use_hot, hipStream_t s);
  void SplitMoeDispatchIgpu(const DevLayer& l, int n_tokens, uint64_t seq, bool use_hot);
  void SplitMoeEnqueueFinish(const DevLayer& l, float* out_moe, int n_tokens, uint64_t seq, bool use_hot, hipStream_t s);
  void SplitPrefillEnqueueBegin(uint32_t il, const DevLayer& l, const float* routed,
                                const BlockQ8_1* routed_q8, const PlanarActQ8* routed_pq8,
                                int n_tokens);
  void SplitPrefillFinish(const DevLayer& l, float* out_moe, int n_tokens);
  bool BuildHotExpertCache(std::string* err);
  void DumpRouteCounts();
  void DumpSplitProf();
  void RunSharedExpert(const DevLayer& l, const float* x_ffn, const BlockQ8_1* x_ffn_q8,
                       const PlanarActQ8* x_ffn_pq8,
                       float* out_shexp, int n_tokens);
  void RunMoeBlock(const DevLayer& l, const float* x_ffn, const BlockQ8_1* x_ffn_q8,
                   const PlanarActQ8* x_ffn_pq8,
                   const float* routed, const BlockQ8_1* routed_q8,
                   const PlanarActQ8* routed_pq8,
                   float* out_moe, int n_tokens);
  struct BatchSlotSlice {
    int count{0};
    int total_rows{0};
    bool all_single{true};
    int slot_ids[kTreeMaxRows]{};
    int row_offset[kTreeMaxRows]{};
    int row_count[kTreeMaxRows]{};
    int pos[kTreeMaxRows]{};
    TreeFork fork[kTreeMaxRows]{};
    int snap_mat_off[kTreeMaxRows]{};
    int snap_conv_off[kTreeMaxRows]{};
    float* gdp_conv_base[kTreeMaxRows]{};
    float* gdp_state_base[kTreeMaxRows]{};
    const int32_t* page_table[kTreeMaxRows]{};
  };

  struct SlotState {
    std::vector<float*> gdp_state;
    std::vector<float*> gdp_conv;
    float*   d_h_last{nullptr};
    float*   d_logits{nullptr};
    int32_t* d_page_table{nullptr};
    std::vector<int32_t> pages;
    int pos{0};
    std::vector<int32_t> tokens;
    size_t turn_gen_start{0};
    bool has_logits{false};
    bool has_prev_h{false};
    bool has_cached_sampled{false};
    int32_t cached_sampled_tok{0};
    std::mt19937_64 rng{0x9E3779B97F4A7C15ULL};
    PromptLookupIndex lookup;
    int lookup_streak{0};
    ProbDeciles deciles;
  };

  void SaveActiveSlotMeta();
  void LoadActiveSlotMeta(int sid);
  bool EnsureSlotPages(int sid, int needed_tokens);
  void FreeSlotPages(int sid);
  void FinishStateRestore();
  int32_t SampleSlotToken(SlotState& sl, const SampleParams& sp);

  void RunMqaDsaBlock(const DevLayer& l, const float* x, const BlockQ8_1* x_q8,
                      const PlanarActQ8* x_pq8, float* out,
                      int n_tokens, int pos_start, const TreeFork& fork = {},
                      const BatchSlotSlice* batch = nullptr);
  void RunGdpBlock(const DevLayer& l, const float* x, const BlockQ8_1* x_q8,
                   const PlanarActQ8* x_pq8, float* out,
                   int n_tokens, bool save_rb_slots, const TreeFork& fork = {},
                   const BatchSlotSlice* batch = nullptr);
  void CanonicalizeGdpBank();
  void OverlayVisionEmbeddings(const int32_t* ids_host, int n_tokens, float* out_x_dev);
  void ForwardTrunkChunkDev(const int32_t* d_ids, int n_tokens, int pos_start,
                            bool compute_logits, int logits_token_idx,
                            bool save_rb_slots = false, bool embeds_ready = false,
                            bool screen_logits = false, double screen_margin = 0.0,
                            const TreeFork& fork = {},
                            const BatchSlotSlice* batch = nullptr);
  void ForwardTrunkChunk(const int32_t* ids_host, int n_tokens, int pos_start,
                         bool compute_logits, int logits_token_idx, bool save_rb_slots = false,
                         bool screen_logits = false, double screen_margin = 0.0,
                         const TreeFork& fork = {},
                         const BatchSlotSlice* batch = nullptr);
  void ForwardMtpBatch(const int32_t* next_ids_host, const float* h_prev_dev,
                       int n_tokens, int pos_start,
                       float* h_next_dev, bool compute_draft_tok, int32_t* out_draft_tok_host,
                       const TreeFork& fork = {}, const int32_t* page_table_override = nullptr,
                       const BatchKvArgs* batch_kv = nullptr,
                       const BatchSlotSlice* batch_slot = nullptr);
  void ForwardMtpStepDev(const int32_t* d_tok_in, const float* h_prev_dev, int pos,
                         float* h_next_dev, int32_t* d_tok_out);
  void ForwardMtpStep(int32_t tok, const float* h_prev_dev, int pos,
                      float* h_next_dev, int32_t* out_draft_tok_host);
  DraftPair ProposeDraftOne(int step, int32_t tok, const float* h_in_dev, int pos, float* h_out_dev);
  std::pair<DraftPair, DraftPair> ProposeDraftPair(int32_t t0, int32_t t1, const float* h0_dev, int pos,
                                                   float* h_out_2_dev);
  void ProposeDraftMultiSlot(int step, const int32_t* toks_host, const float* h_in_dev,
                             const BatchSlotSlice& mtp_batch, float* h_out_dev,
                             DraftPair* out_pairs_host);

  void SaveGdpSlot(int slot);     // 0..3 zero-replay rollback ring
  void RestoreGdpSlot(int slot);

  EngineOptions opts_;
  NemoConfig cfg_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  // Secondary stream for concurrent shortcut Routed-MoE overlap (TOBU_NEMO_OVERLAP_MOE=1)
  hipStream_t moe_stream_{nullptr};
  hipblasHandle_t blas_moe_{nullptr};
  hipEvent_t ev_moe_start_{nullptr};
  hipEvent_t ev_moe_done_{nullptr};

  // Dual-GPU split (TOBU_NEMO_SPLIT_R9700=1): R9700 dense/KV/GDP + iGPU routed MXFP4 experts
  bool split_r9700_{false};
  bool split_prof_{false};
  bool split_pf_bf16_{false};
  bool split_pf_i2r_bf16_{false};
  bool split_pf_overlap_{false};
  bool split_dynamic_lb_{true};
  bool split_exact_reduce_{true};
  double split_hot_experts_gb_{0.0};
  std::string split_route_save_path_;
  std::string split_route_file_path_;
  int  dev_dense_{0};
  int  dev_expert_{0};
  hipStream_t expert_stream_{nullptr};
  hipStream_t r9700_xfer_stream_{nullptr};
  hipEvent_t  ev_pf_r2i_ready_{nullptr};
  hipEvent_t  ev_pf_d2h_done_{nullptr};
  hipEvent_t  ev_pf_h2d_done_{nullptr};
  std::vector<void*> expert_allocs_;
  std::vector<void*> hot_allocs_;
  hipMemPool_t       hot_pool_{nullptr};
  size_t weight_bytes_expert_{0};
  size_t hot_cache_bytes_{0};
  int    hot_experts_per_layer_{0};
  void FreeHotExpertCache();
  SplitMoeSlot* split_slots_host_{nullptr};
  SplitMoeSlot* split_slots_dense_{nullptr};
  SplitMoeSlot* split_slots_expert_{nullptr};
  static constexpr size_t kSplitFlagsCount  = 40;  // 5 cache lines: [0]=dec r2i, [8]=dec i2r, [16]=pf r2i, [24]=pf i2r, [32]=timeout err
  static constexpr size_t kSplitErrFlagIdx  = 32;
  uint64_t*     split_flags_host_{nullptr};
  uint64_t*     split_flags_dense_{nullptr};
  uint64_t*     split_flags_expert_{nullptr};
  SplitFence    fence_;
  SplitProfRec* split_prof_host_{nullptr};
  SplitProfRec* split_prof_dense_{nullptr};
  SplitProfRec* split_prof_expert_{nullptr};
  uint64_t      split_seq_{0};
  uint32_t      split_prof_count_{0};
  // Reading prompts: mapped host buffers, the iGPU works in them directly
  struct SplitPfHostBuf {
    float*    h_lat_f32{nullptr};
    uint16_t* h_lat_bf16{nullptr};
    int32_t*  h_ids{nullptr};
    float*    h_w{nullptr};
    float*    d_igpu_lat_f32{nullptr};
    uint16_t* d_igpu_lat_bf16{nullptr};
    int32_t*  d_igpu_ids{nullptr};
    float*    d_igpu_w{nullptr};
  };
  SplitPfHostBuf split_pf_buf_{};
  uint16_t*     d_split_pf_lat_bf16_{nullptr};
  uint64_t*     d_pf_seq_{nullptr};        // sequence number on the card, copied behind the data to release the flag
  // Prefill wall-clock telemetry accumulators (when TOBU_NEMO_SPLIT_PROF=1)
  uint64_t      pf_prof_layers_{0};
  double        pf_prof_d2h_ms_{0.0};
  double        pf_prof_igpu_ms_{0.0};
  // Scratch of the card for its hot experts while writing
  MoeGroupedScratch r9700_moe_sc_{};
  float*        d_r9700_moe_h_{nullptr};
  PlanarActQ8   d_r9700_pq8_{};
  uint8_t*      d_pair_on_r9700_{nullptr};
  int32_t*      d_igpu_exp_ids_{nullptr};
  uint32_t*     d_route_counts_{nullptr};  // [40 * 512] counted uses per layer and expert (TOBU_NEMO_SPLIT_ROUTE_SAVE)
  float*        d_expert_moe_h_{nullptr};
  PlanarActQ8   d_expert_pq8_{};
  float*        d_expert_lat_{nullptr};
  int32_t*      d_expert_ids_{nullptr};
  float*        d_expert_w_{nullptr};
  float*        h_split_pf_lat_{nullptr};
  int32_t*      h_split_pf_ids_{nullptr};
  float*        h_split_pf_w_{nullptr};

  // GPU weights
  std::vector<void*> owned_allocs_;
  size_t weight_bytes_gpu_{0};
  DevTensor tok_embd_, output_, output_bf16_, output_draft_q4_, output_norm_, hc_head_read_;
  PlanarIq4Nl compact_draft_q4_{};
  int compact_draft_rows_{0};
  int compact_tail_start_{0};
  int compact_tail_bands_{0};
  int compact_ctx_cap_{4096};
  int compact_ctx_count_{0};
  int compact_ctx_slot_{-1};
  bool compact_ctx_extra_{true};
  bool compact_use_for_slot_{false};
  std::vector<uint8_t> token_latin_;
  std::vector<uint8_t> token_in_compact_;
  std::vector<uint32_t> compact_ctx_stamp_;
  uint32_t compact_stamp_cur_{0};
  std::vector<int32_t> compact_ctx_host_;
  int32_t* d_compact_id_map_{nullptr};
  void UpdateCompactDraftCtx();
  void AppendCompactCtxTokens(const int32_t* ids, int n);
  std::vector<DevLayer> layers_;

  // Per-layer GPU state
  // 32 GDP layers: state[h=24, v=64, d=128] F32 + conv[3, C=16896] F32
  std::vector<float*> gdp_state_;
  std::vector<float*> gdp_conv_;
  // Zero-copy GDP/conv bank for MTP-1..5 & Tree2 (8 matrix slots + 10 conv history slots, 0 B commit!)
  float* rb_gdp_all_{nullptr};
  float* rb_conv_all_{nullptr};
  GdpBankMap gdp_map_{};
  size_t gdp_layer_elems_{0};
  size_t conv_layer_elems_{0};
  // Saved trunk hidden state from previous token (for MTP blk.40 KV catch-up)
  float* d_h_prev_chunk_{nullptr};  // [B, 3072]
  bool   has_prev_h_{false};

  // 9 Attention layers (8 trunk + 1 MTP): FP16 KV + FP16 indexer K (contiguous or shared paged pool)
  std::vector<uint16_t*> kv_k_;
  std::vector<uint16_t*> kv_v_;
  std::vector<uint16_t*> idx_k_;
  bool paged_kv_{false};
  int  kv_pool_tokens_{0};
  int  kv_total_pages_{0};
  int  max_pages_per_slot_{0};
  std::vector<int32_t> free_pages_;
  int32_t* d_page_table_{nullptr};
  std::vector<SlotState> slots_;
  int active_slot_{0};

  // Reusable GPU activation scratch (sized for opts_.max_batch)
  int32_t*  d_tok_ids_{nullptr};
  int32_t*  d_vis_rows_{nullptr};
  int32_t*  d_verify_ids_{nullptr}; // [4] GPU-resident MTP draft+verify token IDs (zero draft sync!)
  float*    d_streams_{nullptr};    // [B, 3, 3072]
  float*    d_x_{nullptr};          // [B, 3072]
  float*    d_shortcut_{nullptr};   // [B, 3072]
  float*    d_cur_{nullptr};        // [B, 3072]
  float*    d_buf_a_{nullptr};      // [B, max(16896, 12288)]
  float*    d_buf_b_{nullptr};      // [B, max(16896, 12288)]
  float*    d_q_{nullptr};          // [B, 4096]
  float*    d_k_{nullptr};          // [B, 9216]
  float*    d_v_{nullptr};          // [B, 4608]
  float*    d_gate_{nullptr};       // [B, 1536]
  float*    d_alpha_{nullptr};      // [B, 24]
  float*    d_beta_{nullptr};       // [B, 72]
  float*    d_idx_q_{nullptr};      // [B, 512]
  float*    d_idx_k_{nullptr};      // [B, 128]
  float*    d_idx_w_{nullptr};      // [B, 4]
  DsaStreamScratch dsa_sc_{};       // Fixed 24 MiB streaming DSA indexer+TopK scratch (any ctx up to 1M!)
  int32_t*  d_idx_topk_{nullptr};   // [B, 2048]
  float*    d_router_logits_{nullptr}; // [B, 512]
  int32_t*  d_exp_ids_{nullptr};    // [B, 10]
  float*    d_exp_w_{nullptr};      // [B, 10]
  float*    d_lat_{nullptr};        // [B, 768]
  float*    d_moe_h_{nullptr};      // [B, 10, 4096]
  float*    d_moe_out_{nullptr};    // [B, 3072]
  float*    d_h_last_{nullptr};     // [3072]
  float*    d_h_mtp_{nullptr};      // [3072]
  float*    d_h_mtp_pair_{nullptr}; // [2 * 3072] sibling draft hidden states for PlanTree2!
  void*     d_draft_rank_tmp_{nullptr}; // [2 * 64 * 24 B] GPU top-2 ranker partials
  DraftPair* d_draft_pairs_{nullptr};   // [2] GPU->host 16B draft pairs
  float*    d_concat_{nullptr};     // [6144]
  float*    d_logits_{nullptr};     // [vocab]
  float*    d_logits_batch_{nullptr};// [4 * vocab] for batched multi-column MTP lm_head!
  int32_t*  d_head_topk_{nullptr};  // [4 * head_rescore_k] for 4-bit head + BF16 rescore!
  HeadScreenScratch head_sc_{};     // provably lossless Cauchy-Schwarz Q4 lm_head screen scratch
  const float* draft_prior_dev_ = nullptr;  // full-vocab prior scores for 32K+band draft LM head
  bool last_lm_head_used_screen_ = false;
  float*    d_argmax_vals_{nullptr};// [64]
  int32_t*  d_argmax_ids_{nullptr}; // [64]
  int32_t*  d_argmax_{nullptr};     // [4]
  float*    d_mqa_splitk_{nullptr}; // [4 * 16 * 32 * 258] (~2.1 MB) Split-K MQA FlashDecoding scratch
  BlockQ8_1* d_x_q8_{nullptr};      // [B, max(12288, 10*4096)/32]
  BlockQ8_1* d_shortcut_q8_{nullptr};// [B, E/32] fused pre-MoE Q8_1
  BlockQ8_1* d_x_q8_moe_{nullptr};  // [B, (10*4096)/32] dedicated moe_stream_ Q8_1 scratch
  PlanarActQ8 d_x_pq8_{};           // [B, max(12288, 10*4096)] planar dynamic Q8 activations!
  PlanarActQ8 d_shortcut_pq8_{};    // [B, E] fused pre-MoE planar Q8
  PlanarActQ8 d_x_pq8_moe_{};       // [B, 10*4096] dedicated moe_stream_ planar Q8 scratch
  bool        has_legacy_q8_1_{false}; // true iff any tensor uses IQ4_NL or Q6_K
  float*     d_moe_norm_{nullptr};  // [B, 768] dedicated moe_stream_ routed_norm buffer
  uint16_t*  d_bf16_w_{nullptr};    // [12288 * 3072] (~72 MiB) for hipBLAS prefill
  uint16_t*  d_bf16_x_{nullptr};    // [B * 12288]
  uint16_t*  d_bf16_w_moe_{nullptr};// [3072 * 3072] dedicated moe_stream_ BF16 weight scratch
  uint16_t*  d_bf16_x_moe_{nullptr};// [B * 3072] dedicated moe_stream_ BF16 act scratch
  MoeGroupedScratch moe_sc_{};      // Grouped-Expert iu8 WMMA MoE scratch (~80 MB @ B=2048)

  // Sequence state
  int pos_{0};
  std::vector<int32_t> tokens_;
  size_t turn_gen_start_{0};
  bool has_logits_{false};
  bool has_cached_sampled_{false};
  int32_t cached_sampled_tok_{0};
  std::mt19937_64 rng_{0x9E3779B97F4A7C15ULL};
  std::vector<float> host_logits_buf_;
  std::unordered_map<int, SlotSnapshot> snapshots_;

  // Native Pixtral vision encoder + content-addressed image embedding cache (LRU up to 32 images)
  struct CachedImage {
    int32_t img_id{0};
    int32_t n_vis{0};
    int32_t w_t{0};
    int32_t h_t{0};
    uint64_t last_use{0};
    std::vector<uint16_t> embd_bf16;  // [n_vis * n_embd]
  };
  NemoVisionEncoder vision_;
  std::unordered_map<int32_t, CachedImage> vis_by_id_;
  std::unordered_map<std::string, int32_t> vis_hash_to_id_;
  int32_t next_vis_id_{1};
  uint64_t vis_use_seq_{0};

  uint64_t total_cycles_{0};
  uint64_t total_drafted_{0};
  uint64_t total_accepted_{0};

  bool mtp_cap_depth_{false};  // TOBU_NEMO_MTP_CAP_DEPTH: --draft is the upper limit of the draft depth

  // Opt-in HIP-event per-phase profiler (TOBU_NEMO_PROFILE=1)
  struct ProfSpan {
    hipEvent_t start{nullptr};
    hipEvent_t stop{nullptr};
    ProfPhase  phase{ProfPhase::COUNT};
    int        mode{0};  // 0=prefill, 1=decode
  };
  static constexpr int kProfCap = 4096;
  static constexpr int kProfPhases = static_cast<int>(ProfPhase::COUNT);
  bool prof_enabled_{false};
  int  prof_mode_{0};
  int  prof_depth_{0};
  int  prof_count_{0};
  std::vector<ProfSpan> prof_spans_;
  double   prof_ms_[2][kProfPhases]{};
  uint64_t prof_calls_[2][kProfPhases]{};
  double   prof_wall_ms_[2]{};
  uint64_t prof_tokens_[2]{};

  void ProfInit();
  void ProfDestroy();
  void ProfFlush();
  void ProfDump(const char* tag, int mode, int n_tok, double wall_ms,
                const double prev_ms[kProfPhases], const uint64_t prev_calls[kProfPhases]);
  int  ProfBegin(ProfPhase p);
  void ProfEnd(int idx);

  struct ProfScope {
    NemoEngine* eng;
    int idx;
    ProfScope(NemoEngine* e, ProfPhase p) : eng(e), idx(e->ProfBegin(p)) {}
    ~ProfScope() { eng->ProfEnd(idx); }
  };
};

}  // namespace tobu::nemo
