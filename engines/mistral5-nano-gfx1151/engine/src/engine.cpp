// tobu-nemochonk: Full NemoChonk-Nano-95B-A7B HIP execution engine implementation.
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "kernels.hpp"

#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>

namespace tobu::nemo {

namespace {

#define HIP_CHECK(expr)                                                          \
  do {                                                                           \
    hipError_t _e = (expr);                                                      \
    if (_e != hipSuccess) {                                                      \
      std::fprintf(stderr, "[tobu-nemochonk] HIP error %d (%s) at %s:%d\n",      \
                   static_cast<int>(_e), hipGetErrorString(_e), __FILE__, __LINE__); \
      return false;                                                              \
    }                                                                            \
  } while (0)

static int g_no_managed_dev = -1;

void* AllocTracked(std::vector<void*>& list, size_t bytes, bool zero = false) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  hipError_t e = hipMalloc(&p, bytes);
  if (e != hipSuccess) {
    (void)hipGetLastError();
    int cur_dev = -1;
    if (g_no_managed_dev >= 0) (void)hipGetDevice(&cur_dev);
    if (g_no_managed_dev >= 0 && cur_dev == g_no_managed_dev) {
      std::fprintf(stderr, "[tobu-nemochonk] AllocTracked(%zu MiB) on discrete dev %d OOM (managed fallback disabled): %d (%s)\n",
                   bytes >> 20, cur_dev, static_cast<int>(e), hipGetErrorString(e));
      return nullptr;
    }
    e = hipMallocManaged(&p, bytes, hipMemAttachGlobal);
    if (e == hipSuccess && p) {
      if (hipMemAdvise(p, bytes, hipMemAdviseSetCoarseGrain, 0) != hipSuccess) {
        (void)hipGetLastError();
      }
    } else {
      std::fprintf(stderr, "[tobu-nemochonk] AllocTracked(%zu MiB) failed: %d (%s)\n",
                   bytes >> 20, static_cast<int>(e), hipGetErrorString(e));
      return nullptr;
    }
  }
  if (zero) (void)hipMemset(p, 0, bytes);
  list.push_back(p);
  return p;
}

}  // namespace

NemoEngine::~NemoEngine() { Unload(); }

void NemoEngine::Unload() {
  ProfDestroy();
  if (ev_moe_start_) { (void)hipEventDestroy(ev_moe_start_); ev_moe_start_ = nullptr; }
  if (ev_moe_done_)  { (void)hipEventDestroy(ev_moe_done_);  ev_moe_done_  = nullptr; }
  if (moe_stream_) {
    (void)hipStreamSynchronize(moe_stream_);
    (void)hipStreamDestroy(moe_stream_);
    moe_stream_ = nullptr;
  }
  if (blas_moe_) {
    (void)hipblasDestroy(blas_moe_);
    blas_moe_ = nullptr;
  }
  if (stream_) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
  if (split_r9700_) {
    if (d_route_counts_ && !split_route_save_path_.empty()) DumpRouteCounts();
    if (split_prof_ && (split_prof_count_ > 0 || pf_prof_layers_ > 0)) DumpSplitProf();
    (void)hipSetDevice(dev_dense_);
    for (hipEvent_t* ev : {&ev_pf_r2i_ready_, &ev_pf_d2h_done_, &ev_pf_h2d_done_}) {
      if (*ev) { (void)hipEventDestroy(*ev); *ev = nullptr; }
    }
    if (r9700_xfer_stream_) {
      (void)hipStreamSynchronize(r9700_xfer_stream_);
      (void)hipStreamDestroy(r9700_xfer_stream_);
      r9700_xfer_stream_ = nullptr;
    }
    (void)hipSetDevice(dev_expert_);
    if (expert_stream_) {
      (void)hipStreamSynchronize(expert_stream_);
      (void)hipStreamDestroy(expert_stream_);
      expert_stream_ = nullptr;
    }
    for (void* p : expert_allocs_) {
      if (p) (void)hipFree(p);
    }
    expert_allocs_.clear();
    if (split_slots_host_) { (void)hipHostFree(split_slots_host_); split_slots_host_ = nullptr; }
    fence_.Disarm();
    if (split_flags_host_) { (void)hipHostFree(split_flags_host_); split_flags_host_ = nullptr; }
    if (split_prof_host_)  { (void)hipHostFree(split_prof_host_);  split_prof_host_  = nullptr; }
    if (h_split_pf_lat_)   { (void)hipHostFree(h_split_pf_lat_);   h_split_pf_lat_   = nullptr; }
    if (h_split_pf_ids_)   { (void)hipHostFree(h_split_pf_ids_);   h_split_pf_ids_   = nullptr; }
    if (h_split_pf_w_)     { (void)hipHostFree(h_split_pf_w_);     h_split_pf_w_     = nullptr; }
    for (void* p : {static_cast<void*>(split_pf_buf_.h_lat_f32), static_cast<void*>(split_pf_buf_.h_lat_bf16),
                    static_cast<void*>(split_pf_buf_.h_ids), static_cast<void*>(split_pf_buf_.h_w)}) {
      if (p) (void)hipHostFree(p);
    }
    split_pf_buf_ = SplitPfHostBuf{};
    split_slots_dense_ = nullptr;
    split_slots_expert_ = nullptr;
    split_flags_dense_ = nullptr;
    split_flags_expert_ = nullptr;
    split_prof_dense_ = nullptr;
    split_prof_expert_ = nullptr;
    split_prof_count_ = 0;
    pf_prof_layers_ = 0;
    pf_prof_d2h_ms_ = 0.0;
    pf_prof_igpu_ms_ = 0.0;
    split_prof_ = false;
    d_pf_seq_ = nullptr;
    d_split_pf_lat_bf16_ = nullptr;
    r9700_moe_sc_ = MoeGroupedScratch{};
    d_r9700_moe_h_ = nullptr;
    d_r9700_pq8_ = PlanarActQ8{};
    d_pair_on_r9700_ = nullptr;
    d_igpu_exp_ids_ = nullptr;
    d_route_counts_ = nullptr;
    d_expert_moe_h_ = nullptr;
    d_expert_pq8_ = PlanarActQ8{};
    d_expert_lat_ = nullptr;
    d_expert_ids_ = nullptr;
    d_expert_w_ = nullptr;
    split_seq_ = 0;
    weight_bytes_expert_ = 0;
    (void)hipSetDevice(dev_dense_);
    FreeHotExpertCache();
    g_no_managed_dev = -1;
    split_r9700_ = false;
  }
  if (blas_) {
    (void)hipblasDestroy(blas_);
    blas_ = nullptr;
  }
  vision_.Unload();
  vis_by_id_.clear();
  vis_hash_to_id_.clear();
  next_vis_id_ = 1;
  vis_use_seq_ = 0;
  for (void* p : owned_allocs_) {
    if (p) (void)hipFree(p);
  }
  owned_allocs_.clear();
  output_bf16_ = DevTensor{};
  output_draft_q4_ = DevTensor{};
  compact_draft_q4_ = PlanarIq4Nl{};
  compact_draft_rows_ = 0;
  compact_tail_start_ = 0;
  compact_tail_bands_ = 0;
  compact_ctx_count_ = 0;
  compact_ctx_slot_ = -1;
  compact_use_for_slot_ = false;
  token_latin_.clear();
  token_in_compact_.clear();
  compact_ctx_stamp_.clear();
  compact_stamp_cur_ = 0;
  compact_ctx_host_.clear();
  d_compact_id_map_ = nullptr;
  head_sc_ = HeadScreenScratch{};
  FreePfCard();
  if (head_picks_host_) { (void)hipHostFree(head_picks_host_); head_picks_host_ = nullptr; }
  dsa_sc_ = DsaStreamScratch{};
  layers_.clear();
  gdp_state_.clear();
  gdp_conv_.clear();
  kv_k_.clear();
  kv_v_.clear();
  idx_k_.clear();
  slots_.clear();
  free_pages_.clear();
  d_page_table_ = nullptr;
  paged_kv_ = false;
  kv_pool_tokens_ = 0;
  kv_total_pages_ = 0;
  max_pages_per_slot_ = 0;
  active_slot_ = 0;
  snapshots_.clear();
  weight_bytes_gpu_ = 0;
  pos_ = 0;
  tokens_.clear();
  turn_gen_start_ = 0;
  has_logits_ = false;
  has_prev_h_ = false;
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
}

static QuantMode ParseQuantEnv(const char* name, QuantMode def_val) {
  const char* v = std::getenv(name);
  if (!v || !v[0]) return def_val;
  if (std::strcmp(v, "bf16") == 0 || std::strcmp(v, "BF16") == 0) return QuantMode::BF16;
  if (std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "Q8_0") == 0 || std::strcmp(v, "q8") == 0) return QuantMode::Q8_0;
  if (std::strcmp(v, "q6_k") == 0 || std::strcmp(v, "Q6_K") == 0 || std::strcmp(v, "q6") == 0) return QuantMode::Q6_K;
  if (std::strcmp(v, "iq4_nl") == 0 || std::strcmp(v, "IQ4_NL") == 0 || std::strcmp(v, "iq4") == 0 || std::strcmp(v, "q4") == 0) return QuantMode::IQ4_NL;
  if (std::strcmp(v, "native") == 0 || std::strcmp(v, "f32") == 0) return QuantMode::NATIVE;
  return def_val;
}

static const char* QuantModeName(QuantMode m) {
  switch (m) {
    case QuantMode::NATIVE: return "native";
    case QuantMode::BF16:   return "bf16";
    case QuantMode::Q8_0:   return "q8_0";
    case QuantMode::Q6_K:   return "q6_k";
    case QuantMode::IQ4_NL: return "iq4_nl";
    default:                return "?";
  }
}

bool NemoEngine::Load(const std::string& gguf_path, const EngineOptions& opts, std::string* err) {
  Unload();
  opts_ = opts;
  if (const char* env_q8 = std::getenv("TOBU_NEMO_Q8_NONEXP")) {
    opts_.q8_non_experts = (std::strcmp(env_q8, "0") != 0);
  }
  if (const char* env_fast = std::getenv("TOBU_NEMO_FAST")) {
    opts_.fast_mode = (std::strcmp(env_fast, "0") != 0 && env_fast[0] != '\0');
  }
  QuantMode base_q = opts_.q8_non_experts ? QuantMode::Q8_0 : QuantMode::NATIVE;
  if (!opts_.q8_non_experts) {
    // Exact BF16 reference mode: disable fast_mode & draft_q4_head unless explicitly overridden
    opts_.fast_mode = false;
    opts_.draft_q4_head = false;
    opts_.head_screen = false;
  }
  QuantMode def_gdp_kvq = opts_.fast_mode ? QuantMode::IQ4_NL : base_q;
  QuantMode def_lmhead  = opts_.fast_mode ? QuantMode::IQ4_NL : base_q;
  if (opts_.fast_mode && opts_.head_rescore_k == 0) opts_.head_rescore_k = 1024;
  opts_.quant_gdp    = ParseQuantEnv("TOBU_NEMO_QUANT_GDP",    base_q);
  bool has_gdp_ov    = (std::getenv("TOBU_NEMO_QUANT_GDP") != nullptr);
  opts_.quant_gdp_k  = ParseQuantEnv("TOBU_NEMO_QUANT_GDP_K",  has_gdp_ov ? opts_.quant_gdp : def_gdp_kvq);
  opts_.quant_gdp_v  = ParseQuantEnv("TOBU_NEMO_QUANT_GDP_V",  has_gdp_ov ? opts_.quant_gdp : def_gdp_kvq);
  opts_.quant_gdp_q  = ParseQuantEnv("TOBU_NEMO_QUANT_GDP_Q",  has_gdp_ov ? opts_.quant_gdp : def_gdp_kvq);
  opts_.quant_gdp_og = ParseQuantEnv("TOBU_NEMO_QUANT_GDP_OG", opts_.quant_gdp);
  opts_.quant_attn   = ParseQuantEnv("TOBU_NEMO_QUANT_ATTN",   base_q);
  opts_.quant_dense  = ParseQuantEnv("TOBU_NEMO_QUANT_DENSE",  base_q);
  opts_.quant_shexp  = ParseQuantEnv("TOBU_NEMO_QUANT_SHEXP",  opts_.quant_dense);
  opts_.quant_latent = ParseQuantEnv("TOBU_NEMO_QUANT_LATENT", base_q);
  opts_.quant_lmhead = ParseQuantEnv("TOBU_NEMO_QUANT_LMHEAD", def_lmhead);
  opts_.quant_router = ParseQuantEnv("TOBU_NEMO_QUANT_ROUTER", QuantMode::NATIVE);
  if (const char* env_hr = std::getenv("TOBU_NEMO_HEAD_RESCORE")) {
    opts_.head_rescore_k = std::max(0, std::atoi(env_hr));
  }
  if (const char* env_dq4 = std::getenv("TOBU_NEMO_DRAFT_Q4_HEAD")) {
    opts_.draft_q4_head = (std::strcmp(env_dq4, "0") != 0 && env_dq4[0] != '\0');
  }
  if (const char* env_hs = std::getenv("TOBU_NEMO_HEAD_SCREEN")) {
    opts_.head_screen = (std::strcmp(env_hs, "0") != 0 && env_hs[0] != '\0');
  }
  if (const char* env_ov = std::getenv("TOBU_NEMO_OVERLAP_MOE")) {
    opts_.overlap_moe = (std::strcmp(env_ov, "0") != 0 && env_ov[0] != '\0');
  }
  if (const char* env_mbf = std::getenv("TOBU_NEMO_MOE_BF16")) {
    opts_.moe_bf16 = (std::strcmp(env_mbf, "0") != 0 && env_mbf[0] != '\0');
  }

  split_r9700_ = false;
  split_prof_ = false;
  split_pf_bf16_ = false;
  split_pf_i2r_bf16_ = false;
  pf_card_share_ = 0.0f;
  split_pf_overlap_ = false;
  split_dynamic_lb_ = true;
  split_exact_reduce_ = true;
  split_hot_experts_gb_ = 0.0;
  split_route_save_path_.clear();
  split_route_file_path_.clear();
  auto parse_bool_env = [](const char* name, bool def_v) -> bool {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_v;
    return (std::strcmp(v, "0") != 0);
  };
  split_r9700_       = parse_bool_env("TOBU_NEMO_SPLIT_R9700", false);
  split_prof_        = parse_bool_env("TOBU_NEMO_SPLIT_PROF", false);
  split_pf_bf16_     = parse_bool_env("TOBU_NEMO_SPLIT_PF_BF16", false);
  split_pf_i2r_bf16_ = parse_bool_env("TOBU_NEMO_SPLIT_PF_I2R_BF16", false);
  if (const char* v = std::getenv("TOBU_NEMO_SPLIT_PF_CARD")) pf_card_share_ = std::max(0.0f, std::min(0.9f, static_cast<float>(std::atof(v))));
  split_pf_overlap_  = parse_bool_env("TOBU_NEMO_SPLIT_PF_OVERLAP", false);
  split_dynamic_lb_  = parse_bool_env("TOBU_NEMO_SPLIT_DYNAMIC_LB", true);
  if (const char* v = std::getenv("TOBU_NEMO_SPLIT_LB_IGPU_US")) lb_igpu_exp_us_ = static_cast<float>(std::atof(v));
  if (const char* v = std::getenv("TOBU_NEMO_SPLIT_LB_DENSE_SUB_US")) lb_dense_sub_us_ = static_cast<float>(std::atof(v));
  split_exact_reduce_= parse_bool_env("TOBU_NEMO_SPLIT_EXACT_REDUCE", true);
  mtp_cap_depth_        = parse_bool_env("TOBU_NEMO_MTP_CAP_DEPTH", false);
  if (const char* env_he = std::getenv("TOBU_NEMO_SPLIT_HOT_EXPERTS_GB")) {
    if (env_he[0]) split_hot_experts_gb_ = std::max(0.0, std::atof(env_he));
  }
  if (const char* env_rs = std::getenv("TOBU_NEMO_SPLIT_ROUTE_SAVE")) {
    if (env_rs[0]) split_route_save_path_ = env_rs;
  }
  if (const char* env_rf = std::getenv("TOBU_NEMO_SPLIT_ROUTE_FILE")) {
    if (env_rf[0]) split_route_file_path_ = env_rf;
  }

  // Unlock native gfx1151 BF16->F32 WMMA kernels in hipBLASLt (unless caller explicitly overrides)
  setenv("ROCBLAS_USE_HIPBLASLT", "1", 0);

  GgufFile gf;
  if (!gf.Open(gguf_path, err)) return false;
  auto weights_opt = NemoWeights::Bind(gf, err);
  if (!weights_opt) return false;
  cfg_ = weights_opt->cfg;
  const auto& w = *weights_opt;

  if (split_r9700_) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 2) {
      if (err) *err = "TOBU_NEMO_SPLIT_R9700 requires >=2 HIP devices (gfx1151 + gfx1201)";
      return false;
    }
    dev_dense_ = -1;
    dev_expert_ = -1;
    for (int d = 0; d < ndev; ++d) {
      hipDeviceProp_t prop{};
      if (hipGetDeviceProperties(&prop, d) != hipSuccess) continue;
      std::string arch(prop.gcnArchName);
      if (dev_dense_ < 0 && (arch.find("gfx1201") != std::string::npos || arch.find("gfx1200") != std::string::npos)) {
        dev_dense_ = d;
      } else if (dev_expert_ < 0 && (arch.find("gfx1151") != std::string::npos || arch.find("gfx1150") != std::string::npos)) {
        dev_expert_ = d;
      }
    }
    if (dev_dense_ < 0 || dev_expert_ < 0) {
      if (err) *err = "TOBU_NEMO_SPLIT_R9700 could not find both gfx1201 (R9700) and gfx1151 (iGPU)";
      return false;
    }
    opts_.device_id = dev_dense_;
    g_no_managed_dev = dev_dense_;
    HIP_CHECK(hipSetDevice(dev_expert_));
    HIP_CHECK(hipStreamCreateWithFlags(&expert_stream_, hipStreamNonBlocking));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&split_slots_host_),
                            static_cast<size_t>(kSplitRingSlots) * sizeof(SplitMoeSlot),
                            hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&split_flags_host_),
                            kSplitFlagsCount * sizeof(uint64_t),
                            hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(split_slots_host_, 0, static_cast<size_t>(kSplitRingSlots) * sizeof(SplitMoeSlot));
    std::memset(split_flags_host_, 0, kSplitFlagsCount * sizeof(uint64_t));
    fence_.Arm(split_flags_host_ + kSplitErrFlagIdx);
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_slots_expert_), split_slots_host_, 0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_flags_expert_), split_flags_host_, 0));
    if (split_prof_) {
      HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&split_prof_host_),
                              static_cast<size_t>(kSplitProfCap) * sizeof(SplitProfRec),
                              hipHostMallocMapped | hipHostMallocCoherent));
      std::memset(split_prof_host_, 0, static_cast<size_t>(kSplitProfCap) * sizeof(SplitProfRec));
      HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_prof_expert_), split_prof_host_, 0));
    }
    HIP_CHECK(hipSetDevice(dev_dense_));
    HIP_CHECK(hipStreamCreateWithFlags(&r9700_xfer_stream_, hipStreamNonBlocking));
    const unsigned int pf_ev_flags = split_prof_ ? 0u : hipEventDisableTiming;
    for (hipEvent_t* ev : {&ev_pf_r2i_ready_, &ev_pf_d2h_done_, &ev_pf_h2d_done_}) HIP_CHECK(hipEventCreateWithFlags(ev, pf_ev_flags));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_slots_dense_), split_slots_host_, 0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_flags_dense_), split_flags_host_, 0));
    if (split_prof_) {
      HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&split_prof_dense_), split_prof_host_, 0));
    }
    split_seq_ = 0;
    split_prof_count_ = 0;
  }

  HIP_CHECK(hipSetDevice(opts_.device_id));
  HIP_CHECK(hipStreamCreate(&stream_));
  if (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS) {
    if (err) *err = "hipblasCreate failed";
    return false;
  }
  if (opts_.overlap_moe && !split_r9700_) {
    HIP_CHECK(hipStreamCreateWithFlags(&moe_stream_, hipStreamNonBlocking));
    if (hipblasCreate(&blas_moe_) != HIPBLAS_STATUS_SUCCESS) {
      if (err) *err = "hipblasCreate(moe) failed";
      return false;
    }
    HIP_CHECK(hipEventCreateWithFlags(&ev_moe_start_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_moe_done_, hipEventDisableTiming));
  }
  ProfInit();

  // Second expert matrix by column instead of by row: writing reads only the columns whose input is not zero, same bits.
  const char* env_col = std::getenv("TOBU_NEMO_DOWN_COL");
  const bool down_col = env_col == nullptr || std::atoi(env_col) != 0;
  std::fprintf(stderr, "[nemo] second expert matrix by column: %d\n", down_col && opts_.moe_bf16 ? 1 : 0);

  uint16_t* stage_bf16 = nullptr;
  size_t stage_cap = 0;
  auto ensure_stage = [&](size_t bytes) -> uint16_t* {
    if (bytes <= stage_cap) return stage_bf16;
    if (stage_bf16) (void)hipFree(stage_bf16);
    stage_bf16 = nullptr;
    stage_cap = 0;
    if (hipMalloc(&stage_bf16, bytes) != hipSuccess) return nullptr;
    stage_cap = bytes;
    return stage_bf16;
  };
  uint16_t* stage_expert = nullptr;
  size_t stage_expert_cap = 0;
  auto ensure_stage_expert = [&](size_t bytes) -> uint16_t* {
    if (bytes <= stage_expert_cap) return stage_expert;
    if (stage_expert) (void)hipFree(stage_expert);
    stage_expert = nullptr;
    stage_expert_cap = 0;
    if (hipMalloc(&stage_expert, bytes) != hipSuccess) return nullptr;
    stage_expert_cap = bytes;
    return stage_expert;
  };

  // Drop mmap'd GGUF pages right after each upload, so peak RAM is about the GPU copy alone
  // instead of GPU copy + whole file (load stalled on a node with other residents, 20.12.2026).
  // Only ranges inside the read-only private file mapping; a later read just refaults from the file.
  const uintptr_t map_lo = reinterpret_cast<uintptr_t>(gf.Base());
  const uintptr_t map_hi = map_lo + gf.FileSize();
  const long sc_page = sysconf(_SC_PAGESIZE);
  const uintptr_t page = static_cast<uintptr_t>(sc_page > 0 ? sc_page : 4096);
  // Pinned bounce buffer: HIP never sees the mmap pages, so MADV_DONTNEED really frees them.
  struct Bounce {
    void* p = nullptr;
    bool failed = false;  // hipHostMalloc failed once: do not retry for every tensor
    ~Bounce() { if (p) (void)hipHostFree(p); }
  } bounce;
  constexpr size_t kBounce = size_t(256) << 20;
  auto copy_from_map = [&](void* dst, const void* src, size_t n) -> hipError_t {
    const uintptr_t s = reinterpret_cast<uintptr_t>(src);
    if (!(map_lo && s >= map_lo && s + n <= map_hi) || n < (size_t(1) << 20)) {
      return hipMemcpy(dst, src, n, hipMemcpyHostToDevice);
    }
    if (bounce.failed) return hipMemcpy(dst, src, n, hipMemcpyHostToDevice);
    if (!bounce.p && hipHostMalloc(&bounce.p, kBounce, hipHostMallocDefault) != hipSuccess) {
      bounce.p = nullptr;
      bounce.failed = true;
      (void)hipGetLastError();
      return hipMemcpy(dst, src, n, hipMemcpyHostToDevice);
    }
    for (size_t off = 0; off < n; off += kBounce) {
      const size_t len = std::min(kBounce, n - off);
      std::memcpy(bounce.p, static_cast<const uint8_t*>(src) + off, len);
      hipError_t e = hipMemcpy(static_cast<uint8_t*>(dst) + off, bounce.p, len, hipMemcpyHostToDevice);
      if (e != hipSuccess) return e;
      const uintptr_t a = (s + off + page - 1) & ~(page - 1), b = (s + off + len) & ~(page - 1);
      if (b > a) (void)madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
    }
    return hipSuccess;
  };

  auto upload = [&](const TensorView& tv, DevTensor& dst, QuantMode qmode, bool force_f32 = false) -> bool {
    if (tv.empty()) return true;
    dst.cols = static_cast<int>(tv.cols());
    dst.rows = static_cast<int>(tv.rows() * tv.experts());
    if (force_f32 && tv.type != GgmlType::F32) {
      size_t n_elems = static_cast<size_t>(dst.cols) * dst.rows;
      std::vector<float> tmp_f32(n_elems);
      if (tv.type == GgmlType::F16) {
        const auto* s = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n_elems; ++i) tmp_f32[i] = F16ToF32(s[i]);
      } else if (tv.type == GgmlType::BF16) {
        const auto* s = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n_elems; ++i) tmp_f32[i] = Bf16ToF32(s[i]);
      } else {
        return false;
      }
      size_t nb = n_elems * sizeof(float);
      void* p = AllocTracked(owned_allocs_, nb);
      if (!p) return false;
      if (hipMemcpy(p, tmp_f32.data(), nb, hipMemcpyHostToDevice) != hipSuccess) return false;
      dst.ptr = p;
      dst.type = GgmlType::F32;
      dst.nbytes = nb;
      weight_bytes_gpu_ += nb;
      return true;
    }

    // Optional F32 -> BF16 repack (e.g. router if TOBU_NEMO_QUANT_ROUTER=bf16)
    if (qmode == QuantMode::BF16 && tv.type == GgmlType::F32 && tv.experts() == 1) {
      size_t src_bytes = tv.nbytes();
      size_t dst_bytes = static_cast<size_t>(tv.rows()) * tv.cols() * sizeof(uint16_t);
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_bf = AllocTracked(owned_allocs_, dst_bytes);
      if (!d_bf) return false;
      LaunchRepackF32ToBf16(reinterpret_cast<const float*>(tmp), static_cast<uint16_t*>(d_bf),
                            static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr = d_bf;
      dst.type = GgmlType::BF16;
      dst.nbytes = dst_bytes;
      weight_bytes_gpu_ += dst_bytes;
      return true;
    }

    // Load-time Planar MXFP4 split (zero re-quantization, 16B-aligned uint4 + pre-swizzled UE8M0 scales!)
    if (tv.type == GgmlType::MXFP4 && tv.experts() > 1 && (tv.rows() % 32 == 0) && (tv.cols() % 32 == 0)) {
      const bool on_expert_dev = split_r9700_;
      size_t src_bytes = tv.nbytes();
      if (on_expert_dev) {
        if (hipSetDevice(dev_expert_) != hipSuccess) return false;
      }
      uint16_t* tmp = on_expert_dev ? ensure_stage_expert(src_bytes) : ensure_stage(src_bytes);
      if (!tmp) {
        if (on_expert_dev) (void)hipSetDevice(dev_dense_);
        return false;
      }
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) {
        if (on_expert_dev) (void)hipSetDevice(dev_dense_);
        return false;
      }
      int raw_row = static_cast<int>(tv.cols() / 2);
      int row_gap = (raw_row >= 1024 && (raw_row % 512 == 0)) ? 128 : 0;
      const bool col = down_col && opts_.moe_bf16 && tv.rows() == 768 && tv.cols() == 4096;  // the second expert matrix
      int stride  = col ? raw_row : raw_row + row_gap;
      size_t w_bytes  = static_cast<size_t>(tv.experts()) * tv.rows() * stride;
      size_t sc_bytes = static_cast<size_t>(tv.experts()) * (tv.rows() / 32) * (tv.cols() / 32) * 32;
      auto& alloc_vec = on_expert_dev ? expert_allocs_ : owned_allocs_;
      void* d_w  = AllocTracked(alloc_vec, w_bytes);
      void* d_sc = AllocTracked(alloc_vec, sc_bytes);
      if (!d_w || !d_sc) {
        if (on_expert_dev) (void)hipSetDevice(dev_dense_);
        return false;
      }
      PlanarMxfp4 pmx{static_cast<uint8_t*>(d_w), static_cast<uint8_t*>(d_sc), stride, col};
      hipStream_t st = on_expert_dev ? expert_stream_ : stream_;
      if (col) {
        uint32_t* low = static_cast<uint32_t*>(AllocTracked(alloc_vec, sizeof(uint32_t), true));  // on the GPU that counts
        if (!low) {
          if (on_expert_dev) (void)hipSetDevice(dev_dense_);
          return false;
        }
        LaunchRepackMxfp4ToCol(reinterpret_cast<const BlockMxfp4*>(tmp), pmx, low,
                               static_cast<int>(tv.experts()), static_cast<int>(tv.cols()), st);
        uint32_t n_low = 1;
        if (hipStreamSynchronize(st) != hipSuccess ||
            hipMemcpy(&n_low, low, sizeof n_low, hipMemcpyDeviceToHost) != hipSuccess) {
          if (on_expert_dev) (void)hipSetDevice(dev_dense_);
          return false;
        }
        if (n_low != 0) {  // the reading kernel does not take these scales: store this matrix by row, same buffer
          std::fprintf(stderr, "[nemo] second expert matrix stored by row: %u scale codes below 2\n", n_low);
          pmx.col = false;
        }
      }
      if (!pmx.col) {
        LaunchRepackMxfp4ToPlanar(reinterpret_cast<const BlockMxfp4*>(tmp), pmx,
                                  static_cast<int>(tv.experts()), static_cast<int>(tv.rows()),
                                  static_cast<int>(tv.cols()), st);
        if (hipStreamSynchronize(st) != hipSuccess) {
          if (on_expert_dev) (void)hipSetDevice(dev_dense_);
          return false;
        }
      }
      if (on_expert_dev) {
        if (hipSetDevice(dev_dense_) != hipSuccess) return false;
        weight_bytes_expert_ += w_bytes + sc_bytes;
      } else {
        weight_bytes_gpu_ += w_bytes + sc_bytes;
      }
      dst.ptr    = pmx.w;
      dst.type   = GgmlType::MXFP4;
      dst.nbytes = src_bytes;
      dst.pmx    = pmx;
      return true;
    }

    // Load-time Planar IQ4_NL repack (16B-aligned packed nibbles + ROW_GAP=128 + pre-swizzled BF16 scales!)
    if (qmode == QuantMode::IQ4_NL && tv.type == GgmlType::BF16 && tv.experts() == 1 &&
        (tv.cols() % 64 == 0) && (tv.rows() % 32 == 0)) {
      size_t src_bytes = tv.nbytes();
      int stride = static_cast<int>(tv.cols() / 2) + 128;
      size_t w_bytes  = static_cast<size_t>(tv.rows()) * stride;
      size_t sc_bytes = static_cast<size_t>(tv.rows() / 32) * (tv.cols() / 32) * 32 * sizeof(uint16_t);
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_w  = AllocTracked(owned_allocs_, w_bytes);
      void* d_sc = AllocTracked(owned_allocs_, sc_bytes);
      if (!d_w || !d_sc) return false;
      PlanarIq4Nl piq4{static_cast<uint8_t*>(d_w), static_cast<uint16_t*>(d_sc), stride};
      LaunchRepackBf16ToPlanarIq4(tmp, piq4, static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr    = piq4.w;
      dst.type   = GgmlType::IQ4_NL;
      dst.nbytes = RowBytes(GgmlType::IQ4_NL, tv.cols()) * tv.rows();
      dst.piq4   = piq4;
      weight_bytes_gpu_ += w_bytes + sc_bytes;
      return true;
    }

    // Fallback load-time least-squares BF16 -> BlockIq4Nl repack (rows not multiple of 32)
    if (qmode == QuantMode::IQ4_NL && tv.type == GgmlType::BF16 && tv.experts() == 1 && (tv.cols() % 32 == 0)) {
      has_legacy_q8_1_ = true;
      size_t src_bytes = tv.nbytes();
      size_t q4_bytes = RowBytes(GgmlType::IQ4_NL, tv.cols()) * tv.rows();
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_q4 = AllocTracked(owned_allocs_, q4_bytes);
      if (!d_q4) return false;
      LaunchRepackBf16ToIq4Nl(tmp, static_cast<BlockIq4Nl*>(d_q4),
                              static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr = d_q4;
      dst.type = GgmlType::IQ4_NL;
      dst.nbytes = q4_bytes;
      weight_bytes_gpu_ += q4_bytes;
      return true;
    }

    // Load-time RTN BF16 -> Q6_K repack (cols must be multiple of 256)
    if (qmode == QuantMode::Q6_K && tv.type == GgmlType::BF16 && tv.experts() == 1 && (tv.cols() % 256 == 0)) {
      has_legacy_q8_1_ = true;
      size_t src_bytes = tv.nbytes();
      size_t q6_bytes = RowBytes(GgmlType::Q6_K, tv.cols()) * tv.rows();
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_q6 = AllocTracked(owned_allocs_, q6_bytes);
      if (!d_q6) return false;
      LaunchRepackBf16ToQ6_K(tmp, static_cast<BlockQ6_K*>(d_q6),
                             static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr = d_q6;
      dst.type = GgmlType::Q6_K;
      dst.nbytes = q6_bytes;
      weight_bytes_gpu_ += q6_bytes;
      return true;
    }

    // Load-time Planar Q8 repack (16B-aligned int8 + ROW_GAP=128 + pre-swizzled BF16 scales -> 22+ TOPS WMMA!)
    if (qmode == QuantMode::Q8_0 && tv.type == GgmlType::BF16 && tv.experts() == 1 &&
        (tv.cols() % 32 == 0) && (tv.rows() % 32 == 0)) {
      size_t src_bytes = tv.nbytes();
      int stride = static_cast<int>(tv.cols()) + 128;
      size_t w_bytes  = static_cast<size_t>(tv.rows()) * stride;
      size_t sc_bytes = static_cast<size_t>(tv.rows() / 32) * (tv.cols() / 32) * 32 * sizeof(uint16_t);
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_w  = AllocTracked(owned_allocs_, w_bytes);
      void* d_sc = AllocTracked(owned_allocs_, sc_bytes);
      if (!d_w || !d_sc) return false;
      PlanarQ8 pq8{static_cast<int8_t*>(d_w), static_cast<uint16_t*>(d_sc), stride};
      LaunchRepackBf16ToPlanarQ8(tmp, pq8, static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr    = pq8.w;
      dst.type   = GgmlType::Q8_0;
      dst.nbytes = RowBytes(GgmlType::Q8_0, tv.cols()) * tv.rows();
      dst.pq8    = pq8;
      weight_bytes_gpu_ += w_bytes + sc_bytes;
      return true;
    }

    // Fallback RTN BF16 -> BlockQ8_0 repack (rows not multiple of 32)
    if (qmode == QuantMode::Q8_0 && tv.type == GgmlType::BF16 && tv.experts() == 1 && (tv.cols() % 32 == 0)) {
      has_legacy_q8_1_ = true;
      size_t src_bytes = tv.nbytes();
      size_t q8_bytes = RowBytes(GgmlType::Q8_0, tv.cols()) * tv.rows();
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      void* d_q8 = AllocTracked(owned_allocs_, q8_bytes);
      if (!d_q8) return false;
      LaunchRepackBf16ToQ8_0(tmp, static_cast<BlockQ8_0*>(d_q8),
                             static_cast<int>(tv.rows()), static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr = d_q8;
      dst.type = GgmlType::Q8_0;
      dst.nbytes = q8_bytes;
      weight_bytes_gpu_ += q8_bytes;
      return true;
    }

    size_t nb = tv.nbytes();
    void* p = AllocTracked(owned_allocs_, nb);
    if (!p) return false;
    if (copy_from_map(p, tv.data, nb) != hipSuccess) return false;
    dst.ptr = p;
    dst.type = tv.type;
    dst.nbytes = nb;
    weight_bytes_gpu_ += nb;
    return true;
  };

  has_legacy_q8_1_ = false;
  // Upload top-level weights (keep token_embd BF16 lookup-only; output.weight shared with MTP!)
  if (!upload(w.token_embd, tok_embd_, QuantMode::NATIVE) ||
      !upload(w.output, output_, opts_.quant_lmhead) ||
      !upload(w.output_norm, output_norm_, QuantMode::NATIVE) ||
      !upload(w.hc_head_read, hc_head_read_, QuantMode::NATIVE)) {
    if (stage_bf16) (void)hipFree(stage_bf16);
    if (err) *err = "failed uploading top-level weights";
    return false;
  }
  if (opts_.head_rescore_k > 0 && output_.type != GgmlType::BF16 && w.output.type == GgmlType::BF16) {
    if (!upload(w.output, output_bf16_, QuantMode::NATIVE)) {
      if (stage_bf16) (void)hipFree(stage_bf16);
      if (err) *err = "failed uploading output_bf16 for rescore";
      return false;
    }
  }
  const bool want_q4_head = ((opts_.draft_q4_head && opts_.draft_depth > 0) ||
                             (opts_.head_screen && output_.pq8.w != nullptr));
  if (want_q4_head && output_.type != GgmlType::IQ4_NL && w.output.type == GgmlType::BF16) {
    if (!upload(w.output, output_draft_q4_, QuantMode::IQ4_NL)) {
      if (stage_bf16) (void)hipFree(stage_bf16);
      if (err) *err = "failed uploading output_draft_q4";
      return false;
    }
  }

  // Clean-room frequency-ordered compact MTP draft head (default 49152 Latin/freq rows; 0 disables)
  token_latin_ = gf.TokenLatinMask();
  {
    int req_compact = 49152;
    if (const char* ec = std::getenv("TOBU_NEMO_DRAFT_COMPACT"); ec != nullptr && ec[0] != '\0') {
      req_compact = std::atoi(ec);
    }
    if (const char* ex = std::getenv("TOBU_NEMO_DRAFT_CTX_EXTRA"); ex != nullptr && ex[0] != '\0') {
      compact_ctx_extra_ = (std::strcmp(ex, "0") != 0);
    }
    if (req_compact > 0 && output_draft_q4_.piq4.w != nullptr &&
        !token_latin_.empty() && cfg_.n_vocab >= 1024) {
      int rows = std::min<int>(req_compact, static_cast<int>(cfg_.n_vocab));
      rows = (rows / 32) * 32;
      if (rows >= 1024) {
        std::vector<int32_t> base_ids;
        base_ids.reserve(static_cast<size_t>(rows));
        token_in_compact_.assign(cfg_.n_vocab, 0);
        const size_t mask_n = std::min<size_t>(token_latin_.size(), cfg_.n_vocab);
        for (size_t tid = 0; tid < mask_n && static_cast<int>(base_ids.size()) < rows; ++tid) {
          if (token_latin_[tid]) {
            base_ids.push_back(static_cast<int32_t>(tid));
            token_in_compact_[tid] = 1;
          }
        }
        for (size_t tid = 0; tid < cfg_.n_vocab && static_cast<int>(base_ids.size()) < rows; ++tid) {
          if (!token_in_compact_[tid]) {
            base_ids.push_back(static_cast<int32_t>(tid));
            token_in_compact_[tid] = 1;
          }
        }
        int max_base_id = base_ids.empty() ? 0 : base_ids.back();
        int tail_start = ((max_base_id + 1 + 63) / 64) * 64;
        bool want_tail = true;
        if (const char* et = std::getenv("TOBU_NEMO_DRAFT_TAIL_BANDS"); et != nullptr && et[0] != '\0') {
          want_tail = (std::strcmp(et, "0") != 0);
        }
        int tail_bands = (want_tail && tail_start < static_cast<int>(cfg_.n_vocab))
                             ? ((static_cast<int>(cfg_.n_vocab) - tail_start + 63) / 64)
                             : 0;
        int stride = static_cast<int>(cfg_.n_embd / 2) + 128;
        size_t w_bytes = static_cast<size_t>(rows) * stride;
        size_t sc_bytes = static_cast<size_t>(rows / 32) * (cfg_.n_embd / 32) * 32 * sizeof(uint16_t);
        void* d_w = AllocTracked(owned_allocs_, w_bytes);
        void* d_sc = AllocTracked(owned_allocs_, sc_bytes);
        d_compact_id_map_ = static_cast<int32_t*>(
            AllocTracked(owned_allocs_, static_cast<size_t>(rows + compact_ctx_cap_ + tail_bands) * sizeof(int32_t)));
        if (d_w && d_sc && d_compact_id_map_) {
          compact_draft_q4_ = PlanarIq4Nl{static_cast<uint8_t*>(d_w), static_cast<uint16_t*>(d_sc), stride};
          compact_draft_rows_ = rows;
          compact_tail_start_ = tail_start;
          compact_tail_bands_ = tail_bands;
          compact_ctx_stamp_.assign(cfg_.n_vocab, 0);
          compact_ctx_host_.reserve(static_cast<size_t>(compact_ctx_cap_));
          (void)hipMemcpyAsync(d_compact_id_map_, base_ids.data(),
                               static_cast<size_t>(rows) * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_);
          LaunchGatherPlanarIq4Rows(output_draft_q4_.piq4, compact_draft_q4_,
                                    d_compact_id_map_, rows, static_cast<int>(cfg_.n_embd), stream_);
          (void)hipStreamSynchronize(stream_);
          weight_bytes_gpu_ += w_bytes + sc_bytes;
          compact_use_for_slot_ = true;
          std::fprintf(stderr,
                       "[tobu-nemochonk] Built compact draft head: %d Latin/freq rows (%.1f MiB, ctx_extra=%d, tail_bands=%d@%d)\n",
                       rows, static_cast<double>(w_bytes + sc_bytes) / (1024.0 * 1024.0),
                       compact_ctx_extra_ ? 1 : 0, tail_bands, tail_start);
        }
      }
    }
  }

  layers_.resize(cfg_.block_count);
  int attn_cnt = 0, gdp_cnt = 0;
  size_t active_trunk_bytes = output_.nbytes;
  for (uint32_t i = 0; i < cfg_.block_count; ++i) {
    const auto& sl = w.layers[i];
    auto& dl = layers_[i];
    dl.is_recr = sl.is_recr;
    dl.is_draft = sl.is_draft;
    dl.has_ffn = sl.has_ffn;
    dl.has_moe = sl.has_moe;
    if (dl.is_recr) dl.gdp_idx = gdp_cnt++;
    else            dl.attn_idx = attn_cnt++;

    bool ok = upload(sl.attn_norm, dl.attn_norm, QuantMode::NATIVE, true);
    if (dl.is_draft) {
      ok = ok && upload(sl.nextn_enorm, dl.nextn_enorm, QuantMode::NATIVE, true)
              && upload(sl.nextn_hnorm, dl.nextn_hnorm, QuantMode::NATIVE, true)
              && upload(sl.nextn_eh_proj, dl.nextn_eh_proj, opts_.quant_attn)
              && upload(sl.nextn_shared_head_norm, dl.nextn_shared_head_norm, QuantMode::NATIVE, true);
    } else {
      ok = ok && upload(sl.hc_attn_read, dl.hc_attn_read, QuantMode::NATIVE, true)
              && upload(sl.hc_attn_write, dl.hc_attn_write, QuantMode::NATIVE, true)
              && upload(sl.hc_attn_mix, dl.hc_attn_mix, QuantMode::NATIVE, true);
    }

    if (dl.is_recr) {
      ok = ok && upload(sl.wq, dl.wq, opts_.quant_gdp_q)
              && upload(sl.wk, dl.wk, opts_.quant_gdp_k)
              && upload(sl.wv, dl.wv, opts_.quant_gdp_v)
              && upload(sl.wo, dl.wo, opts_.quant_gdp_og)
              && upload(sl.wg, dl.wg, opts_.quant_gdp_og)
              && upload(sl.ssm_conv1d, dl.ssm_conv1d, QuantMode::NATIVE, true)
              && upload(sl.ssm_alpha, dl.ssm_alpha, QuantMode::NATIVE)
              && upload(sl.ssm_beta, dl.ssm_beta, QuantMode::NATIVE)
              && upload(sl.ssm_a, dl.ssm_a, QuantMode::NATIVE, true)
              && upload(sl.ssm_dt_b, dl.ssm_dt_b, QuantMode::NATIVE, true)
              && upload(sl.ssm_norm, dl.ssm_norm, QuantMode::NATIVE, true);
      if (!dl.is_draft) {
        active_trunk_bytes += dl.wq.nbytes + dl.wk.nbytes + dl.wv.nbytes + dl.wo.nbytes + dl.wg.nbytes +
                              dl.ssm_alpha.nbytes + dl.ssm_beta.nbytes + dl.ssm_conv1d.nbytes;
      }
    } else {
      ok = ok && upload(sl.wq, dl.wq, opts_.quant_attn)
              && upload(sl.wk, dl.wk, opts_.quant_attn)
              && upload(sl.wv, dl.wv, opts_.quant_attn)
              && upload(sl.wo, dl.wo, opts_.quant_attn)
              && upload(sl.idx_q_norm, dl.idx_q_norm, QuantMode::NATIVE, true)
              && upload(sl.idx_q_norm_b, dl.idx_q_norm_b, QuantMode::NATIVE, true)
              && upload(sl.idx_k_norm, dl.idx_k_norm, QuantMode::NATIVE, true)
              && upload(sl.idx_k_norm_b, dl.idx_k_norm_b, QuantMode::NATIVE, true)
              && upload(sl.idx_attn_q_b, dl.idx_attn_q_b, QuantMode::NATIVE)
              && upload(sl.idx_attn_k, dl.idx_attn_k, QuantMode::NATIVE)
              && upload(sl.idx_proj, dl.idx_proj, QuantMode::NATIVE);
      if (!dl.is_draft) {
        active_trunk_bytes += dl.wq.nbytes + dl.wk.nbytes + dl.wv.nbytes + dl.wo.nbytes +
                              dl.idx_attn_q_b.nbytes + dl.idx_attn_k.nbytes;
      }
    }

    if (dl.has_ffn) {
      ok = ok && upload(sl.ffn_norm, dl.ffn_norm, QuantMode::NATIVE, true);
      if (!dl.is_draft) {
        ok = ok && upload(sl.hc_ffn_read, dl.hc_ffn_read, QuantMode::NATIVE, true)
                && upload(sl.hc_ffn_write, dl.hc_ffn_write, QuantMode::NATIVE, true)
                && upload(sl.hc_ffn_mix, dl.hc_ffn_mix, QuantMode::NATIVE, true);
      }
      if (!dl.has_moe) {
        ok = ok && upload(sl.ffn_up, dl.ffn_up, opts_.quant_dense)
                && upload(sl.ffn_down, dl.ffn_down, opts_.quant_dense);
        if (!dl.is_draft) active_trunk_bytes += dl.ffn_up.nbytes + dl.ffn_down.nbytes;
      } else {
        ok = ok && upload(sl.hc_moe_read, dl.hc_moe_read, QuantMode::NATIVE, true)
                && upload(sl.ffn_pre_exp_norm, dl.ffn_pre_exp_norm, QuantMode::NATIVE, true)
                && upload(sl.ffn_gate_inp, dl.ffn_gate_inp, opts_.quant_router)
                && upload(sl.ffn_exp_probs_b, dl.ffn_exp_probs_b, QuantMode::NATIVE, true)
                && upload(sl.ffn_latent_down, dl.ffn_latent_down, opts_.quant_latent)
                && upload(sl.ffn_latent_up, dl.ffn_latent_up, opts_.quant_latent)
                && upload(sl.ffn_routed_norm, dl.ffn_routed_norm, QuantMode::NATIVE, true)
                && upload(sl.ffn_up_exps, dl.ffn_up_exps, QuantMode::NATIVE)
                && upload(sl.ffn_down_exps, dl.ffn_down_exps, QuantMode::NATIVE)
                && upload(sl.ffn_up_shexp, dl.ffn_up_shexp, opts_.quant_shexp)
                && upload(sl.ffn_down_shexp, dl.ffn_down_shexp, opts_.quant_shexp);
        if (!dl.is_draft) {
          active_trunk_bytes += dl.ffn_gate_inp.nbytes + dl.ffn_latent_down.nbytes + dl.ffn_latent_up.nbytes +
                                dl.ffn_up_shexp.nbytes + dl.ffn_down_shexp.nbytes +
                                (dl.ffn_up_exps.nbytes + dl.ffn_down_exps.nbytes) * cfg_.n_expert_used / cfg_.n_expert;
        }
      }
    }
    if (!ok) {
      if (stage_bf16) (void)hipFree(stage_bf16);
      if (stage_expert) {
        (void)hipSetDevice(dev_expert_);
        (void)hipFree(stage_expert);
        (void)hipSetDevice(dev_dense_);
      }
      if (err) *err = "failed uploading layer " + std::to_string(i);
      return false;
    }
  }
  if (stage_bf16) (void)hipFree(stage_bf16);
  if (stage_expert) {
    (void)hipSetDevice(dev_expert_);
    (void)hipFree(stage_expert);
    (void)hipSetDevice(dev_dense_);
  }
  // Release the 56 GiB model GGUF mmap before scratch / mmproj allocation.
  gf.Close();

  // Allocate per-slot GDP recurrent states (32 layers * 24 * 64 * 128 F32 = 24 MiB/slot!)
  // + shared zero-copy 8-row/16-hist rollback bank (supports up to 4 concurrent speculative slots!).
  opts_.num_slots = std::max(1, std::min(kTreeMaxRows, opts_.num_slots));
  gdp_layer_elems_  = static_cast<size_t>(cfg_.ssm_n_group) * cfg_.ssm_v_head_dim * cfg_.ssm_state_size;
  conv_layer_elems_ = static_cast<size_t>(cfg_.ssm_conv_kernel - 1) * cfg_.GdpChannels();
  rb_gdp_all_      = static_cast<float*>(AllocTracked(owned_allocs_, static_cast<size_t>(kGdpWindowRows) * gdp_cnt * gdp_layer_elems_ * sizeof(float), true));
  rb_conv_all_     = static_cast<float*>(AllocTracked(owned_allocs_, static_cast<size_t>(kGdpWindowRows + 8) * gdp_cnt * cfg_.GdpChannels() * sizeof(float), true));
  gdp_map_.Reset();
  if (!rb_gdp_all_ || !rb_conv_all_) {
    if (err) *err = "OOM allocating GDP rollback bank";
    return false;
  }

  paged_kv_ = (opts_.num_slots > 1 || opts_.kv_pool_tokens > 0);
  max_pages_per_slot_ = static_cast<int>((opts_.max_context + kKvPageSize - 1) / kKvPageSize);
  const size_t kv_bytes_per_tok =
      static_cast<size_t>(attn_cnt) * (2 * cfg_.head_dim + cfg_.indexer_head_dim) * sizeof(uint16_t);

  slots_.clear();
  slots_.resize(static_cast<size_t>(opts_.num_slots));
  for (int sid = 0; sid < opts_.num_slots; ++sid) {
    auto& sl = slots_[sid];
    sl.gdp_state.resize(gdp_cnt);
    sl.gdp_conv.resize(gdp_cnt);
    float* g_base = static_cast<float*>(AllocTracked(owned_allocs_, gdp_cnt * gdp_layer_elems_ * sizeof(float), true));
    float* c_base = static_cast<float*>(AllocTracked(owned_allocs_, gdp_cnt * conv_layer_elems_ * sizeof(float), true));
    sl.d_h_last = static_cast<float*>(AllocTracked(owned_allocs_, cfg_.n_embd * sizeof(float), true));
    sl.d_logits = static_cast<float*>(AllocTracked(owned_allocs_, cfg_.n_vocab * sizeof(float), true));
    if (paged_kv_) {
      sl.d_page_table = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t), true));
    }
    if (!g_base || !c_base || !sl.d_h_last || !sl.d_logits || (paged_kv_ && !sl.d_page_table)) {
      if (err) *err = "OOM allocating per-slot GDP/logit state";
      return false;
    }
    for (int i = 0; i < gdp_cnt; ++i) {
      sl.gdp_state[i] = g_base + i * gdp_layer_elems_;
      sl.gdp_conv[i]  = c_base + i * conv_layer_elems_;
    }
  }
  active_slot_ = 0;
  gdp_state_   = slots_[0].gdp_state;
  gdp_conv_    = slots_[0].gdp_conv;
  d_h_last_    = slots_[0].d_h_last;
  d_logits_    = slots_[0].d_logits;
  d_page_table_ = slots_[0].d_page_table;

  // Determine shared paged KV pool capacity (or single-slot contiguous max_context)
  if (!paged_kv_) {
    kv_pool_tokens_ = static_cast<int>(opts_.max_context);
    kv_total_pages_ = 0;
  } else {
    uint64_t want_tokens = opts_.kv_pool_tokens;
    if (want_tokens == 0) {
      if (const char* e = std::getenv("TOBU_NEMO_KV_POOL_TOKENS")) {
        long long v = std::atoll(e);
        if (v > 0) want_tokens = static_cast<uint64_t>(v);
      }
    }
    if (want_tokens == 0) {
      // Auto-size: fit comfortably next to weights + mmproj + scratch with >= 16 GiB safety headroom.
      // Default target: 1,048,576 tokens (4,096 pages = 11.25 GiB, exceeds 1x512K + 3x128K = 896K).
      size_t free_b = 0, total_b = 0;
      uint64_t cap_tokens = 1048576ULL;  // 1M tokens default
      if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0) {
        const size_t reserve_b = split_r9700_
            ? static_cast<size_t>((split_hot_experts_gb_ + 4.0) * 1024.0 * 1024.0 * 1024.0)
            : (20ULL * 1024ULL * 1024ULL * 1024ULL);  // scratch + mmproj + OS safety margin
        if (free_b > reserve_b) {
          uint64_t avail_tok = (free_b - reserve_b) / std::max<size_t>(kv_bytes_per_tok, 1);
          // Clamp to [max_context, 1,572,864] (prefer >= 1,048,576 when available)
          if (avail_tok < cap_tokens) cap_tokens = std::max<uint64_t>(opts_.max_context, avail_tok);
        } else if (split_r9700_) {
          cap_tokens = opts_.max_context;  // a single GPU keeps the 1M default as before
        }
      }
      want_tokens = std::max<uint64_t>(opts_.max_context, cap_tokens);
    }
    want_tokens = std::max<uint64_t>(opts_.max_context, want_tokens);
    kv_total_pages_ = static_cast<int>((want_tokens + kKvPageSize - 1) / kKvPageSize);
    kv_pool_tokens_ = kv_total_pages_ * kKvPageSize;
    free_pages_.clear();
    free_pages_.reserve(static_cast<size_t>(kv_total_pages_));
    // Push in reverse so page 0 is allocated first (clean locality for single-stream!)
    for (int p = kv_total_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);
  }

  // Allocate FP16 KV + Indexer caches (9 layers * kv_pool_tokens * (256 + 256 + 128) * 2 B)
  kv_k_.resize(attn_cnt);
  kv_v_.resize(attn_cnt);
  idx_k_.resize(attn_cnt);
  for (int i = 0; i < attn_cnt; ++i) {
    kv_k_[i]  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kv_pool_tokens_) * cfg_.head_dim * 2, true));
    kv_v_[i]  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kv_pool_tokens_) * cfg_.head_dim * 2, true));
    idx_k_[i] = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kv_pool_tokens_) * cfg_.indexer_head_dim * 2, true));
    if (!kv_k_[i] || !kv_v_[i] || !idx_k_[i]) {
      if (err) *err = "OOM allocating KV/DSA caches";
      return false;
    }
  }


  // Allocate reusable activation scratch for B = opts_.max_batch
  const size_t B = opts_.max_batch;
  const size_t E = cfg_.n_embd;
  const size_t C = cfg_.GdpChannels();
  auto alloc_f = [&](size_t n) { return static_cast<float*>(AllocTracked(owned_allocs_, n * sizeof(float))); };
  d_tok_ids_       = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * sizeof(int32_t)));
  d_vis_rows_      = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * sizeof(int32_t)));
  d_verify_ids_    = static_cast<int32_t*>(AllocTracked(owned_allocs_, kTreeMaxRows * sizeof(int32_t)));
  d_streams_       = alloc_f(B * 3 * E);
  d_x_             = alloc_f(B * E);
  d_shortcut_      = alloc_f(B * E);
  d_cur_           = alloc_f(B * E);
  d_buf_a_         = alloc_f(B * std::max<size_t>(C, 12288));
  d_buf_b_         = alloc_f(B * std::max<size_t>(C, 12288));
  d_q_             = alloc_f(B * cfg_.n_head * cfg_.head_dim);
  d_k_             = alloc_f(B * cfg_.ssm_n_group * cfg_.ssm_state_size * cfg_.ssm_householder);
  d_v_             = alloc_f(B * cfg_.ssm_inner_size * cfg_.ssm_householder);
  d_gate_          = alloc_f(B * cfg_.ssm_inner_size);
  d_alpha_         = alloc_f(B * cfg_.ssm_n_group);
  d_beta_          = alloc_f(B * cfg_.ssm_n_group * cfg_.ssm_householder);
  d_idx_q_         = alloc_f(B * cfg_.indexer_n_head * cfg_.indexer_head_dim);
  d_idx_k_         = alloc_f(B * cfg_.indexer_head_dim);
  d_idx_w_         = alloc_f(B * cfg_.indexer_n_head);
  dsa_sc_.scores         = alloc_f(DsaStreamScratch::kScoresCap);
  dsa_sc_.keep_scores[0] = alloc_f(static_cast<size_t>(DsaStreamScratch::kQBlk) * cfg_.indexer_top_k);
  dsa_sc_.keep_scores[1] = alloc_f(static_cast<size_t>(DsaStreamScratch::kQBlk) * cfg_.indexer_top_k);
  dsa_sc_.keep_ids[0]    = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(DsaStreamScratch::kQBlk) * cfg_.indexer_top_k * sizeof(int32_t)));
  dsa_sc_.keep_ids[1]    = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(DsaStreamScratch::kQBlk) * cfg_.indexer_top_k * sizeof(int32_t)));
  dsa_sc_.split_hist     = static_cast<uint32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * DsaStreamScratch::kTopKMaxSplit * DsaStreamScratch::kTopKRadixBin * sizeof(uint32_t)));
  dsa_sc_.split_cnt      = static_cast<uint32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * DsaStreamScratch::kTopKMaxSplit * 2 * sizeof(uint32_t)));
  dsa_sc_.split_state    = static_cast<uint32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(DsaStreamScratch::kTopKMaxRows) * 4 * sizeof(uint32_t)));
  d_idx_topk_      = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * cfg_.indexer_top_k * sizeof(int32_t)));
  d_router_logits_ = alloc_f(B * cfg_.n_expert);
  d_exp_ids_       = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * cfg_.n_expert_used * sizeof(int32_t)));
  d_exp_w_         = alloc_f(B * cfg_.n_expert_used);
  d_lat_           = alloc_f(B * cfg_.moe_latent_size);
  d_moe_h_         = split_r9700_ ? nullptr : alloc_f(B * cfg_.n_expert_used * 4096);
  d_moe_out_       = alloc_f(B * E);
  d_h_mtp_         = alloc_f(E);
  d_h_mtp_pair_    = alloc_f(2 * E);
  d_draft_rank_tmp_ = AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * 64 * 24);
  d_draft_pairs_   = static_cast<DraftPair*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * sizeof(DraftPair)));
  // DecodeBatchSpecStep packs up to 3 * kTreeMaxRows rows here, so a small --batch must not shrink it.
  d_h_prev_chunk_  = alloc_f(std::max<size_t>(B, 3 * kTreeMaxRows) * E);
  d_concat_        = alloc_f(B * 2 * E);
  d_logits_batch_  = alloc_f(static_cast<size_t>(kTreeMaxRows) * cfg_.n_vocab);
  if (opts_.head_rescore_k > 0) {
    d_head_topk_   = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * static_cast<size_t>(opts_.head_rescore_k) * sizeof(int32_t)));
  }
  if (opts_.head_screen && output_.pq8.w != nullptr && output_draft_q4_.piq4.w != nullptr) {
    head_sc_.radius = alloc_f(cfg_.n_vocab);
    head_sc_.rough  = alloc_f(static_cast<size_t>(kTreeMaxRows) * static_cast<size_t>(cfg_.n_vocab));
    head_sc_.peaks  = alloc_f(static_cast<size_t>(kTreeMaxRows) * HeadScreenScratch::kSeeds);
    head_sc_.cutoff = static_cast<float2*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * sizeof(float2)));
    constexpr size_t kPickBytes = (HeadScreenScratch::kPickHead + 2ULL * kTreeMaxRows * HeadScreenScratch::kPickCap) * sizeof(uint32_t);
    head_sc_.picks  = static_cast<uint32_t*>(AllocTracked(owned_allocs_, kPickBytes));
    if (hipHostMalloc(reinterpret_cast<void**>(&head_picks_host_), kPickBytes) != hipSuccess) head_picks_host_ = nullptr;
    if (const char* v = std::getenv("TOBU_NEMO_HEAD_CUT")) head_cut_ = std::max(0, std::min(2, std::atoi(v)));
    if (const char* v = std::getenv("TOBU_NEMO_HEAD_ROW_CUT")) head_row_cut_ = std::atoi(v) != 0;
    std::fprintf(stderr, "[nemo] sampling cutoff in the output head: %d\n", head_cut_);
    if (head_sc_.radius && head_sc_.rough && head_sc_.peaks && head_sc_.cutoff) {
      LaunchHeadScreenBuildRadius(output_.pq8, output_draft_q4_.piq4, head_sc_.radius,
                                  static_cast<int>(cfg_.n_vocab), static_cast<int>(cfg_.n_embd), stream_);
      (void)hipStreamSynchronize(stream_);
    } else {
      head_sc_ = HeadScreenScratch{};
    }
  }
  d_argmax_vals_   = alloc_f(64);
  d_argmax_ids_    = static_cast<int32_t*>(AllocTracked(owned_allocs_, 64 * sizeof(int32_t)));
  d_argmax_        = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * sizeof(int32_t)));
  d_mqa_splitk_    = alloc_f(static_cast<size_t>(kTreeMaxRows) * cfg_.n_head * 32 * (cfg_.head_dim + 2));
  const size_t max_q_cols = split_r9700_ ? 12288 : std::max<size_t>(12288, cfg_.n_expert_used * 4096);
  d_x_q8_          = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, B * (max_q_cols / 32) * sizeof(BlockQ8_1)));
  d_shortcut_q8_   = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, B * (E / 32) * sizeof(BlockQ8_1)));
  d_x_pq8_.i8      = static_cast<int8_t*>(AllocTracked(owned_allocs_, B * max_q_cols));
  d_x_pq8_.sc      = alloc_f(B * (max_q_cols / 32));
  d_shortcut_pq8_.i8 = static_cast<int8_t*>(AllocTracked(owned_allocs_, B * E));
  d_shortcut_pq8_.sc = alloc_f(B * (E / 32));
  d_moe_norm_      = alloc_f(B * cfg_.moe_latent_size);
  d_bf16_w_        = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(12288) * E * sizeof(uint16_t)));
  d_bf16_x_        = static_cast<uint16_t*>(AllocTracked(owned_allocs_, B * 12288 * sizeof(uint16_t)));
  if (opts_.overlap_moe || split_r9700_) {
    const size_t moe_q_rows = split_r9700_ ? std::max<size_t>(B, static_cast<size_t>(kTreeMaxRows)) : B;
    const size_t moe_q_cols = split_r9700_ ? E : (cfg_.n_expert_used * 4096);
    const size_t moe_q_elems = split_r9700_
        ? std::max<size_t>(moe_q_rows * E, static_cast<size_t>(kTreeMaxRows) * (cfg_.n_expert_used * 4096))
        : (moe_q_rows * moe_q_cols);
    d_x_q8_moe_      = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, (moe_q_elems / 32) * sizeof(BlockQ8_1)));
    d_x_pq8_moe_.i8  = static_cast<int8_t*>(AllocTracked(owned_allocs_, moe_q_elems));
    d_x_pq8_moe_.sc  = alloc_f(moe_q_elems / 32);
    if (!split_r9700_) {
      d_bf16_w_moe_  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(E) * E * sizeof(uint16_t)));
      d_bf16_x_moe_  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, B * E * sizeof(uint16_t)));
    }
  }
  if (split_r9700_) {
    d_split_pf_lat_bf16_ = static_cast<uint16_t*>(AllocTracked(owned_allocs_, B * cfg_.moe_latent_size * sizeof(uint16_t)));
    d_pf_seq_            = static_cast<uint64_t*>(AllocTracked(owned_allocs_, sizeof(uint64_t), true));
    if (pf_card_share_ > 0.0f) {
      const char* why = !(opts_.moe_bf16 && cfg_.moe_latent_size == 768) ? "needs TOBU_NEMO_MOE_BF16=1"
          : !split_pf_bf16_ ? "needs TOBU_NEMO_SPLIT_PF_BF16=1"
          : split_hot_experts_gb_ <= 0.0 ? "needs a hot cache (TOBU_NEMO_SPLIT_HOT_EXPERTS_GB)"
          : !(layers_.empty() || std::any_of(layers_.begin(), layers_.end(), [](const DevLayer& x) { return x.ffn_down_exps.pmx.col; })) ? "needs TOBU_NEMO_DOWN_COL=1"
          : nullptr;
      if (!why && !AllocPfCard(B)) why = "not enough memory on the card";
      if (why) {
        std::fprintf(stderr, "[nemo] TOBU_NEMO_SPLIT_PF_CARD is OFF: %s\n", why);
        pf_card_share_ = 0.0f;
      } else {
        std::fprintf(stderr, "[nemo] TOBU_NEMO_SPLIT_PF_CARD: the card takes up to %.0f %% of the expert orders while a prompt is read (%zu MiB)\n",
                     100.0 * pf_card_share_, pf_card_bytes_ >> 20);
      }
    }
    // Scratch of the card for its hot experts (<8 MB).
    // k_split_partition_routes indexes sorted_tok[g * 8 + c] with g < k_r9700 <= P_r (80) and c < kTreeMaxRows (8),
    // so tile/sorted arrays need max_tiles * kTreeMaxRows = 640 int32s (not P_r = 80).
    {
      const size_t P_r = static_cast<size_t>(kTreeMaxRows) * cfg_.n_expert_used;
      const size_t r_tiles_cap = P_r * static_cast<size_t>(kTreeMaxRows);
      r9700_moe_sc_.exp_cnt        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
      r9700_moe_sc_.exp_off        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
      r9700_moe_sc_.exp_cur        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
      r9700_moe_sc_.tile_exp       = static_cast<int32_t*>(AllocTracked(owned_allocs_, r_tiles_cap * sizeof(int32_t)));
      r9700_moe_sc_.tile_off       = static_cast<int32_t*>(AllocTracked(owned_allocs_, r_tiles_cap * sizeof(int32_t)));
      r9700_moe_sc_.tile_cnt       = static_cast<int32_t*>(AllocTracked(owned_allocs_, r_tiles_cap * sizeof(int32_t)));
      r9700_moe_sc_.total_tiles    = static_cast<int32_t*>(AllocTracked(owned_allocs_, sizeof(int32_t)));
      r9700_moe_sc_.unsort_pos     = static_cast<int32_t*>(AllocTracked(owned_allocs_, P_r * sizeof(int32_t)));
      r9700_moe_sc_.sorted_tok     = static_cast<int32_t*>(AllocTracked(owned_allocs_, r_tiles_cap * sizeof(int32_t)));
      r9700_moe_sc_.sorted_lat_out = alloc_f(P_r * cfg_.moe_latent_size);
      d_r9700_moe_h_               = alloc_f(P_r * 4096);
      d_r9700_pq8_.i8              = static_cast<int8_t*>(AllocTracked(owned_allocs_, P_r * 4096));
      d_r9700_pq8_.sc              = alloc_f(P_r * (4096 / 32));
      d_pair_on_r9700_             = static_cast<uint8_t*>(AllocTracked(owned_allocs_, P_r));
      d_igpu_exp_ids_              = static_cast<int32_t*>(AllocTracked(owned_allocs_, P_r * sizeof(int32_t)));
    }
    if (!split_route_save_path_.empty()) {
      d_route_counts_ = static_cast<uint32_t*>(AllocTracked(owned_allocs_, 40ULL * cfg_.n_expert * sizeof(uint32_t), true));
    }
  }

  // Grouped-Expert Planar MXFP4 iu8 WMMA MoE scratch (on iGPU dev_expert_ when split_r9700_ is active!)
  if (split_r9700_) {
    HIP_CHECK(hipSetDevice(dev_expert_));
  }
  auto& moe_allocs = split_r9700_ ? expert_allocs_ : owned_allocs_;
  auto alloc_moe_f = [&](size_t n) -> float* {
    return static_cast<float*>(AllocTracked(moe_allocs, n * sizeof(float)));
  };
  const size_t P_max = B * cfg_.n_expert_used;
  const size_t T_max = (P_max + 31) / 32 + cfg_.n_expert;
  const size_t sorted_tok_cap = std::max<size_t>(P_max, static_cast<size_t>(kTreeMaxRows) * cfg_.n_expert_used * static_cast<size_t>(kTreeMaxRows));
  moe_sc_.exp_cnt        = static_cast<int32_t*>(AllocTracked(moe_allocs, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.exp_off        = static_cast<int32_t*>(AllocTracked(moe_allocs, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.exp_cur        = static_cast<int32_t*>(AllocTracked(moe_allocs, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.tile_exp       = static_cast<int32_t*>(AllocTracked(moe_allocs, T_max * sizeof(int32_t)));
  moe_sc_.tile_off       = static_cast<int32_t*>(AllocTracked(moe_allocs, T_max * sizeof(int32_t)));
  moe_sc_.tile_cnt       = static_cast<int32_t*>(AllocTracked(moe_allocs, T_max * sizeof(int32_t)));
  moe_sc_.total_tiles    = static_cast<int32_t*>(AllocTracked(moe_allocs, sizeof(int32_t)));
  moe_sc_.unsort_pos     = static_cast<int32_t*>(AllocTracked(moe_allocs, P_max * sizeof(int32_t)));
  moe_sc_.sorted_tok     = static_cast<int32_t*>(AllocTracked(moe_allocs, sorted_tok_cap * sizeof(int32_t)));
  moe_sc_.sorted_lat_q8  = static_cast<BlockQ8_1*>(AllocTracked(moe_allocs, P_max * (cfg_.moe_latent_size / 32) * sizeof(BlockQ8_1)));
  if (opts_.moe_bf16) {
    moe_sc_.sorted_lat_bf16 = static_cast<uint16_t*>(AllocTracked(moe_allocs, P_max * cfg_.moe_latent_size * sizeof(uint16_t)));
    moe_sc_.sorted_h_bf16   = static_cast<uint16_t*>(AllocTracked(moe_allocs, P_max * 4096 * sizeof(uint16_t)));
  } else {
    moe_sc_.sorted_lat_pq8.i8 = static_cast<int8_t*>(AllocTracked(moe_allocs, P_max * cfg_.moe_latent_size));
    moe_sc_.sorted_lat_pq8.sc = alloc_moe_f(P_max * (cfg_.moe_latent_size / 32));
    moe_sc_.sorted_h_pq8.i8   = static_cast<int8_t*>(AllocTracked(moe_allocs, P_max * 4096));
    moe_sc_.sorted_h_pq8.sc   = alloc_moe_f(P_max * (4096 / 32));
  }
  moe_sc_.sorted_lat_out = alloc_moe_f(P_max * cfg_.moe_latent_size);
  if (split_r9700_) {
    d_expert_moe_h_  = alloc_moe_f(static_cast<size_t>(kTreeMaxRows) * cfg_.n_expert_used * 4096);
    const size_t epq = std::max<size_t>(B * cfg_.moe_latent_size, static_cast<size_t>(kTreeMaxRows) * cfg_.n_expert_used * 4096);
    d_expert_pq8_.i8 = static_cast<int8_t*>(AllocTracked(moe_allocs, epq));
    d_expert_pq8_.sc = alloc_moe_f(epq / 32);
    d_expert_lat_    = alloc_moe_f(B * cfg_.moe_latent_size);
    d_expert_ids_    = static_cast<int32_t*>(AllocTracked(moe_allocs, B * cfg_.n_expert_used * sizeof(int32_t)));
    d_expert_w_      = alloc_moe_f(B * cfg_.n_expert_used);
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_split_pf_lat_), B * cfg_.moe_latent_size * sizeof(float), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_split_pf_ids_), B * cfg_.n_expert_used * sizeof(int32_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_split_pf_w_),   B * cfg_.n_expert_used * sizeof(float), hipHostMallocDefault));
    // Coherent mapped host buffers for reading prompts: the iGPU works in them directly
    auto& sb = split_pf_buf_;
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&sb.h_lat_f32),  B * cfg_.moe_latent_size * sizeof(float),    hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&sb.h_lat_bf16), B * cfg_.moe_latent_size * sizeof(uint16_t), hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&sb.h_ids),      B * cfg_.n_expert_used   * sizeof(int32_t),  hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&sb.h_w),        B * cfg_.n_expert_used   * sizeof(float),    hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&sb.d_igpu_lat_f32),  sb.h_lat_f32,  0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&sb.d_igpu_lat_bf16), sb.h_lat_bf16, 0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&sb.d_igpu_ids),      sb.h_ids,      0));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&sb.d_igpu_w),        sb.h_w,        0));
    HIP_CHECK(hipSetDevice(dev_dense_));
  }

  if (!d_logits_ || !d_bf16_w_ || !d_x_q8_ || !dsa_sc_.scores || !dsa_sc_.keep_ids[1] ||
      !dsa_sc_.split_hist || !dsa_sc_.split_cnt || !dsa_sc_.split_state ||
      !d_mqa_splitk_ || !moe_sc_.sorted_lat_out) {
    if (err) *err = "OOM allocating activation scratch";
    return false;
  }

  if (!opts_.mmproj_path.empty()) {
    if (!vision_.Load(opts_.mmproj_path, stream_, blas_, err)) {
      Unload();
      return false;
    }
  }


  if (split_r9700_ && split_hot_experts_gb_ > 0.0) {
    if (!BuildHotExpertCache(err)) {
      Unload();
      return false;
    }
  }

  std::fprintf(stderr,
               "[tobu-nemochonk] Loaded %s: %u layers (%zu GDP, %zu MQA+DSA), quant(gdp=%s/%s/%s/%s,attn=%s,dense=%s,shexp=%s,lat=%s,head=%s,rtr=%s,rescore=%d,dq4=%d,ovmoe=%d), weights=%.2f GiB, active=%.3f GB/tok, slots=%d, max_ctx=%u, kv_pool=%d tok (%d pages x %d, %zu B/tok, %.2f GiB)\n",
               gguf_path.c_str(), cfg_.block_count, gdp_state_.size(), kv_k_.size(),
               QuantModeName(opts_.quant_gdp_q), QuantModeName(opts_.quant_gdp_k),
               QuantModeName(opts_.quant_gdp_v), QuantModeName(opts_.quant_gdp_og),
               QuantModeName(opts_.quant_attn), QuantModeName(opts_.quant_dense),
               QuantModeName(opts_.quant_shexp), QuantModeName(opts_.quant_latent),
               QuantModeName(opts_.quant_lmhead), QuantModeName(opts_.quant_router),
               opts_.head_rescore_k, opts_.draft_q4_head ? 1 : 0, opts_.overlap_moe ? 1 : 0,
               static_cast<double>(weight_bytes_gpu_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(active_trunk_bytes) / 1e9,
               opts_.num_slots, opts_.max_context, kv_pool_tokens_, kv_total_pages_, kKvPageSize,
               kv_bytes_per_tok,
               static_cast<double>(static_cast<size_t>(kv_pool_tokens_) * kv_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0));
  if (split_r9700_) {
    size_t r_free = 0, r_tot = 0;
    (void)hipMemGetInfo(&r_free, &r_tot);
    std::fprintf(stderr,
                 "[tobu-nemochonk] SPLIT_R9700 ACTIVE: dense/KV/GDP on dev %d (%.2f GiB weights, %.2f GiB free / %.2f GiB VRAM) + MXFP4 routed experts on dev %d (%.2f GiB weights), pf_bf16=%d, pf_i2r_bf16=%d, pf_ov=%d, hot=%d/layer (%.2f GiB, dyn_lb=%d, exact_red=%d)\n",
                 dev_dense_, static_cast<double>(weight_bytes_gpu_) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(r_free) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(r_tot)  / (1024.0 * 1024.0 * 1024.0),
                 dev_expert_, static_cast<double>(weight_bytes_expert_) / (1024.0 * 1024.0 * 1024.0),
                 split_pf_bf16_ ? 1 : 0, split_pf_i2r_bf16_ ? 1 : 0, split_pf_overlap_ ? 1 : 0,
                 hot_experts_per_layer_, static_cast<double>(hot_cache_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 split_dynamic_lb_ ? 1 : 0, split_exact_reduce_ ? 1 : 0);
  }
  return true;
}

void NemoEngine::SaveActiveSlotMeta() {
  if (slots_.empty()) return;
  auto& sl = slots_[active_slot_];
  sl.pos = pos_;
  sl.tokens = tokens_;
  sl.turn_gen_start = turn_gen_start_;
  sl.has_logits = has_logits_;
  sl.has_prev_h = has_prev_h_;
  sl.has_cached_sampled = has_cached_sampled_;
  sl.cached_sampled_tok = cached_sampled_tok_;
  sl.rng = rng_;
}

void NemoEngine::LoadActiveSlotMeta(int sid) {
  active_slot_ = sid;
  auto& sl = slots_[sid];
  gdp_state_    = sl.gdp_state;
  gdp_conv_     = sl.gdp_conv;
  d_h_last_     = sl.d_h_last;
  d_logits_     = sl.d_logits;
  d_page_table_ = sl.d_page_table;
  pos_ = sl.pos;
  tokens_ = sl.tokens;
  turn_gen_start_ = sl.turn_gen_start;
  has_logits_ = sl.has_logits;
  has_prev_h_ = sl.has_prev_h;
  has_cached_sampled_ = sl.has_cached_sampled;
  cached_sampled_tok_ = sl.cached_sampled_tok;
  rng_ = sl.rng;
}

void NemoEngine::UpdateCompactDraftCtx() {
  compact_ctx_count_ = 0;
  compact_ctx_slot_ = active_slot_;
  if (compact_draft_rows_ <= 0 || compact_draft_q4_.w == nullptr || d_compact_id_map_ == nullptr) {
    compact_use_for_slot_ = false;
    return;
  }
  size_t latin_cnt = 0;
  size_t non_latin_cnt = 0;
  const size_t mask_n = token_latin_.size();
  compact_ctx_host_.clear();
  if (++compact_stamp_cur_ == 0) {
    std::fill(compact_ctx_stamp_.begin(), compact_ctx_stamp_.end(), 0);
    compact_stamp_cur_ = 1;
  }
  const uint32_t stamp = compact_stamp_cur_;
  for (int32_t tid : tokens_) {
    if (tid < 0 || static_cast<size_t>(tid) >= cfg_.n_vocab) continue;
    if (tid >= 1000 && static_cast<size_t>(tid) < mask_n) {
      if (token_latin_[static_cast<size_t>(tid)]) ++latin_cnt;
      else ++non_latin_cnt;
    }
    if (compact_ctx_extra_ && !token_in_compact_[static_cast<size_t>(tid)] &&
        compact_ctx_stamp_[static_cast<size_t>(tid)] != stamp &&
        static_cast<int>(compact_ctx_host_.size()) < compact_ctx_cap_) {
      compact_ctx_stamp_[static_cast<size_t>(tid)] = stamp;
      compact_ctx_host_.push_back(tid);
    }
  }
  // Auto-fallback to full 262K prior-band head on predominantly non-Latin prompts (>15% non-Latin).
  if (non_latin_cnt > 16 && non_latin_cnt * 100 > (latin_cnt + non_latin_cnt) * 15) {
    compact_use_for_slot_ = false;
    compact_ctx_count_ = 0;
    return;
  }
  compact_use_for_slot_ = true;
  compact_ctx_count_ = static_cast<int>(compact_ctx_host_.size());
  if (compact_ctx_count_ > 0) {
    (void)hipMemcpyAsync(d_compact_id_map_ + compact_draft_rows_, compact_ctx_host_.data(),
                         static_cast<size_t>(compact_ctx_count_) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);
  }
}

void NemoEngine::AppendCompactCtxTokens(const int32_t* ids, int n) {
  if (!compact_use_for_slot_ || !compact_ctx_extra_ || compact_draft_rows_ <= 0 ||
      d_compact_id_map_ == nullptr || n <= 0) {
    return;
  }
  const int old_cnt = compact_ctx_count_;
  const uint32_t stamp = compact_stamp_cur_;
  for (int i = 0; i < n && compact_ctx_count_ < compact_ctx_cap_; ++i) {
    int32_t tid = ids[i];
    if (tid < 0 || static_cast<size_t>(tid) >= cfg_.n_vocab) continue;
    if (!token_in_compact_[static_cast<size_t>(tid)] &&
        compact_ctx_stamp_[static_cast<size_t>(tid)] != stamp) {
      compact_ctx_stamp_[static_cast<size_t>(tid)] = stamp;
      compact_ctx_host_.push_back(tid);
      ++compact_ctx_count_;
    }
  }
  if (compact_ctx_count_ > old_cnt) {
    (void)hipMemcpyAsync(d_compact_id_map_ + compact_draft_rows_ + old_cnt,
                         compact_ctx_host_.data() + old_cnt,
                         static_cast<size_t>(compact_ctx_count_ - old_cnt) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);
  }
}

bool NemoEngine::SelectSlot(int slot_id) {
  if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return false;
  if (slot_id == active_slot_) return true;
  CanonicalizeGdpBank();
  SaveActiveSlotMeta();
  LoadActiveSlotMeta(slot_id);
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
  return true;
}

bool NemoEngine::EnsureSlotPages(int sid, int needed_tokens) {
  if (!paged_kv_) return needed_tokens <= static_cast<int>(opts_.max_context);
  if (sid < 0 || sid >= static_cast<int>(slots_.size())) return false;
  if (needed_tokens <= 0) return true;
  if (needed_tokens > static_cast<int>(opts_.max_context)) return false;
  auto& sl = slots_[sid];
  int need_pages = (needed_tokens + kKvPageSize - 1) / kKvPageSize;
  int have_pages = static_cast<int>(sl.pages.size());
  if (have_pages >= need_pages) return true;
  int add = need_pages - have_pages;
  if (static_cast<int>(free_pages_.size()) < add) return false;
  for (int i = 0; i < add; ++i) {
    sl.pages.push_back(free_pages_.back());
    free_pages_.pop_back();
  }
  (void)hipMemcpyAsync(sl.d_page_table + have_pages, sl.pages.data() + have_pages,
                       static_cast<size_t>(add) * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
  return true;
}

void NemoEngine::FreeSlotPages(int sid) {
  if (!paged_kv_ || sid < 0 || sid >= static_cast<int>(slots_.size())) return;
  auto& sl = slots_[sid];
  for (int i = static_cast<int>(sl.pages.size()) - 1; i >= 0; --i) {
    free_pages_.push_back(sl.pages[i]);
  }
  sl.pages.clear();
}

int NemoEngine::SlotUsedPages(int slot_id) const {
  if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return 0;
  return static_cast<int>(slots_[slot_id].pages.size());
}

PoolInfo NemoEngine::GetPoolInfo() const {
  PoolInfo pi;
  pi.num_slots = opts_.num_slots;
  pi.max_context = static_cast<int>(opts_.max_context);
  pi.total_pages = kv_total_pages_;
  pi.free_pages = static_cast<int>(free_pages_.size());
  pi.used_pages = kv_total_pages_ - pi.free_pages;
  pi.page_size = kKvPageSize;
  pi.kv_bytes_per_tok = static_cast<int>(kv_k_.size() * (2 * cfg_.head_dim + cfg_.indexer_head_dim) * sizeof(uint16_t));
  return pi;
}

uint64_t NemoEngine::ModelStateHash() const {
  uint64_t h = 0xCBF29CE484222325ULL;
  auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001B3ULL; };
  mix(cfg_.block_count); mix(cfg_.n_layer); mix(cfg_.n_embd); mix(cfg_.n_vocab);
  mix(cfg_.head_dim); mix(cfg_.indexer_head_dim); mix(cfg_.ssm_n_group);
  mix(cfg_.ssm_state_size); mix(cfg_.ssm_v_head_dim); mix(cfg_.ssm_householder);
  mix(static_cast<uint64_t>(opts_.quant_gdp_q)); mix(static_cast<uint64_t>(opts_.quant_attn));
  mix(static_cast<uint64_t>(opts_.quant_dense)); mix(static_cast<uint64_t>(opts_.quant_shexp));
  mix(static_cast<uint64_t>(opts_.quant_latent)); mix(static_cast<uint64_t>(opts_.quant_lmhead));
  return h;
}

void NemoEngine::Reset() {
  if (!gdp_state_.empty()) {
    (void)hipMemsetAsync(gdp_state_[0], 0, gdp_state_.size() * gdp_layer_elems_ * sizeof(float), stream_);
    (void)hipMemsetAsync(gdp_conv_[0],  0, gdp_conv_.size() * conv_layer_elems_ * sizeof(float), stream_);
  }
  gdp_map_.Reset();
  FreeSlotPages(active_slot_);
  pos_ = 0;
  tokens_.clear();
  turn_gen_start_ = 0;
  has_logits_ = false;
  has_prev_h_ = false;
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
  compact_ctx_count_ = 0;
  compact_ctx_slot_ = -1;
  compact_use_for_slot_ = (compact_draft_rows_ > 0);
  if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slots_.size())) {
    slots_[active_slot_].lookup.Clear();
    slots_[active_slot_].lookup_streak = 0;
    slots_[active_slot_].deciles.Reset();
  }
  SaveActiveSlotMeta();
}

static bool UseBf16DensePrefill() {
  static const bool enabled = []() {
    const char* v = std::getenv("TOBU_NEMO_BF16_DENSE");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

void NemoEngine::RunLinearOn(hipStream_t s, hipblasHandle_t blas,
                             BlockQ8_1* q8_scratch, const PlanarActQ8& pq8_scratch,
                             uint16_t* bf16_w, uint16_t* bf16_x,
                             const DevTensor& w, const float* x_f32, const BlockQ8_1* x_q8,
                             const PlanarActQ8* x_pq8,
                             float* out_f32, int n_tokens, bool apply_act,
                             const uint16_t* x_bf16_panel) {
  if (w.pq8.w != nullptr) {
    const int m_pad = (n_tokens + 127) & ~127;
    const size_t w_cap = (bf16_w == d_bf16_w_)
                             ? (static_cast<size_t>(12288) * cfg_.n_embd)
                             : (static_cast<size_t>(cfg_.n_embd) * cfg_.n_embd);
    const size_t x_cap = (bf16_x == d_bf16_x_)
                             ? (static_cast<size_t>(opts_.max_batch) * 12288)
                             : (static_cast<size_t>(opts_.max_batch) * cfg_.n_embd);
    if (UseBf16DensePrefill() && n_tokens >= 128 &&
        (w.rows & 127) == 0 && (w.cols & 31) == 0 &&
        bf16_w != nullptr && (x_bf16_panel != nullptr || bf16_x != nullptr) &&
        static_cast<size_t>(w.rows) * w.cols <= w_cap &&
        (x_bf16_panel != nullptr || static_cast<size_t>(m_pad) * w.cols <= x_cap)) {
      const uint16_t* xp = x_bf16_panel;
      if (xp == nullptr) {
        LaunchPackF32ToBf16Panel(x_f32, bf16_x, n_tokens, w.cols, s);
        xp = bf16_x;
      }
      LaunchExpandPlanarQ8ToBf16Panel(w.pq8, bf16_w, w.rows, w.cols, s);
      LaunchGemmBf16TileProduct(xp, bf16_w, out_f32, n_tokens, w.rows, w.cols,
                                apply_act, cfg_.relu_clamp, s);
      return;
    }
    PlanarActQ8 pq = pq8_scratch;
    if (x_pq8 != nullptr) {
      pq = *x_pq8;
    } else {
      LaunchQuantizePlanarQ8(x_f32, pq8_scratch, n_tokens, w.cols, s);
    }
    LaunchLinearPlanarQ8(w.pq8, pq, out_f32, w.rows, n_tokens, w.cols, s, apply_act, cfg_.relu_clamp);
    return;
  }
  if (w.piq4.w != nullptr) {
    PlanarActQ8 pq = pq8_scratch;
    if (x_pq8 != nullptr) {
      pq = *x_pq8;
    } else {
      LaunchQuantizePlanarQ8(x_f32, pq8_scratch, n_tokens, w.cols, s);
    }
    LaunchLinearPlanarIq4(w.piq4, pq, out_f32, w.rows, n_tokens, w.cols, s, apply_act, cfg_.relu_clamp);
    return;
  }
  const BlockQ8_1* q8_ptr = x_q8;
  bool want_q8 = (w.type == GgmlType::Q8_0) || (w.type == GgmlType::IQ4_NL) ||
                 (n_tokens <= 8 && w.type == GgmlType::Q6_K);
  if (want_q8 && q8_ptr == nullptr) {
    LaunchQuantizeQ8_1(x_f32, q8_scratch, n_tokens, w.cols, s);
    q8_ptr = q8_scratch;
  }
  LaunchLinear(blas, w.ptr, w.type, x_f32, q8_ptr, out_f32,
               bf16_w, bf16_x, w.rows, n_tokens, w.cols, s, apply_act, cfg_.relu_clamp);
}

void NemoEngine::RunLinear(const DevTensor& w, const float* x_f32, const BlockQ8_1* x_q8,
                           float* out_f32, int n_tokens, bool apply_act,
                           const PlanarActQ8* x_pq8, const uint16_t* x_bf16_panel) {
  RunLinearOn(stream_, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_,
              w, x_f32, x_q8, x_pq8, out_f32, n_tokens, apply_act, x_bf16_panel);
}

void NemoEngine::RunLmHead(const float* h_f32, const BlockQ8_1* h_q8, const PlanarActQ8* h_pq8,
                           int n_tokens, float* out_logits, bool use_screen, double screen_margin) {
  if (use_screen && head_sc_.radius != nullptr && output_.pq8.w != nullptr &&
      output_draft_q4_.piq4.w != nullptr && n_tokens >= 1 && n_tokens <= kTreeMaxRows) {
    PlanarActQ8 pq = d_x_pq8_;
    if (h_pq8 != nullptr) {
      pq = *h_pq8;
    } else {
      LaunchQuantizePlanarQ8(h_f32, d_x_pq8_, n_tokens, static_cast<int>(cfg_.n_embd), stream_);
    }
    LaunchLmHeadCauchyScreen(output_.pq8, output_draft_q4_.piq4, pq, head_sc_,
                             out_logits, static_cast<int>(cfg_.n_vocab), n_tokens,
                             static_cast<int>(cfg_.n_embd), screen_margin, stream_,
                             head_ran_pick_, head_ran_pick_ ? &head_margins_ : nullptr);
    last_lm_head_used_screen_ = true;
    return;
  }
  last_lm_head_used_screen_ = false;
  RunLinear(output_, h_f32, h_q8, out_logits, n_tokens, false, h_pq8);
  if (opts_.head_rescore_k > 0 && output_bf16_.ptr != nullptr && d_head_topk_ != nullptr) {
    LaunchTopKSelect(out_logits, d_head_topk_, n_tokens, cfg_.n_vocab, opts_.head_rescore_k, stream_);
    LaunchLmHeadRescoreBf16(static_cast<const uint16_t*>(output_bf16_.ptr),
                            h_f32, d_head_topk_, out_logits,
                            n_tokens, opts_.head_rescore_k, cfg_.n_vocab, cfg_.n_embd, stream_);
  }
}

void NemoEngine::ProfInit() {
  ProfDestroy();
  const char* env_p = std::getenv("TOBU_NEMO_PROFILE");
  prof_enabled_ = (env_p != nullptr && std::strcmp(env_p, "0") != 0 && env_p[0] != '\0');
  prof_mode_ = 0;
  prof_depth_ = 0;
  prof_count_ = 0;
  std::memset(prof_ms_, 0, sizeof(prof_ms_));
  std::memset(prof_calls_, 0, sizeof(prof_calls_));
  std::memset(prof_wall_ms_, 0, sizeof(prof_wall_ms_));
  std::memset(prof_tokens_, 0, sizeof(prof_tokens_));
  if (!prof_enabled_) return;
  prof_spans_.resize(kProfCap);
  for (int i = 0; i < kProfCap; ++i) {
    (void)hipEventCreate(&prof_spans_[i].start);
    (void)hipEventCreate(&prof_spans_[i].stop);
  }
}

void NemoEngine::ProfDestroy() {
  for (auto& sp : prof_spans_) {
    if (sp.start) (void)hipEventDestroy(sp.start);
    if (sp.stop) (void)hipEventDestroy(sp.stop);
  }
  prof_spans_.clear();
  prof_count_ = 0;
  prof_enabled_ = false;
}

void NemoEngine::ProfFlush() {
  if (!prof_enabled_ || prof_count_ == 0) return;
  (void)hipStreamSynchronize(stream_);
  for (int i = 0; i < prof_count_; ++i) {
    float ms = 0.0f;
    if (hipEventElapsedTime(&ms, prof_spans_[i].start, prof_spans_[i].stop) == hipSuccess) {
      int m = prof_spans_[i].mode;
      int p = static_cast<int>(prof_spans_[i].phase);
      prof_ms_[m][p] += static_cast<double>(ms);
      prof_calls_[m][p] += 1;
    }
  }
  prof_count_ = 0;
}

int NemoEngine::ProfBegin(ProfPhase p) {
  if (!prof_enabled_) return -1;
  if (prof_depth_ > 0) {
    ++prof_depth_;
    return -1;
  }
  if (prof_count_ >= kProfCap) ProfFlush();
  int idx = prof_count_++;
  prof_spans_[idx].phase = p;
  prof_spans_[idx].mode = prof_mode_;
  (void)hipEventRecord(prof_spans_[idx].start, stream_);
  prof_depth_ = 1;
  return idx;
}

void NemoEngine::ProfEnd(int idx) {
  if (!prof_enabled_) return;
  if (prof_depth_ > 1) {
    --prof_depth_;
    return;
  }
  prof_depth_ = 0;
  if (idx >= 0 && idx < prof_count_) {
    (void)hipEventRecord(prof_spans_[idx].stop, stream_);
  }
}

void NemoEngine::ProfDump(const char* tag, int mode, int n_tok, double wall_ms,
                          const double prev_ms[kProfPhases], const uint64_t prev_calls[kProfPhases]) {
  if (!prof_enabled_) return;
  static const char* kNames[kProfPhases] = {
      "embed_hc", "gdp_proj", "gdp_conv", "gdp_step", "gdp_gate_norm",
      "mqa_proj", "dsa_idx_proj", "dsa_idx_score", "dsa_topk", "mqa_attn",
      "dense_ffn", "moe_router_lat", "moe_exp_up", "moe_exp_down", "moe_shexp",
      "lm_head", "mtp_draft", "mtp_head", "mtp_rollback", "memcpy_other"
  };
  double gpu_sum = 0.0;
  double d_ms[kProfPhases];
  uint64_t d_c[kProfPhases];
  for (int i = 0; i < kProfPhases; ++i) {
    d_ms[i] = prof_ms_[mode][i] - prev_ms[i];
    d_c[i]  = prof_calls_[mode][i] - prev_calls[i];
    gpu_sum += d_ms[i];
  }
  double host_ms = wall_ms - gpu_sum;
  double tps = (wall_ms > 0.0) ? (static_cast<double>(n_tok) * 1000.0 / wall_ms) : 0.0;
  std::fprintf(stderr,
               "\n[PROFILE %s] n_tok=%d pos=%d wall=%.2fms (%.2f tok/s) gpu_sum=%.2fms host_overhead=%.2fms (%.1f%%)\n",
               tag, n_tok, pos_, wall_ms, tps, gpu_sum, host_ms,
               wall_ms > 0.0 ? (100.0 * host_ms / wall_ms) : 0.0);
  for (int i = 0; i < kProfPhases; ++i) {
    if (d_c[i] == 0 && d_ms[i] == 0.0) continue;
    double pct = wall_ms > 0.0 ? (100.0 * d_ms[i] / wall_ms) : 0.0;
    double per_tok = n_tok > 0 ? (d_ms[i] / n_tok) : 0.0;
    std::fprintf(stderr, "  %-16s : %8.2f ms (%5.1f%%) | %6.3f ms/tok | calls=%llu\n",
                 kNames[i], d_ms[i], pct, per_tok, static_cast<unsigned long long>(d_c[i]));
  }
  std::fflush(stderr);
}

void NemoEngine::CanonicalizeGdpBank() {
  if (gdp_state_.empty() || gdp_map_.Canonical()) return;
  LaunchGdpCanonicalize(gdp_conv_[0], gdp_state_[0], rb_conv_all_, rb_gdp_all_,
                        static_cast<int>(gdp_state_.size()), gdp_layer_elems_,
                        static_cast<int>(cfg_.GdpChannels()), gdp_map_, stream_);
  gdp_map_.Reset();
}

void NemoEngine::RunGdpBlock(const DevLayer& l, const float* x, const BlockQ8_1* x_q8,
                             const PlanarActQ8* x_pq8, float* out, int n_tokens,
                             bool save_rb_slots, const TreeFork& fork,
                             const BatchSlotSlice* batch) {
  static const bool use_gdp_8lane = []() {
    const char* v = std::getenv("TOBU_NEMO_GDP_8LANE");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  const bool can_fused_gdp = (n_tokens > kTreeMaxRows && !save_rb_slots &&
                              cfg_.ssm_state_size == 128 && cfg_.ssm_v_head_dim == 64 && cfg_.ssm_householder == 3);
  const bool can_fused_decode = (n_tokens >= 1 && n_tokens <= kTreeMaxRows &&
                                 cfg_.ssm_state_size == 128 && cfg_.ssm_v_head_dim == 64 &&
                                 cfg_.ssm_householder == 3 && cfg_.ssm_conv_kernel == 4);
  bool compact_qkv_bf16 = false;
  {
    ProfScope ps(this, ProfPhase::GDP_PROJ);
    const BlockQ8_1* xq = x_q8;
    const PlanarActQ8* xpq = x_pq8;
    const uint16_t* xbp = nullptr;
    const int m_pad = (n_tokens + 127) & ~127;
    if (UseBf16DensePrefill() && n_tokens >= 128 &&
        static_cast<size_t>(m_pad) * cfg_.n_embd <= static_cast<size_t>(opts_.max_batch) * 12288 &&
        l.wq.pq8.w != nullptr && l.wk.pq8.w != nullptr && l.wv.pq8.w != nullptr && l.wg.pq8.w != nullptr) {
      LaunchPackF32ToBf16Panel(x, d_bf16_x_, n_tokens, cfg_.n_embd, stream_);
      xbp = d_bf16_x_;
    } else {
      bool any_pq = (l.wq.pq8.w || l.wk.pq8.w || l.wv.pq8.w || l.wg.pq8.w ||
                     l.wq.piq4.w || l.wk.piq4.w || l.wv.piq4.w || l.wg.piq4.w);
      if (any_pq && xpq == nullptr) {
        LaunchQuantizePlanarQ8(x, d_x_pq8_, n_tokens, cfg_.n_embd, stream_);
        xpq = &d_x_pq8_;
      }
    }
    bool any_q8 = ((l.wq.type == GgmlType::IQ4_NL && !l.wq.piq4.w) ||
                   (l.wk.type == GgmlType::IQ4_NL && !l.wk.piq4.w) ||
                   (l.wv.type == GgmlType::IQ4_NL && !l.wv.piq4.w) ||
                   (l.wg.type == GgmlType::IQ4_NL && !l.wg.piq4.w) ||
                   (n_tokens <= kTreeMaxRows && (l.wq.type == GgmlType::Q6_K || l.wk.type == GgmlType::Q6_K ||
                                      l.wv.type == GgmlType::Q6_K || l.wg.type == GgmlType::Q6_K)));
    if (any_q8 && xq == nullptr) {
      LaunchQuantizeQ8_1(x, d_x_q8_, n_tokens, cfg_.n_embd, stream_);
      xq = d_x_q8_;
    }
    if (can_fused_gdp && use_gdp_8lane && xbp != nullptr &&
        (l.wq.rows & 127) == 0 && (l.wk.rows & 127) == 0 &&
        (l.wv.rows & 127) == 0 && (l.wg.rows & 127) == 0) {
      compact_qkv_bf16 = true;
      auto proj_compact = [&](const DevTensor& w, float* dst_buf) {
        LaunchExpandPlanarQ8ToBf16Panel(w.pq8, d_bf16_w_, w.rows, w.cols, stream_);
        LaunchGemmBf16TileProductCompactOut(xbp, d_bf16_w_, reinterpret_cast<uint16_t*>(dst_buf),
                                            n_tokens, w.rows, w.cols, stream_);
      };
      proj_compact(l.wq, d_q_);
      proj_compact(l.wk, d_k_);
      proj_compact(l.wv, d_v_);
      proj_compact(l.wg, d_gate_);
    } else if (n_tokens >= 1 && n_tokens <= 8 && xpq != nullptr &&
               l.wq.pq8.w != nullptr && l.wk.pq8.w != nullptr &&
               l.wv.pq8.w != nullptr && l.wg.pq8.w != nullptr) {
      LaunchLinearPlanarQ8Quad(l.wq.pq8, l.wq.rows, d_q_,
                               l.wk.pq8, l.wk.rows, d_k_,
                               l.wv.pq8, l.wv.rows, d_v_,
                               l.wg.pq8, l.wg.rows, d_gate_,
                               *xpq, n_tokens, cfg_.n_embd, stream_);
    } else {
      RunLinear(l.wq,        x, xq, d_q_,     n_tokens, false, xpq, xbp);
      RunLinear(l.wk,        x, xq, d_k_,     n_tokens, false, xpq, xbp);
      RunLinear(l.wv,        x, xq, d_v_,     n_tokens, false, xpq, xbp);
      RunLinear(l.wg,        x, xq, d_gate_,  n_tokens, false, xpq, xbp);
    }
    if (n_tokens > kTreeMaxRows && l.ssm_alpha.type == GgmlType::BF16 && l.ssm_beta.type == GgmlType::BF16) {
      LaunchLinearBf16PairHipblas(blas_,
                                   static_cast<const uint16_t*>(l.ssm_alpha.ptr),
                                   static_cast<const uint16_t*>(l.ssm_beta.ptr),
                                   x, d_bf16_x_, d_alpha_, d_beta_,
                                   static_cast<int>(l.ssm_alpha.rows),
                                   static_cast<int>(l.ssm_beta.rows),
                                   n_tokens, cfg_.n_embd, stream_);
    } else if (n_tokens >= 1 && n_tokens <= kTreeMaxRows &&
               l.ssm_alpha.type == GgmlType::BF16 && l.ssm_beta.type == GgmlType::BF16) {
      LaunchLinearBf16PairMc(static_cast<const uint16_t*>(l.ssm_alpha.ptr), static_cast<int>(l.ssm_alpha.rows), d_alpha_,
                             static_cast<const uint16_t*>(l.ssm_beta.ptr), static_cast<int>(l.ssm_beta.rows), d_beta_,
                             x, n_tokens, cfg_.n_embd, stream_);
    } else {
      RunLinear(l.ssm_alpha, x, xq, d_alpha_, n_tokens, false, xpq);
      RunLinear(l.ssm_beta,  x, xq, d_beta_,  n_tokens, false, xpq);
    }
  }

  if (can_fused_decode) {
    const bool wo_uses_pq8 = (l.wo.pq8.w != nullptr || l.wo.piq4.w != nullptr);
    {
      ProfScope ps(this, ProfPhase::GDP_STEP);
      if (batch != nullptr) {
        if (batch->all_single) {
          BatchGdpArgs bargs{};
          bargs.count = batch->count;
          for (int bi = 0; bi < batch->count; ++bi) {
            bargs.conv_base[bi]  = batch->gdp_conv_base[bi];
            bargs.state_base[bi] = batch->gdp_state_base[bi];
          }
          LaunchGdpFusedDecodeBatched(d_q_, d_k_, d_v_, d_gate_, d_alpha_, d_beta_,
                                      static_cast<const float*>(l.ssm_conv1d.ptr),
                                      static_cast<const float*>(l.ssm_a.ptr),
                                      static_cast<const float*>(l.ssm_dt_b.ptr),
                                      static_cast<const float*>(l.ssm_norm.ptr),
                                      cfg_.ssm_decay_min, cfg_.rms_eps,
                                      bargs, l.gdp_idx,
                                      wo_uses_pq8 ? nullptr : d_buf_a_,
                                      wo_uses_pq8 ? &d_x_pq8_ : nullptr,
                                      cfg_.ssm_n_group, stream_);
        } else {
          const int gdp_cnt = static_cast<int>(gdp_state_.size());
          const size_t q_str = l.wq.rows;
          const size_t k_str = l.wk.rows;
          const size_t v_str = l.wv.rows;
          const size_t g_str = l.wg.rows;
          const size_t a_str = l.ssm_alpha.rows;
          const size_t b_str = l.ssm_beta.rows;
          const size_t o_str = cfg_.ssm_inner_size;
          const GdpBankMap canon_map{};
          for (int bi = 0; bi < batch->count; ++bi) {
            const int off = batch->row_offset[bi];
            const int rc  = batch->row_count[bi];
            const bool snaps = (rc > 1);
            float* snap_mat_g = snaps
                ? (rb_gdp_all_ + static_cast<size_t>(batch->snap_mat_off[bi]) * gdp_cnt * gdp_layer_elems_)
                : rb_gdp_all_;
            float* snap_conv_g = snaps
                ? (rb_conv_all_ + static_cast<size_t>(batch->snap_conv_off[bi]) * gdp_cnt * cfg_.GdpChannels())
                : rb_conv_all_;
            PlanarActQ8 out_pq8_g{
                d_x_pq8_.i8 + static_cast<size_t>(off) * o_str,
                d_x_pq8_.sc + static_cast<size_t>(off) * (o_str / 32)};
            LaunchGdpFusedDecode(d_q_ + static_cast<size_t>(off) * q_str,
                                 d_k_ + static_cast<size_t>(off) * k_str,
                                 d_v_ + static_cast<size_t>(off) * v_str,
                                 d_gate_ + static_cast<size_t>(off) * g_str,
                                 d_alpha_ + static_cast<size_t>(off) * a_str,
                                 d_beta_ + static_cast<size_t>(off) * b_str,
                                 static_cast<const float*>(l.ssm_conv1d.ptr),
                                 static_cast<const float*>(l.ssm_a.ptr),
                                 static_cast<const float*>(l.ssm_dt_b.ptr),
                                 static_cast<const float*>(l.ssm_norm.ptr),
                                 cfg_.ssm_decay_min, cfg_.rms_eps,
                                 batch->gdp_conv_base[bi], batch->gdp_state_base[bi],
                                 snap_conv_g, snap_mat_g,
                                 l.gdp_idx, gdp_cnt,
                                 canon_map, batch->fork[bi], snaps,
                                 wo_uses_pq8 ? nullptr : (d_buf_a_ + static_cast<size_t>(off) * o_str),
                                 wo_uses_pq8 ? &out_pq8_g : nullptr,
                                 rc, cfg_.ssm_n_group, stream_);
          }
        }
      } else {
        LaunchGdpFusedDecode(d_q_, d_k_, d_v_, d_gate_, d_alpha_, d_beta_,
                             static_cast<const float*>(l.ssm_conv1d.ptr),
                             static_cast<const float*>(l.ssm_a.ptr),
                             static_cast<const float*>(l.ssm_dt_b.ptr),
                             static_cast<const float*>(l.ssm_norm.ptr),
                             cfg_.ssm_decay_min, cfg_.rms_eps,
                             gdp_conv_[0], gdp_state_[0],
                             rb_conv_all_, rb_gdp_all_,
                             l.gdp_idx, static_cast<int>(gdp_state_.size()),
                             gdp_map_, fork, (save_rb_slots && n_tokens > 1),
                             wo_uses_pq8 ? nullptr : d_buf_a_,
                             wo_uses_pq8 ? &d_x_pq8_ : nullptr,
                             n_tokens, cfg_.ssm_n_group, stream_);
      }
    }
    {
      ProfScope ps(this, ProfPhase::GDP_PROJ);
      RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens, false, wo_uses_pq8 ? &d_x_pq8_ : nullptr);
    }
    return;
  }

  float* rb_conv_ptr  = nullptr;
  size_t rb_conv_str  = 0;
  float* rb_state_ptr = nullptr;
  size_t rb_state_str = 0;
  if (save_rb_slots && n_tokens > 1 && !gdp_state_.empty()) {
    rb_conv_str  = gdp_conv_.size() * conv_layer_elems_;
    rb_conv_ptr  = rb_conv_all_ + static_cast<size_t>(l.gdp_idx) * conv_layer_elems_;
    rb_state_str = gdp_state_.size() * gdp_layer_elems_;
    rb_state_ptr = rb_gdp_all_ + static_cast<size_t>(l.gdp_idx) * gdp_layer_elems_;
  }

  if (can_fused_gdp) {
    const int m_pad = (n_tokens + 127) & ~127;
    const bool wo_uses_bf16 = (UseBf16DensePrefill() && l.wo.pq8.w != nullptr && n_tokens >= 128 &&
                               static_cast<size_t>(m_pad) * l.wo.cols <= static_cast<size_t>(opts_.max_batch) * 12288);
    const bool wo_uses_pq8 = !wo_uses_bf16 && (l.wo.pq8.w != nullptr || l.wo.piq4.w != nullptr);
    if (use_gdp_8lane && (wo_uses_bf16 || !wo_uses_pq8)) {
      {
        ProfScope ps(this, ProfPhase::GDP_STEP);
        LaunchGdpFusedPrefill8Lane(d_q_, d_k_, d_v_, d_gate_, compact_qkv_bf16,
                                   d_alpha_, d_beta_,
                                   static_cast<const float*>(l.ssm_conv1d.ptr),
                                   static_cast<const float*>(l.ssm_a.ptr),
                                   static_cast<const float*>(l.ssm_dt_b.ptr),
                                   static_cast<const float*>(l.ssm_norm.ptr),
                                   cfg_.ssm_decay_min, cfg_.rms_eps,
                                   gdp_conv_[l.gdp_idx], gdp_state_[l.gdp_idx],
                                   wo_uses_bf16 ? nullptr : d_buf_a_,
                                   wo_uses_bf16 ? d_bf16_x_ : nullptr,
                                   n_tokens, cfg_.ssm_n_group, stream_);
      }
      {
        ProfScope ps(this, ProfPhase::GDP_PROJ);
        RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens, false, nullptr,
                  wo_uses_bf16 ? d_bf16_x_ : nullptr);
      }
      return;
    }
    {
      ProfScope ps(this, ProfPhase::GDP_STEP);
      LaunchGdpFusedPrefill(d_q_, d_k_, d_v_, d_gate_, d_alpha_, d_beta_,
                            static_cast<const float*>(l.ssm_conv1d.ptr),
                            static_cast<const float*>(l.ssm_a.ptr),
                            static_cast<const float*>(l.ssm_dt_b.ptr),
                            static_cast<const float*>(l.ssm_norm.ptr),
                            cfg_.ssm_decay_min, cfg_.rms_eps,
                            gdp_conv_[l.gdp_idx], gdp_state_[l.gdp_idx],
                            wo_uses_pq8 ? nullptr : d_buf_a_,
                            wo_uses_pq8 ? &d_x_pq8_ : nullptr,
                            n_tokens, cfg_.ssm_n_group, stream_);
    }
    {
      ProfScope ps(this, ProfPhase::GDP_PROJ);
      RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens, false, wo_uses_pq8 ? &d_x_pq8_ : nullptr);
    }
    return;
  }

  {
    ProfScope ps(this, ProfPhase::GDP_CONV);
    LaunchGdpConv1dSilu(d_q_, d_k_, d_v_,
                        gdp_conv_[l.gdp_idx], static_cast<const float*>(l.ssm_conv1d.ptr),
                        d_buf_a_, n_tokens,
                        cfg_.ssm_n_group, cfg_.ssm_state_size, cfg_.ssm_v_head_dim, cfg_.ssm_householder,
                        stream_, rb_conv_ptr, rb_conv_str);
  }

  {
    ProfScope ps(this, ProfPhase::GDP_STEP);
    LaunchGdpStepR3(d_buf_a_, d_alpha_, d_beta_,
                    static_cast<const float*>(l.ssm_a.ptr),
                    static_cast<const float*>(l.ssm_dt_b.ptr),
                    cfg_.ssm_decay_min,
                    gdp_state_[l.gdp_idx], d_buf_b_,
                    n_tokens, cfg_.ssm_n_group, cfg_.ssm_state_size, cfg_.ssm_v_head_dim, cfg_.ssm_householder,
                    stream_, rb_state_ptr, rb_state_str);
  }

  {
    ProfScope ps(this, ProfPhase::GDP_GATE_NORM);
    LaunchGdpGateRmsNorm(d_buf_b_, d_gate_, static_cast<const float*>(l.ssm_norm.ptr),
                         d_buf_a_, n_tokens, cfg_.ssm_n_group, cfg_.ssm_v_head_dim, cfg_.rms_eps, stream_);
  }

  {
    ProfScope ps(this, ProfPhase::GDP_PROJ);
    RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens);
  }
}

void NemoEngine::RunMqaDsaBlock(const DevLayer& l, const float* x, const BlockQ8_1* x_q8,
                                const PlanarActQ8* x_pq8, float* out,
                                int n_tokens, int pos_start, const TreeFork& fork,
                                const BatchSlotSlice* batch) {
  const BlockQ8_1* xq = x_q8;
  const PlanarActQ8* xpq = x_pq8;
  {
    ProfScope ps(this, ProfPhase::MQA_PROJ);
    const uint16_t* xbp = nullptr;
    const int m_pad = (n_tokens + 127) & ~127;
    if (UseBf16DensePrefill() && n_tokens >= 128 &&
        static_cast<size_t>(m_pad) * cfg_.n_embd <= static_cast<size_t>(opts_.max_batch) * 12288 &&
        l.wq.pq8.w != nullptr && l.wk.pq8.w != nullptr && l.wv.pq8.w != nullptr) {
      LaunchPackF32ToBf16Panel(x, d_bf16_x_, n_tokens, cfg_.n_embd, stream_);
      xbp = d_bf16_x_;
    } else if (xpq == nullptr && (l.wq.pq8.w != nullptr || l.wq.piq4.w != nullptr)) {
      LaunchQuantizePlanarQ8(x, d_x_pq8_, n_tokens, cfg_.n_embd, stream_);
      xpq = &d_x_pq8_;
    }
    if (xq == nullptr &&
        ((l.wq.type == GgmlType::IQ4_NL && l.wq.piq4.w == nullptr) || (n_tokens <= kTreeMaxRows && l.wq.type == GgmlType::Q6_K))) {
      LaunchQuantizeQ8_1(x, d_x_q8_, n_tokens, cfg_.n_embd, stream_);
      xq = d_x_q8_;
    }
    if (n_tokens >= 1 && n_tokens <= 8 && xpq != nullptr &&
        l.wq.pq8.w != nullptr && l.wk.pq8.w != nullptr && l.wv.pq8.w != nullptr) {
      LaunchLinearPlanarQ8Triple(l.wq.pq8, l.wq.rows, d_q_,
                                 l.wk.pq8, l.wk.rows, d_k_,
                                 l.wv.pq8, l.wv.rows, d_v_,
                                 *xpq, n_tokens, cfg_.n_embd, stream_);
    } else {
      RunLinear(l.wq, x, xq, d_q_, n_tokens, false, xpq, xbp);
      RunLinear(l.wk, x, xq, d_k_, n_tokens, false, xpq, xbp);
      RunLinear(l.wv, x, xq, d_v_, n_tokens, false, xpq, xbp);
    }
  }

  {
    ProfScope ps(this, ProfPhase::DSA_IDX_PROJ);
    // DSA indexer key projection + LayerNorm
    RunLinear(l.idx_attn_k, x, xq, d_buf_a_, n_tokens, false, xpq);
    LaunchLayerNorm(d_buf_a_,
                    static_cast<const float*>(l.idx_k_norm.ptr),
                    static_cast<const float*>(l.idx_k_norm_b.ptr),
                    d_idx_k_, n_tokens, cfg_.indexer_head_dim, cfg_.ln_eps, stream_);

    if (batch != nullptr) {
      if (batch->all_single) {
        BatchKvArgs kv_args{};
        kv_args.count = batch->count;
        for (int bi = 0; bi < batch->count; ++bi) {
          kv_args.pos[bi]        = batch->pos[bi];
          kv_args.page_table[bi] = batch->page_table[bi];
        }
        LaunchKvAppendBatched(d_k_, d_v_, d_idx_k_,
                              kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                              kv_args, cfg_.head_dim, cfg_.indexer_head_dim, stream_);
      } else {
        for (int bi = 0; bi < batch->count; ++bi) {
          const int off = batch->row_offset[bi];
          const int rc  = batch->row_count[bi];
          LaunchKvAppend(d_k_ + static_cast<size_t>(off) * cfg_.head_dim,
                         d_v_ + static_cast<size_t>(off) * cfg_.head_dim,
                         d_idx_k_ + static_cast<size_t>(off) * cfg_.indexer_head_dim,
                         kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                         rc, batch->pos[bi], cfg_.head_dim, cfg_.indexer_head_dim, stream_,
                         batch->page_table[bi]);
        }
      }
    } else {
      LaunchKvAppend(d_k_, d_v_, d_idx_k_,
                     kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                     n_tokens, pos_start, cfg_.head_dim, cfg_.indexer_head_dim, stream_,
                     d_page_table_);
    }
  }

  if (batch != nullptr) {
    if (batch->all_single) {
      BatchKvArgs dsa_args{};
      BatchMqaArgs mqa_args{};
      dsa_args.count = batch->count;
      mqa_args.count = batch->count;
      bool any_sparse = false;
      for (int bi = 0; bi < batch->count; ++bi) {
        dsa_args.pos[bi]        = batch->pos[bi];
        dsa_args.page_table[bi] = batch->page_table[bi];
        mqa_args.pos[bi]        = batch->pos[bi];
        mqa_args.page_table[bi] = batch->page_table[bi];
        const bool sp = (batch->pos[bi] + 1 > static_cast<int>(cfg_.indexer_top_k));
        mqa_args.use_topk[bi]   = sp ? 1u : 0u;
        if (sp) any_sparse = true;
      }
      if (any_sparse) {
        {
          ProfScope ps(this, ProfPhase::DSA_IDX_PROJ);
          LaunchLayerNorm(x,
                          static_cast<const float*>(l.idx_q_norm.ptr),
                          static_cast<const float*>(l.idx_q_norm_b.ptr),
                          d_buf_a_, n_tokens, cfg_.n_embd, cfg_.ln_eps, stream_);
          RunLinear(l.idx_attn_q_b, d_buf_a_, nullptr, d_idx_q_, n_tokens);
          RunLinear(l.idx_proj, x, nullptr, d_idx_w_, n_tokens, false, xpq);
        }
        {
          ProfScope ps(this, ProfPhase::DSA_IDX_SCORE);
          const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.indexer_n_head * cfg_.indexer_head_dim));
          LaunchStreamingDsaTopKBatched(d_idx_q_, idx_k_[l.attn_idx], d_idx_w_,
                                        dsa_sc_, d_idx_topk_, dsa_args, cfg_.indexer_top_k,
                                        cfg_.indexer_n_head, cfg_.indexer_head_dim, w_scale, stream_);
        }
      }
      {
        ProfScope ps(this, ProfPhase::MQA_ATTN);
        LaunchMqaAttentionBatched(d_q_, kv_k_[l.attn_idx], kv_v_[l.attn_idx],
                                  any_sparse ? d_idx_topk_ : nullptr, d_buf_a_, d_mqa_splitk_,
                                  mqa_args, cfg_.indexer_top_k,
                                  cfg_.n_head, cfg_.head_dim, stream_);
      }
    } else {
      bool any_sparse = false;
      for (int bi = 0; bi < batch->count; ++bi) {
        if (batch->pos[bi] + batch->row_count[bi] > static_cast<int>(cfg_.indexer_top_k)) {
          any_sparse = true;
          break;
        }
      }
      if (any_sparse) {
        {
          ProfScope ps(this, ProfPhase::DSA_IDX_PROJ);
          LaunchLayerNorm(x,
                          static_cast<const float*>(l.idx_q_norm.ptr),
                          static_cast<const float*>(l.idx_q_norm_b.ptr),
                          d_buf_a_, n_tokens, cfg_.n_embd, cfg_.ln_eps, stream_);
          RunLinear(l.idx_attn_q_b, d_buf_a_, nullptr, d_idx_q_, n_tokens);
          RunLinear(l.idx_proj, x, nullptr, d_idx_w_, n_tokens, false, xpq);
        }
        {
          ProfScope ps(this, ProfPhase::DSA_IDX_SCORE);
          const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.indexer_n_head * cfg_.indexer_head_dim));
          const size_t iq_str = static_cast<size_t>(cfg_.indexer_n_head) * cfg_.indexer_head_dim;
          const size_t iw_str = static_cast<size_t>(cfg_.indexer_n_head);
          for (int bi = 0; bi < batch->count; ++bi) {
            const int off = batch->row_offset[bi];
            const int rc  = batch->row_count[bi];
            const int n_kv_g = batch->pos[bi] + rc;
            if (n_kv_g > static_cast<int>(cfg_.indexer_top_k)) {
              LaunchStreamingDsaTopK(d_idx_q_ + static_cast<size_t>(off) * iq_str,
                                     idx_k_[l.attn_idx],
                                     d_idx_w_ + static_cast<size_t>(off) * iw_str,
                                     dsa_sc_,
                                     d_idx_topk_ + static_cast<size_t>(off) * cfg_.indexer_top_k,
                                     rc, batch->pos[bi], n_kv_g, cfg_.indexer_top_k,
                                     cfg_.indexer_n_head, cfg_.indexer_head_dim, w_scale, stream_,
                                     batch->fork[bi], batch->page_table[bi]);
            }
          }
        }
      }
      {
        ProfScope ps(this, ProfPhase::MQA_ATTN);
        const size_t q_str = static_cast<size_t>(cfg_.n_head) * cfg_.head_dim;
        for (int bi = 0; bi < batch->count; ++bi) {
          const int off = batch->row_offset[bi];
          const int rc  = batch->row_count[bi];
          const int n_kv_g = batch->pos[bi] + rc;
          const int32_t* topk_g = (n_kv_g > static_cast<int>(cfg_.indexer_top_k))
                                      ? (d_idx_topk_ + static_cast<size_t>(off) * cfg_.indexer_top_k)
                                      : nullptr;
          LaunchMqaAttention(d_q_ + static_cast<size_t>(off) * q_str,
                             kv_k_[l.attn_idx], kv_v_[l.attn_idx], topk_g,
                             d_buf_a_ + static_cast<size_t>(off) * q_str, d_mqa_splitk_,
                             rc, batch->pos[bi], n_kv_g, cfg_.indexer_top_k,
                             cfg_.n_head, cfg_.head_dim, stream_, batch->fork[bi],
                             batch->page_table[bi], kv_pool_tokens_);
        }
      }
    }
  } else {
    const int n_kv = pos_start + n_tokens;
    const int32_t* topk_ptr = nullptr;
    if (n_kv > static_cast<int>(cfg_.indexer_top_k)) {
      {
        ProfScope ps(this, ProfPhase::DSA_IDX_PROJ);
        LaunchLayerNorm(x,
                        static_cast<const float*>(l.idx_q_norm.ptr),
                        static_cast<const float*>(l.idx_q_norm_b.ptr),
                        d_buf_a_, n_tokens, cfg_.n_embd, cfg_.ln_eps, stream_);
        RunLinear(l.idx_attn_q_b, d_buf_a_, nullptr, d_idx_q_, n_tokens);
        RunLinear(l.idx_proj, x, nullptr, d_idx_w_, n_tokens, false, xpq);
      }

      {
        ProfScope ps(this, ProfPhase::DSA_IDX_SCORE);
        float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.indexer_n_head * cfg_.indexer_head_dim));
        LaunchStreamingDsaTopK(d_idx_q_, idx_k_[l.attn_idx], d_idx_w_,
                               dsa_sc_, d_idx_topk_, n_tokens, pos_start, n_kv, cfg_.indexer_top_k,
                               cfg_.indexer_n_head, cfg_.indexer_head_dim, w_scale, stream_, fork,
                               d_page_table_);
      }
      topk_ptr = d_idx_topk_;
    }

    {
      ProfScope ps(this, ProfPhase::MQA_ATTN);
      LaunchMqaAttention(d_q_, kv_k_[l.attn_idx], kv_v_[l.attn_idx], topk_ptr, d_buf_a_, d_mqa_splitk_,
                         n_tokens, pos_start, n_kv, cfg_.indexer_top_k,
                         cfg_.n_head, cfg_.head_dim, stream_, fork,
                         d_page_table_, kv_pool_tokens_);
    }
  }
  {
    ProfScope ps(this, ProfPhase::MQA_PROJ);
    RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens);
  }
}

void NemoEngine::DumpRouteCounts() {
  if (!d_route_counts_ || split_route_save_path_.empty()) return;
  const size_t n_entries = 40ULL * cfg_.n_expert;
  std::vector<uint32_t> counts(n_entries, 0);
  (void)hipSetDevice(dev_dense_);
  (void)hipStreamSynchronize(stream_);
  if (hipMemcpy(counts.data(), d_route_counts_, n_entries * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess) {
    return;
  }
  std::ofstream ofs(split_route_save_path_, std::ios::binary | std::ios::trunc);
  if (ofs) {
    ofs.write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(n_entries * sizeof(uint32_t)));
    ofs.close();
  }
  uint64_t total = 0, top133 = 0, top200 = 0;
  for (int m = 0; m < 40; ++m) {
    std::vector<uint32_t> row(counts.begin() + m * cfg_.n_expert, counts.begin() + (m + 1) * cfg_.n_expert);
    std::sort(row.begin(), row.end(), std::greater<uint32_t>());
    for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
      total += row[e];
      if (e < 133) top133 += row[e];
      if (e < 200) top200 += row[e];
    }
  }
  std::fprintf(stderr,
               "[SPLIT_ROUTES] Saved %s (%llu total expert activations; top-133=%.1f%%, top-200=%.1f%% coverage)\n",
               split_route_save_path_.c_str(), static_cast<unsigned long long>(total),
               total ? (100.0 * static_cast<double>(top133) / static_cast<double>(total)) : 0.0,
               total ? (100.0 * static_cast<double>(top200) / static_cast<double>(total)) : 0.0);
}

void NemoEngine::FreeHotExpertCache() {
  for (auto& l : layers_) {
    l.hot_up_exps = PlanarMxfp4{};
    l.hot_down_exps = PlanarMxfp4{};
    l.d_hot_map = nullptr;
    l.hot_count = 0;
  }
  if (!hot_allocs_.empty() || hot_pool_ != nullptr) {
    (void)hipSetDevice(dev_dense_);
    if (hot_pool_ != nullptr) {
      for (void* p : hot_allocs_) {
        if (p) (void)hipFreeAsync(p, stream_);
      }
      (void)hipStreamSynchronize(stream_);
      (void)hipMemPoolTrimTo(hot_pool_, 0);
      (void)hipMemPoolDestroy(hot_pool_);
      hot_pool_ = nullptr;
    } else {
      for (void* p : hot_allocs_) {
        if (p) (void)hipFree(p);
      }
    }
    hot_allocs_.clear();
    hipMemPool_t def_pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&def_pool, dev_dense_) == hipSuccess && def_pool != nullptr) {
      (void)hipMemPoolTrimTo(def_pool, 0);
    }
  }
  hot_cache_bytes_ = 0;
  hot_experts_per_layer_ = 0;
}

SplitVramInfo NemoEngine::GetSplitVramInfo() const {
  SplitVramInfo info{};
  info.hot_bytes = hot_cache_bytes_;
  info.hot_experts_per_layer = hot_experts_per_layer_;
  info.target_gb = split_hot_experts_gb_;
  info.split_enabled = split_r9700_;
  size_t free_b = 0, total_b = 0;
  (void)hipSetDevice(split_r9700_ ? dev_dense_ : opts_.device_id);
  if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
    info.vram_free = free_b;
    info.vram_total = total_b;
  }
  return info;
}

bool NemoEngine::BuildHotExpertCache(std::string* err) {
  FreeHotExpertCache();
  if (!split_r9700_ || split_hot_experts_gb_ <= 0.0) return true;

  std::vector<uint32_t> moe_layers;
  size_t per_exp_bytes = 0;
  for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
    const auto& l = layers_[il];
    if (!l.is_draft && l.has_moe && l.ffn_up_exps.pmx.w != nullptr && l.ffn_down_exps.pmx.w != nullptr) {
      if (per_exp_bytes == 0) {
        const size_t up_w  = 4096ULL * static_cast<size_t>(l.ffn_up_exps.pmx.stride);
        const size_t up_sc = (4096ULL / 32ULL) * (static_cast<size_t>(cfg_.moe_latent_size) / 32ULL) * 32ULL;
        const size_t dn_w  = static_cast<size_t>(cfg_.moe_latent_size) * static_cast<size_t>(l.ffn_down_exps.pmx.stride);
        const size_t dn_sc = (static_cast<size_t>(cfg_.moe_latent_size) / 32ULL) * (4096ULL / 32ULL) * 32ULL;
        per_exp_bytes = up_w + up_sc + dn_w + dn_sc;
      }
      moe_layers.push_back(il);
    }
  }
  const int n_trunk_moe = static_cast<int>(moe_layers.size());
  if (n_trunk_moe == 0 || per_exp_bytes == 0) return true;

  (void)hipSetDevice(dev_dense_);
  size_t free_b = 0, total_b = 0;
  if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
    if (err) *err = "hipMemGetInfo failed in BuildHotExpertCache";
    return false;
  }
  const size_t safety_b = 1024ULL * 1024ULL * 1024ULL;
  const size_t req_b = static_cast<size_t>(split_hot_experts_gb_ * 1024.0 * 1024.0 * 1024.0);
  const size_t avail_b = (free_b > safety_b) ? (free_b - safety_b) : 0;
  const size_t budget_b = std::min(req_b, avail_b);
  const size_t per_k_all_layers = per_exp_bytes * static_cast<size_t>(n_trunk_moe);
  const int K = std::min<int>(static_cast<int>(cfg_.n_expert), static_cast<int>(budget_b / per_k_all_layers));
  if (K <= 0) {
    std::fprintf(stderr,
                 "[SPLIT_HOT] Skipping hot-expert cache: requested=%.2f GiB, free=%.2f GiB\n",
                 split_hot_experts_gb_, static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    return true;
  }

  // Load real per-layer routing counts (supports both 40*512 indexed by il and legacy 36*512 indexed by il-4).
  std::vector<uint32_t> route_stats;
  int route_stats_layers = 0;
  if (!split_route_file_path_.empty()) {
    std::ifstream ifs(split_route_file_path_, std::ios::binary | std::ios::ate);
    if (ifs) {
      auto sz = static_cast<size_t>(ifs.tellg());
      ifs.seekg(0, std::ios::beg);
      if (sz == 40ULL * cfg_.n_expert * sizeof(uint32_t)) {
        route_stats.resize(40ULL * cfg_.n_expert, 0);
        ifs.read(reinterpret_cast<char*>(route_stats.data()), static_cast<std::streamsize>(sz));
        route_stats_layers = 40;
      } else if (sz == 36ULL * cfg_.n_expert * sizeof(uint32_t)) {
        route_stats.resize(36ULL * cfg_.n_expert, 0);
        ifs.read(reinterpret_cast<char*>(route_stats.data()), static_cast<std::streamsize>(sz));
        route_stats_layers = 36;
      }
    }
    if (route_stats_layers == 0) {
      std::fprintf(stderr, "[SPLIT_HOT] %s: not readable or not 36 or 40 x %u counts; the router bias picks the hot experts instead\n",
                   split_route_file_path_.c_str(), cfg_.n_expert);
    }
  }

  // Compute blended per-layer expert scores: normalized route frequency + router-bias prior (fixes tie-breaking!).
  std::vector<std::vector<double>> layer_scores(n_trunk_moe, std::vector<double>(cfg_.n_expert, 0.0));
  std::vector<std::vector<int>> layer_orders(n_trunk_moe, std::vector<int>(cfg_.n_expert, 0));
  for (int mi = 0; mi < n_trunk_moe; ++mi) {
    const uint32_t il = moe_layers[mi];
    const auto& l = layers_[il];
    std::vector<float> bias(cfg_.n_expert, 0.0f);
    if (l.ffn_exp_probs_b.ptr != nullptr) {
      (void)hipMemcpy(bias.data(), l.ffn_exp_probs_b.ptr, cfg_.n_expert * sizeof(float), hipMemcpyDeviceToHost);
    }
    const uint32_t* cnts = nullptr;
    if (route_stats_layers == 40 && il < 40) {
      cnts = route_stats.data() + static_cast<size_t>(il) * cfg_.n_expert;
    } else if (route_stats_layers == 36 && il >= 4 && il < 40) {
      cnts = route_stats.data() + static_cast<size_t>(il - 4) * cfg_.n_expert;
    }
    uint64_t lsum = 0;
    if (cnts) {
      for (uint32_t e = 0; e < cfg_.n_expert; ++e) lsum += cnts[e];
    }
    for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
      double sig_b = 1.0 / (1.0 + std::exp(-static_cast<double>(bias[e])));
      double freq = (cnts && lsum > 0) ? (static_cast<double>(cnts[e]) / static_cast<double>(lsum)) : 0.0;
      layer_scores[mi][e] = (lsum > 0) ? (freq + 1e-3 * sig_b) : sig_b;
      layer_orders[mi][e] = static_cast<int>(e);
    }
    std::stable_sort(layer_orders[mi].begin(), layer_orders[mi].end(), [&](int a, int b) {
      return layer_scores[mi][a] > layer_scores[mi][b];
    });
  }


  const auto& ref_l = layers_[moe_layers[0]];
  const size_t up_w_e  = 4096ULL * static_cast<size_t>(ref_l.ffn_up_exps.pmx.stride);
  const size_t up_sc_e = (4096ULL / 32ULL) * (static_cast<size_t>(cfg_.moe_latent_size) / 32ULL) * 32ULL;
  const size_t dn_w_e  = static_cast<size_t>(cfg_.moe_latent_size) * static_cast<size_t>(ref_l.ffn_down_exps.pmx.stride);
  const size_t dn_sc_e = (static_cast<size_t>(cfg_.moe_latent_size) / 32ULL) * (4096ULL / 32ULL) * 32ULL;

  uint8_t* st_up_w  = nullptr;
  uint8_t* st_up_sc = nullptr;
  uint8_t* st_dn_w  = nullptr;
  uint8_t* st_dn_sc = nullptr;
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&st_up_w),  static_cast<size_t>(K) * up_w_e,  hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&st_up_sc), static_cast<size_t>(K) * up_sc_e, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&st_dn_w),  static_cast<size_t>(K) * dn_w_e,  hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&st_dn_sc), static_cast<size_t>(K) * dn_sc_e, hipHostMallocDefault));

  // A memory pool of its own for the hot experts: freeing them gives the memory back to the driver at once.
  (void)hipSetDevice(dev_dense_);
  hipMemPoolProps pool_props{};
  pool_props.allocType = hipMemAllocationTypePinned;
  pool_props.handleTypes = hipMemHandleTypeNone;
  pool_props.location.type = hipMemLocationTypeDevice;
  pool_props.location.id = dev_dense_;
  if (hipMemPoolCreate(&hot_pool_, &pool_props) == hipSuccess && hot_pool_ != nullptr) {
    uint64_t zero_thresh = 0;
    (void)hipMemPoolSetAttribute(hot_pool_, hipMemPoolAttrReleaseThreshold, &zero_thresh);
  } else {
    hot_pool_ = nullptr;
  }

  auto alloc_hot = [&](size_t bytes) -> void* {
    void* p = nullptr;
    hipError_t rc = hot_pool_
        ? hipMallocFromPoolAsync(&p, bytes, hot_pool_, stream_)
        : hipMalloc(&p, bytes);
    if (rc != hipSuccess || !p) return nullptr;
    hot_allocs_.push_back(p);
    return p;
  };

  auto t0 = std::chrono::steady_clock::now();
  uint64_t cov_num = 0, cov_den = 0;
  for (int mi = 0; mi < n_trunk_moe; ++mi) {
    const uint32_t il = moe_layers[mi];
    auto& l = layers_[il];
    const int kl = K;
    const auto& order = layer_orders[mi];

    if (route_stats_layers > 0) {
      const uint32_t* cnts = (route_stats_layers == 40 && il < 40)
          ? (route_stats.data() + static_cast<size_t>(il) * cfg_.n_expert)
          : ((il >= 4 && il < 40) ? (route_stats.data() + static_cast<size_t>(il - 4) * cfg_.n_expert) : nullptr);
      if (cnts) {
        for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
          cov_den += cnts[order[e]];
          if (static_cast<int>(e) < kl) cov_num += cnts[order[e]];
        }
      }
    }

    std::vector<int16_t> h_map(cfg_.n_expert, static_cast<int16_t>(-1));
    for (int c = 0; c < kl; ++c) h_map[order[c]] = static_cast<int16_t>(c);

    (void)hipSetDevice(dev_expert_);
    for (int c = 0; c < kl; ++c) {
      const size_t e = static_cast<size_t>(order[c]);
      (void)hipMemcpyAsync(st_up_w  + static_cast<size_t>(c) * up_w_e,  l.ffn_up_exps.pmx.w    + e * up_w_e,  up_w_e,  hipMemcpyDeviceToHost, expert_stream_);
      (void)hipMemcpyAsync(st_up_sc + static_cast<size_t>(c) * up_sc_e, l.ffn_up_exps.pmx.sc   + e * up_sc_e, up_sc_e, hipMemcpyDeviceToHost, expert_stream_);
      (void)hipMemcpyAsync(st_dn_w  + static_cast<size_t>(c) * dn_w_e,  l.ffn_down_exps.pmx.w  + e * dn_w_e,  dn_w_e,  hipMemcpyDeviceToHost, expert_stream_);
      (void)hipMemcpyAsync(st_dn_sc + static_cast<size_t>(c) * dn_sc_e, l.ffn_down_exps.pmx.sc + e * dn_sc_e, dn_sc_e, hipMemcpyDeviceToHost, expert_stream_);
    }
    (void)hipStreamSynchronize(expert_stream_);

    (void)hipSetDevice(dev_dense_);
    void* d_uw  = alloc_hot(static_cast<size_t>(kl) * up_w_e);
    void* d_usc = alloc_hot(static_cast<size_t>(kl) * up_sc_e);
    void* d_dw  = alloc_hot(static_cast<size_t>(kl) * dn_w_e);
    void* d_dsc = alloc_hot(static_cast<size_t>(kl) * dn_sc_e);
    auto* d_hm  = static_cast<int16_t*>(alloc_hot(cfg_.n_expert * sizeof(int16_t)));
    if (hot_pool_) (void)hipStreamSynchronize(stream_);
    if (!d_uw || !d_usc || !d_dw || !d_dsc || !d_hm) {
      (void)hipHostFree(st_up_w); (void)hipHostFree(st_up_sc);
      (void)hipHostFree(st_dn_w); (void)hipHostFree(st_dn_sc);
      FreeHotExpertCache();
      if (err) *err = "OOM allocating R9700 hot-expert cache at layer " + std::to_string(il);
      return false;
    }
    if (hipMemcpy(d_uw,  st_up_w,  static_cast<size_t>(kl) * up_w_e,  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_usc, st_up_sc, static_cast<size_t>(kl) * up_sc_e, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_dw,  st_dn_w,  static_cast<size_t>(kl) * dn_w_e,  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_dsc, st_dn_sc, static_cast<size_t>(kl) * dn_sc_e, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_hm,  h_map.data(), cfg_.n_expert * sizeof(int16_t), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipHostFree(st_up_w); (void)hipHostFree(st_up_sc);
      (void)hipHostFree(st_dn_w); (void)hipHostFree(st_dn_sc);
      FreeHotExpertCache();
      if (err) *err = "hipMemcpy failed uploading R9700 hot-expert cache";
      return false;
    }
    l.hot_up_exps   = PlanarMxfp4{static_cast<uint8_t*>(d_uw), static_cast<uint8_t*>(d_usc), l.ffn_up_exps.pmx.stride};
    l.hot_down_exps = PlanarMxfp4{static_cast<uint8_t*>(d_dw), static_cast<uint8_t*>(d_dsc), l.ffn_down_exps.pmx.stride, l.ffn_down_exps.pmx.col};
    l.d_hot_map     = d_hm;
    l.hot_count     = kl;
    hot_cache_bytes_ += static_cast<size_t>(kl) * per_exp_bytes + cfg_.n_expert * sizeof(int16_t);
  }

  (void)hipHostFree(st_up_w);
  (void)hipHostFree(st_up_sc);
  (void)hipHostFree(st_dn_w);
  (void)hipHostFree(st_dn_sc);
  hot_experts_per_layer_ = K;

  double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  size_t free_after = 0, total_after = 0;
  (void)hipMemGetInfo(&free_after, &total_after);
  std::fprintf(stderr,
               "[SPLIT_HOT] Cached %d/%u hot experts/layer (across %d layers) = %.2f GiB (req=%.2f GiB, source=%s%s, free_after=%.2f GiB, %.2fs)\n",
               K, cfg_.n_expert, n_trunk_moe,
               static_cast<double>(hot_cache_bytes_) / (1024.0 * 1024.0 * 1024.0),
               split_hot_experts_gb_,
               (route_stats_layers > 0) ? split_route_file_path_.c_str() : "router_bias",
               (route_stats_layers > 0 && cov_den > 0)
                   ? (std::string(", route_cov=") + std::to_string(static_cast<int>(1000.0 * cov_num / cov_den) / 10.0) + "%").c_str()
                   : "",
               static_cast<double>(free_after) / (1024.0 * 1024.0 * 1024.0),
               elapsed_s);
  return true;
}

void NemoEngine::DumpSplitProf() {
  if (split_prof_host_ && split_prof_count_ > 0) {
    const uint32_t cnt = std::min<uint32_t>(split_prof_count_, kSplitProfCap);
    struct Acc {
      uint64_t n{0};
      double r2i{0}, dense{0}, r_idle{0}, i2r{0}, i_idle{0}, i_moe{0};
      double r_exps{0}, i_exps{0};
    };
    Acc by_nt[kTreeMaxRows + 1]{};
    for (uint32_t idx = 0; idx < cnt; ++idx) {
      const auto& r = split_prof_host_[idx];
      if (r.n_tokens < 1 || r.n_tokens > kTreeMaxRows) continue;
      if (r.r_send_end < r.r_send_beg || r.r_wait_beg < r.r_send_end ||
          r.r_wait_end < r.r_wait_beg || r.r_recv_end < r.r_wait_end) continue;
      auto& a = by_nt[r.n_tokens];
      a.n++;
      a.r2i    += static_cast<double>(r.r_send_end - r.r_send_beg) * 0.01;  // 100 MHz -> us
      a.dense  += static_cast<double>(r.r_wait_beg - r.r_send_end) * 0.01;
      a.r_idle += static_cast<double>(r.r_wait_end - r.r_wait_beg) * 0.01;
      a.i2r    += static_cast<double>(r.r_recv_end - r.r_wait_end) * 0.01;
      a.r_exps += static_cast<double>(r.r9700_exps);
      a.i_exps += static_cast<double>(r.igpu_exps);
      if (r.i_wait_end >= r.i_wait_beg && r.i_sig_end >= r.i_wait_end) {
        a.i_idle += static_cast<double>(r.i_wait_end - r.i_wait_beg) * 0.01;
        a.i_moe  += static_cast<double>(r.i_sig_end - r.i_wait_end) * 0.01;
      }
    }
    std::fprintf(stderr, "[SPLIT_PROF] Hardware RTC (100 MHz wall_clock64) per-layer breakdown (%u records):\n", cnt);
    std::fprintf(stderr, "[SPLIT_PROF]  nt | samples | R2I_us | R9700_work | R9700_idle | I2R_us | iGPU_idle | iGPU_MoE | r_exp | i_exp | 28L_R9700_idle_ms | 28L_iGPU_MoE_ms\n");
    for (int nt = 1; nt <= kTreeMaxRows; ++nt) {
      const auto& a = by_nt[nt];
      if (a.n == 0) continue;
      const double d = static_cast<double>(a.n);
      std::fprintf(stderr,
                   "[SPLIT_PROF]  %2d | %7llu | %6.1f | %10.1f | %10.1f | %6.1f | %9.1f | %8.1f | %5.1f | %5.1f | %17.2f | %15.2f\n",
                   nt, static_cast<unsigned long long>(a.n),
                   a.r2i / d, a.dense / d, a.r_idle / d, a.i2r / d,
                   a.i_idle / d, a.i_moe / d,
                   a.r_exps / d, a.i_exps / d,
                   (a.r_idle / d) * 28.0 / 1000.0,
                   (a.i_moe / d) * 28.0 / 1000.0);
    }
  }
  if (pf_prof_layers_ > 0) {
    const double d = static_cast<double>(pf_prof_layers_);
    std::fprintf(stderr,
                 "[SPLIT_PROF_PF] %llu MoE prefill layers: avg D2H=%.2f ms, avg iGPU+H2D=%.2f ms, total_D2H=%.1f ms, total_iGPU+H2D=%.1f ms\n",
                 static_cast<unsigned long long>(pf_prof_layers_),
                 pf_prof_d2h_ms_ / d, pf_prof_igpu_ms_ / d,
                 pf_prof_d2h_ms_, pf_prof_igpu_ms_);
  }
}

uint64_t NemoEngine::SplitMoeEnqueueSend(uint32_t il, const DevLayer& l, const float* routed,
                                         const BlockQ8_1* routed_q8,
                                         const PlanarActQ8* routed_pq8,
                                         int n_tokens, bool use_hot, hipStream_t s) {
  RunLinearOn(s, blas_, d_x_q8_moe_, d_x_pq8_moe_, nullptr, nullptr,
              l.ffn_gate_inp, routed, routed_q8, routed_pq8, d_router_logits_, n_tokens);
  LaunchMoeRouteTopK(d_router_logits_,
                     static_cast<const float*>(l.ffn_exp_probs_b.ptr),
                     cfg_.router_bias_on_logits, cfg_.expert_weights_scale, cfg_.expert_weights_norm,
                     d_exp_ids_, d_exp_w_,
                     n_tokens, cfg_.n_expert, cfg_.n_expert_used, s);
  if (d_route_counts_ && !l.is_draft && il < 40) {
    LaunchRecordRouteCounts(d_exp_ids_, d_route_counts_ + static_cast<size_t>(il) * cfg_.n_expert,
                            n_tokens * cfg_.n_expert_used, s);
  }
  RunLinearOn(s, blas_, d_x_q8_moe_, d_x_pq8_moe_, nullptr, nullptr,
              l.ffn_latent_down, routed, routed_q8, routed_pq8, d_lat_, n_tokens);
  LaunchQuantizePlanarQ8(d_lat_, d_x_pq8_moe_, n_tokens, cfg_.moe_latent_size, s);
  const uint64_t seq = ++split_seq_;
  SplitProfRec* prof_d = nullptr;
  if (split_prof_ && seq >= 1 && seq <= static_cast<uint64_t>(kSplitProfCap)) {
    const uint32_t pidx = static_cast<uint32_t>(seq - 1);
    split_prof_host_[pidx].n_tokens = static_cast<uint32_t>(n_tokens);
    split_prof_host_[pidx].layer_id = il;
    split_prof_host_[pidx].r9700_exps = 0;
    split_prof_host_[pidx].igpu_exps = 0;
    split_prof_count_ = pidx + 1;
    prof_d = split_prof_dense_ + pidx;
  }
  const int32_t* ids_to_send = d_exp_ids_;
  if (use_hot && l.hot_count > 0 && l.d_hot_map != nullptr) {
    // Hardware-fitted RTC curve: R9700 dense window scales with n_tokens + MQA/DSA sparse context!
    static constexpr float kDenseUs[9] = {0.0f, 245.0f, 255.0f, 270.0f, 285.0f, 310.0f, 340.0f, 370.0f, 400.0f};
    const int nt_c = std::max(1, std::min(8, n_tokens));
    float t_dense = kDenseUs[nt_c];
    if (!l.is_recr) t_dense += 20.0f + (pos_ > 2048 ? 55.0f : 0.0f);
    LaunchSplitPartitionRoutes(d_exp_ids_, l.d_hot_map, r9700_moe_sc_,
                               d_pair_on_r9700_, d_igpu_exp_ids_,
                               n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                               split_dynamic_lb_, split_exact_reduce_,
                               std::max(0.0f, t_dense - lb_dense_sub_us_), 6.9f, lb_igpu_exp_us_, 12.0f,
                               prof_d, s);
    ids_to_send = d_igpu_exp_ids_;
  }
  SplitMoeSlot* slot_d = split_slots_dense_ + (seq & (kSplitRingSlots - 1));
  LaunchSplitSendMoeInput(d_x_pq8_moe_, ids_to_send, d_exp_w_,
                          slot_d, split_flags_dense_ + 0, seq,
                          n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size,
                          prof_d, s);
  return seq;
}

void NemoEngine::SplitMoeDispatchIgpu(const DevLayer& l, int n_tokens, uint64_t seq, bool use_hot) {
  (void)hipSetDevice(dev_expert_);
  SplitProfRec* prof_e = (split_prof_ && seq >= 1 && seq <= static_cast<uint64_t>(kSplitProfCap))
                             ? (split_prof_expert_ + (seq - 1))
                             : nullptr;
  SplitMoeSlot* slot_e = split_slots_expert_ + (seq & (kSplitRingSlots - 1));
  LaunchSplitWaitFlag(split_flags_expert_ + 0, seq, prof_e, expert_stream_,
                      split_flags_expert_ + kSplitErrFlagIdx);
  PlanarActQ8 lat_pq8_e{const_cast<int8_t*>(slot_e->lat_i8), const_cast<float*>(slot_e->lat_sc)};
  const bool use_dedup = (n_tokens >= 2 && cfg_.n_expert <= 512 && n_tokens * cfg_.n_expert_used <= 80);
  if (use_dedup) {
    PlanarActQ8 h_pq8;
    h_pq8.i8 = reinterpret_cast<int8_t*>(d_expert_moe_h_);
    h_pq8.sc = d_expert_moe_h_ + (static_cast<size_t>(n_tokens) * cfg_.n_expert_used * 4096 + 3) / 4;
    LaunchMoeDecodeDedupRoutes(slot_e->exp_ids, moe_sc_, n_tokens, cfg_.n_expert_used, cfg_.n_expert, expert_stream_);
    LaunchMoePlanarUpActGrouped(lat_pq8_e, l.ffn_up_exps.pmx, moe_sc_, h_pq8,
                                n_tokens, cfg_.n_expert_used, 4096, cfg_.moe_latent_size,
                                cfg_.relu_clamp, expert_stream_);
    if (use_hot && l.hot_count > 0) {
      if (split_exact_reduce_) {
        // Write to fast local LPDDR5X first, then 0-ULP left-prefix FMA reduce + contiguous post-prefix pack!
        LaunchMoePlanarDownGroupedPairOut(h_pq8, l.ffn_down_exps.pmx, moe_sc_,
                                          moe_sc_.sorted_lat_out,
                                          n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, expert_stream_);
        LaunchSplitIgpuExactPrefixPack(moe_sc_.sorted_lat_out, slot_e->exp_ids, slot_e->exp_w,
                                       slot_e, n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
      } else {
        LaunchMoePlanarDownGroupedPairOut(h_pq8, l.ffn_down_exps.pmx, moe_sc_,
                                          moe_sc_.sorted_lat_out,
                                          n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, expert_stream_);
        LaunchMoeReduceSlotsMasked(moe_sc_.sorted_lat_out, slot_e->exp_w,
                                   slot_e->exp_ids, nullptr, slot_e->lat_out,
                                   n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
      }
    } else {
      LaunchMoePlanarDownGroupedReduce(h_pq8, l.ffn_down_exps.pmx, moe_sc_,
                                       slot_e->exp_w, slot_e->lat_out,
                                       n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, expert_stream_);
    }
  } else {
    LaunchMoePlanarUpAct(lat_pq8_e, l.ffn_up_exps.pmx,
                         slot_e->exp_ids, d_expert_moe_h_,
                         n_tokens, cfg_.n_expert_used, 4096, cfg_.moe_latent_size,
                         cfg_.relu_clamp, expert_stream_);
    LaunchQuantizePlanarQ8(d_expert_moe_h_, d_expert_pq8_, n_tokens * cfg_.n_expert_used, 4096, expert_stream_);
    LaunchMoePlanarDownReduce(d_expert_pq8_, l.ffn_down_exps.pmx,
                              slot_e->exp_ids, slot_e->exp_w, slot_e->lat_out,
                              n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, expert_stream_, moe_sc_.sorted_lat_out);
  }
  LaunchSplitSignalFlag(split_flags_expert_ + 8, seq, prof_e, expert_stream_);
  (void)hipSetDevice(dev_dense_);
}

void NemoEngine::SplitMoeEnqueueFinish(const DevLayer& l, float* out_moe,
                                       int n_tokens, uint64_t seq, bool use_hot, hipStream_t s) {
  SplitProfRec* prof_d = (split_prof_ && seq >= 1 && seq <= static_cast<uint64_t>(kSplitProfCap))
                             ? (split_prof_dense_ + (seq - 1))
                             : nullptr;
  const SplitMoeSlot* slot_d = split_slots_dense_ + (seq & (kSplitRingSlots - 1));
  if (use_hot && l.hot_count > 0 && l.hot_up_exps.w != nullptr && l.hot_down_exps.w != nullptr) {
    // Execute R9700-assigned cached hot experts in parallel with iGPU's cold experts!
    PlanarActQ8 rh_pq8;
    rh_pq8.i8 = reinterpret_cast<int8_t*>(d_r9700_moe_h_);
    rh_pq8.sc = d_r9700_moe_h_ + (static_cast<size_t>(n_tokens) * cfg_.n_expert_used * 4096 + 3) / 4;
    LaunchMoePlanarUpActGrouped(d_x_pq8_moe_, l.hot_up_exps, r9700_moe_sc_, rh_pq8,
                                n_tokens, cfg_.n_expert_used, 4096, cfg_.moe_latent_size,
                                cfg_.relu_clamp, s);
    LaunchMoePlanarDownGroupedPairOut(rh_pq8, l.hot_down_exps, r9700_moe_sc_,
                                      r9700_moe_sc_.sorted_lat_out,
                                      n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, s);
    if (split_exact_reduce_) {
      // 0-ULP bit-exact 0..k_used-1 summation order across both GPUs!
      LaunchSplitWaitRecvExactReduce(slot_d, r9700_moe_sc_.sorted_lat_out,
                                     d_pair_on_r9700_, d_exp_w_,
                                     d_lat_, split_flags_dense_ + 8, seq,
                                     n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size,
                                     prof_d, s, split_flags_dense_ + kSplitErrFlagIdx);
    } else {
      LaunchMoeReduceSlotsMasked(r9700_moe_sc_.sorted_lat_out, d_exp_w_,
                                 nullptr, d_pair_on_r9700_, d_lat_,
                                 n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, s);
      LaunchSplitWaitRecvAddF32(slot_d, d_lat_, split_flags_dense_ + 8, seq,
                                n_tokens * cfg_.moe_latent_size, prof_d, s,
                                split_flags_dense_ + kSplitErrFlagIdx);
    }
  } else {
    LaunchSplitWaitRecvF32(slot_d, d_lat_, split_flags_dense_ + 8, seq,
                           n_tokens * cfg_.moe_latent_size, prof_d, s,
                           split_flags_dense_ + kSplitErrFlagIdx);
  }
  LaunchRmsNorm(d_lat_, static_cast<const float*>(l.ffn_routed_norm.ptr),
                d_moe_norm_, n_tokens, cfg_.moe_latent_size, cfg_.rms_eps, s);
  RunLinearOn(s, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_,
              l.ffn_latent_up, d_moe_norm_, nullptr, nullptr, out_moe, n_tokens);
}

// Scratch of the card for reading prompts, in a list of its own: all of it or nothing.
bool NemoEngine::AllocPfCard(size_t batch) {
  const size_t all = batch * cfg_.n_expert_used;
  pf_card_slots_ = static_cast<int>(static_cast<double>(all) * pf_card_share_) + 1;
  const size_t sl = static_cast<size_t>(pf_card_slots_), tl = sl / 128 + 513;
  bool ok = true;
  pf_card_bytes_ = 0;
  auto get = [&](size_t bytes) -> void* {
    void* q = ok ? AllocTracked(pf_card_allocs_, bytes) : nullptr;
    ok = ok && q != nullptr;
    pf_card_bytes_ += bytes;
    return q;
  };
  auto i32 = [&](size_t n) { return static_cast<int32_t*>(get(n * sizeof(int32_t))); };
  auto& c = pf_card_sc_;
  c.exp_cnt = i32(512); c.exp_off = i32(512); c.exp_cur = i32(512); c.total_tiles = i32(1);
  c.tile_exp = i32(tl); c.tile_off = i32(tl); c.tile_cnt = i32(tl);
  c.unsort_pos = i32(all); c.sorted_tok = i32(sl);
  c.sorted_lat_bf16 = static_cast<uint16_t*>(get(sl * 768 * sizeof(uint16_t)));
  c.sorted_h_bf16   = static_cast<uint16_t*>(get(sl * 4096 * sizeof(uint16_t)));
  c.sorted_lat_out  = static_cast<float*>(get(sl * 768 * sizeof(float)));
  d_pf_card_of_ = static_cast<int16_t*>(get(512 * sizeof(int16_t)));
  d_pf_ids_igpu_ = i32(all); d_pf_ids_card_ = i32(all);
  d_pf_card_lat_ = static_cast<float*>(get(batch * 768 * sizeof(float)));
  ok = ok && hipEventCreateWithFlags(&ev_pf_card_ready_, hipEventDisableTiming) == hipSuccess;
  if (!ok) FreePfCard();
  return ok;
}

void NemoEngine::FreePfCard() {
  for (void* q : pf_card_allocs_) (void)hipFree(q);
  pf_card_allocs_.clear();
  if (ev_pf_card_ready_) { (void)hipEventDestroy(ev_pf_card_ready_); ev_pf_card_ready_ = nullptr; }
  pf_card_sc_ = MoeGroupedScratch{};
  d_pf_card_of_ = nullptr; d_pf_ids_igpu_ = d_pf_ids_card_ = nullptr; d_pf_card_lat_ = nullptr;
  pf_card_now_ = false; pf_card_slots_ = 0;
}

void NemoEngine::SplitPrefillEnqueueBegin(uint32_t il, const DevLayer& l, const float* routed,
                                          const BlockQ8_1* routed_q8, const PlanarActQ8* routed_pq8, int n_tokens) {
  const bool r2i_bf16 = split_pf_bf16_ && opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr;
  const bool i2r_bf16 = split_pf_i2r_bf16_ && opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr;
  pf_card_now_ = pf_card_share_ > 0.0f && r2i_bf16 && !l.is_draft && l.hot_count > 0 && l.d_hot_map != nullptr &&
                 l.hot_up_exps.w != nullptr && l.hot_down_exps.col;
  const size_t pairs = static_cast<size_t>(n_tokens) * cfg_.n_expert_used;
  const size_t lat_n = static_cast<size_t>(n_tokens) * cfg_.moe_latent_size;

  // Card: router and latent projection on stream_. The sequence number goes into d_pf_seq_ first, so that the copy stream can
  // release the flag on the same DMA queue as the data (PCIe keeps posted writes in order).
  const uint64_t pseq = ++split_seq_;
  LaunchSplitSignalFlag(d_pf_seq_, pseq, nullptr, stream_);
  RunLinearOn(stream_, blas_, d_x_q8_moe_, d_x_pq8_moe_, d_bf16_w_, d_bf16_x_,
              l.ffn_gate_inp, routed, routed_q8, routed_pq8, d_router_logits_, n_tokens);
  LaunchMoeRouteTopK(d_router_logits_,
                     static_cast<const float*>(l.ffn_exp_probs_b.ptr),
                     cfg_.router_bias_on_logits, cfg_.expert_weights_scale, cfg_.expert_weights_norm,
                     d_exp_ids_, d_exp_w_,
                     n_tokens, cfg_.n_expert, cfg_.n_expert_used, stream_);
  if (d_route_counts_ && !l.is_draft && il < 40) {
    LaunchRecordRouteCounts(d_exp_ids_, d_route_counts_ + static_cast<size_t>(il) * cfg_.n_expert,
                            static_cast<int>(pairs), stream_);
  }
  RunLinearOn(stream_, blas_, d_x_q8_moe_, d_x_pq8_moe_, d_bf16_w_, d_bf16_x_,
              l.ffn_latent_down, routed, routed_q8, routed_pq8, d_lat_, n_tokens);
  if (r2i_bf16) LaunchF32ToBf16(d_lat_, d_split_pf_lat_bf16_, static_cast<int>(lat_n), stream_);
  if (pf_card_now_) {
    const int cap = static_cast<int>(static_cast<double>(pairs) * pf_card_share_);
    pf_card_rows_ = std::min(cap + 1, pf_card_slots_);
    LaunchPfCardSplit(d_exp_ids_, l.d_hot_map, pf_card_sc_, d_pf_card_of_, d_pf_ids_igpu_, d_pf_ids_card_, static_cast<int>(pairs),
                      cfg_.n_expert, cap, stream_);
  }
  (void)hipEventRecord(ev_pf_r2i_ready_, stream_);
  if (pf_card_now_) {  // reads the input before the way back overwrites it
    LaunchPfCardPrepare(d_pf_ids_card_, d_split_pf_lat_bf16_, pf_card_sc_, static_cast<int>(pairs), cfg_.n_expert_used, l.hot_count, pf_card_rows_, stream_);
    (void)hipEventRecord(ev_pf_card_ready_, stream_);
  }

  // Card -> host memory that the iGPU reads directly
  auto& sb = split_pf_buf_;
  (void)hipStreamWaitEvent(r9700_xfer_stream_, ev_pf_r2i_ready_, 0);
  if (r2i_bf16) {
    (void)hipMemcpyAsync(sb.h_lat_bf16, d_split_pf_lat_bf16_, lat_n * sizeof(uint16_t), hipMemcpyDeviceToHost, r9700_xfer_stream_);
  } else {
    (void)hipMemcpyAsync(sb.h_lat_f32, d_lat_, lat_n * sizeof(float), hipMemcpyDeviceToHost, r9700_xfer_stream_);
  }
  (void)hipMemcpyAsync(sb.h_ids, pf_card_now_ ? d_pf_ids_igpu_ : d_exp_ids_, pairs * sizeof(int32_t), hipMemcpyDeviceToHost, r9700_xfer_stream_);
  (void)hipMemcpyAsync(sb.h_w, d_exp_w_, pairs * sizeof(float), hipMemcpyDeviceToHost, r9700_xfer_stream_);
  (void)hipMemcpyAsync(split_flags_host_ + 16, d_pf_seq_, sizeof(uint64_t), hipMemcpyDeviceToHost, r9700_xfer_stream_);
  if (split_prof_) (void)hipEventRecord(ev_pf_d2h_done_, r9700_xfer_stream_);

  // iGPU: experts, straight from and into the mapped host buffer
  (void)hipSetDevice(dev_expert_);
  LaunchSplitWaitFlag(split_flags_expert_ + 16, pseq, nullptr, expert_stream_, split_flags_expert_ + kSplitErrFlagIdx);
  if (opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr) {
    if (r2i_bf16) {
      LaunchMoeGroupedPrepareBf16FromBf16(sb.d_igpu_ids, sb.d_igpu_lat_bf16, moe_sc_,
                                          n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, expert_stream_, pf_card_now_);
    } else {
      LaunchMoeGroupedPrepareBf16(sb.d_igpu_ids, sb.d_igpu_lat_f32, moe_sc_,
                                  n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, expert_stream_);
    }
    LaunchMoeGroupedBf16W1(moe_sc_.sorted_lat_bf16, l.ffn_up_exps.pmx,
                           moe_sc_, moe_sc_.sorted_h_bf16,
                           n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.relu_clamp, expert_stream_);
    LaunchMoeGroupedBf16W2(moe_sc_.sorted_h_bf16, l.ffn_down_exps.pmx,
                           moe_sc_, moe_sc_.sorted_lat_out,
                           n_tokens, cfg_.n_expert_used, cfg_.n_expert, expert_stream_);
    if (i2r_bf16) {
      LaunchMoeGroupedReduceBf16(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, sb.d_igpu_w, sb.d_igpu_lat_bf16,
                                 n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
    } else {
      LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, sb.d_igpu_w, sb.d_igpu_lat_f32,
                             n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
    }
  } else {
    LaunchQuantizePlanarQ8(sb.d_igpu_lat_f32, d_expert_pq8_, n_tokens, cfg_.moe_latent_size, expert_stream_);
    LaunchMoeGroupedPreparePlanar(sb.d_igpu_ids, d_expert_pq8_, moe_sc_,
                                  n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, expert_stream_);
    LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_lat_pq8, l.ffn_up_exps.pmx,
                                    moe_sc_, nullptr, &moe_sc_.sorted_h_pq8,
                                    n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                    4096, cfg_.moe_latent_size, true, cfg_.relu_clamp, expert_stream_);
    LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_h_pq8, l.ffn_down_exps.pmx,
                                    moe_sc_, moe_sc_.sorted_lat_out, nullptr,
                                    n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                    cfg_.moe_latent_size, 4096, false, 0.0f, expert_stream_);
    LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, sb.d_igpu_w, sb.d_igpu_lat_f32,
                           n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
  }
  LaunchSplitSignalFlag(split_flags_expert_ + 24, pseq, nullptr, expert_stream_);
  (void)hipSetDevice(dev_dense_);

  // Host memory -> card, once the iGPU is done
  LaunchSplitWaitFlag(split_flags_dense_ + 24, pseq, nullptr, r9700_xfer_stream_, split_flags_dense_ + kSplitErrFlagIdx);
  if (pf_card_now_) (void)hipStreamWaitEvent(r9700_xfer_stream_, ev_pf_card_ready_, 0);
  if (i2r_bf16) {
    (void)hipMemcpyAsync(d_split_pf_lat_bf16_, sb.h_lat_bf16, lat_n * sizeof(uint16_t), hipMemcpyHostToDevice, r9700_xfer_stream_);
  } else {
    (void)hipMemcpyAsync(d_lat_, sb.h_lat_f32, lat_n * sizeof(float), hipMemcpyHostToDevice, r9700_xfer_stream_);
  }
  (void)hipEventRecord(ev_pf_h2d_done_, r9700_xfer_stream_);
}

void NemoEngine::SplitPrefillFinish(const DevLayer& l, float* out_moe, int n_tokens) {
  const bool i2r_bf16 = split_pf_i2r_bf16_ && opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr;
  const int lat_n = n_tokens * cfg_.moe_latent_size;
  if (pf_card_now_) {  // after attention, before waiting for the iGPU
    LaunchMoeGroupedBf16W1Slots(pf_card_sc_.sorted_lat_bf16, l.hot_up_exps, pf_card_sc_, pf_card_sc_.sorted_h_bf16, pf_card_rows_, l.hot_count, cfg_.relu_clamp, stream_);
    LaunchMoeGroupedBf16W2Slots(pf_card_sc_.sorted_h_bf16, l.hot_down_exps, pf_card_sc_, pf_card_sc_.sorted_lat_out, pf_card_rows_, l.hot_count, stream_);
    LaunchMoeGroupedReduce(pf_card_sc_.sorted_lat_out, pf_card_sc_.unsort_pos, d_exp_w_, d_pf_card_lat_, n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, stream_);
  }
  (void)hipStreamWaitEvent(stream_, ev_pf_h2d_done_, 0);
  if (i2r_bf16) LaunchBf16ToF32(d_split_pf_lat_bf16_, d_lat_, lat_n, stream_);
  if (pf_card_now_) LaunchPfCardAdd(d_lat_, d_pf_card_lat_, lat_n, stream_);
  LaunchRmsNorm(d_lat_, static_cast<const float*>(l.ffn_routed_norm.ptr), d_moe_norm_, n_tokens, cfg_.moe_latent_size, cfg_.rms_eps, stream_);
  RunLinearOn(stream_, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_,
              l.ffn_latent_up, d_moe_norm_, nullptr, nullptr, out_moe, n_tokens);
  if (split_prof_) {
    (void)hipEventSynchronize(ev_pf_h2d_done_);
    float ms_d2h = 0.0f, ms_rest = 0.0f;
    if (hipEventElapsedTime(&ms_d2h, ev_pf_r2i_ready_, ev_pf_d2h_done_) == hipSuccess) pf_prof_d2h_ms_ += static_cast<double>(ms_d2h);
    if (hipEventElapsedTime(&ms_rest, ev_pf_d2h_done_, ev_pf_h2d_done_) == hipSuccess) pf_prof_igpu_ms_ += static_cast<double>(ms_rest);
    pf_prof_layers_++;
  }
}

void NemoEngine::RunRoutedMoe(const DevLayer& l, const float* routed, const BlockQ8_1* routed_q8,
                              const PlanarActQ8* routed_pq8,
                              float* out_moe, int n_tokens, hipStream_t s, bool profile_phases) {
  const uint32_t il = static_cast<uint32_t>(&l - layers_.data());
  if (split_r9700_) {
    if (n_tokens <= kTreeMaxRows) {
      const bool use_hot = (n_tokens >= 2 && l.hot_count > 0);
      const uint64_t seq = SplitMoeEnqueueSend(il, l, routed, routed_q8, routed_pq8, n_tokens, use_hot, s);
      SplitMoeDispatchIgpu(l, n_tokens, seq, use_hot);
      SplitMoeEnqueueFinish(l, out_moe, n_tokens, seq, use_hot, s);
      return;
    }
    if (n_tokens >= 128 && (split_pf_bf16_ || split_pf_i2r_bf16_ || split_pf_overlap_)) {
      SplitPrefillEnqueueBegin(il, l, routed, routed_q8, routed_pq8, n_tokens);
      SplitPrefillFinish(l, out_moe, n_tokens);
      return;
    }
    // Short pieces of a prompt (9 to 127 tokens), and reading without the switches above: one step after the other
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_ROUTER_LATENT) : -1;
      RunLinearOn(s, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_, l.ffn_gate_inp, routed, routed_q8, routed_pq8, d_router_logits_, n_tokens);
      LaunchMoeRouteTopK(d_router_logits_,
                         static_cast<const float*>(l.ffn_exp_probs_b.ptr),
                         cfg_.router_bias_on_logits, cfg_.expert_weights_scale, cfg_.expert_weights_norm,
                         d_exp_ids_, d_exp_w_,
                         n_tokens, cfg_.n_expert, cfg_.n_expert_used, s);
      if (d_route_counts_ && !l.is_draft && il < 40) {
        LaunchRecordRouteCounts(d_exp_ids_, d_route_counts_ + static_cast<size_t>(il) * cfg_.n_expert,
                                n_tokens * cfg_.n_expert_used, s);
      }
      RunLinearOn(s, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_, l.ffn_latent_down, routed, routed_q8, routed_pq8, d_lat_, n_tokens);
      if (profile_phases) ProfEnd(pidx);
    }
    const size_t lat_bytes = static_cast<size_t>(n_tokens) * cfg_.moe_latent_size * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(n_tokens) * cfg_.n_expert_used * sizeof(int32_t);
    const size_t w_bytes   = static_cast<size_t>(n_tokens) * cfg_.n_expert_used * sizeof(float);
    (void)hipMemcpyAsync(h_split_pf_lat_, d_lat_, lat_bytes, hipMemcpyDeviceToHost, s);
    (void)hipMemcpyAsync(h_split_pf_ids_, d_exp_ids_, ids_bytes, hipMemcpyDeviceToHost, s);
    (void)hipMemcpyAsync(h_split_pf_w_,   d_exp_w_,   w_bytes,   hipMemcpyDeviceToHost, s);
    (void)hipStreamSynchronize(s);

    (void)hipSetDevice(dev_expert_);
    (void)hipMemcpyAsync(d_expert_lat_, h_split_pf_lat_, lat_bytes, hipMemcpyHostToDevice, expert_stream_);
    (void)hipMemcpyAsync(d_expert_ids_, h_split_pf_ids_, ids_bytes, hipMemcpyHostToDevice, expert_stream_);
    (void)hipMemcpyAsync(d_expert_w_,   h_split_pf_w_,   w_bytes,   hipMemcpyHostToDevice, expert_stream_);
    if (opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr) {
      LaunchMoeGroupedPrepareBf16(d_expert_ids_, d_expert_lat_, moe_sc_,
                                  n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, expert_stream_);
      LaunchMoeGroupedBf16W1(moe_sc_.sorted_lat_bf16, l.ffn_up_exps.pmx,
                             moe_sc_, moe_sc_.sorted_h_bf16,
                             n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.relu_clamp, expert_stream_);
      LaunchMoeGroupedBf16W2(moe_sc_.sorted_h_bf16, l.ffn_down_exps.pmx,
                             moe_sc_, moe_sc_.sorted_lat_out,
                             n_tokens, cfg_.n_expert_used, cfg_.n_expert, expert_stream_);
      LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, d_expert_w_, d_expert_lat_,
                             n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
    } else {
      LaunchQuantizePlanarQ8(d_expert_lat_, d_expert_pq8_, n_tokens, cfg_.moe_latent_size, expert_stream_);
      LaunchMoeGroupedPreparePlanar(d_expert_ids_, d_expert_pq8_, moe_sc_,
                                    n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, expert_stream_);
      LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_lat_pq8, l.ffn_up_exps.pmx,
                                      moe_sc_, nullptr, &moe_sc_.sorted_h_pq8,
                                      n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                      4096, cfg_.moe_latent_size, true, cfg_.relu_clamp, expert_stream_);
      LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_h_pq8, l.ffn_down_exps.pmx,
                                      moe_sc_, moe_sc_.sorted_lat_out, nullptr,
                                      n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                      cfg_.moe_latent_size, 4096, false, 0.0f, expert_stream_);
      LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, d_expert_w_, d_expert_lat_,
                             n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, expert_stream_);
    }
    (void)hipMemcpyAsync(h_split_pf_lat_, d_expert_lat_, lat_bytes, hipMemcpyDeviceToHost, expert_stream_);
    (void)hipStreamSynchronize(expert_stream_);
    (void)hipSetDevice(dev_dense_);

    (void)hipMemcpyAsync(d_lat_, h_split_pf_lat_, lat_bytes, hipMemcpyHostToDevice, s);
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_ROUTER_LATENT) : -1;
      LaunchRmsNorm(d_lat_, static_cast<const float*>(l.ffn_routed_norm.ptr),
                    d_moe_norm_, n_tokens, cfg_.moe_latent_size, cfg_.rms_eps, s);
      RunLinearOn(s, blas_, d_x_q8_, d_x_pq8_, d_bf16_w_, d_bf16_x_, l.ffn_latent_up, d_moe_norm_, nullptr, nullptr, out_moe, n_tokens);
      if (profile_phases) ProfEnd(pidx);
    }
    return;
  }

  bool is_secondary = (s != stream_);
  hipblasHandle_t blas = is_secondary ? blas_moe_ : blas_;
  BlockQ8_1* q8_sc     = is_secondary ? d_x_q8_moe_ : d_x_q8_;
  PlanarActQ8 pq8_sc   = is_secondary ? d_x_pq8_moe_ : d_x_pq8_;
  uint16_t*  bf16_w    = is_secondary ? d_bf16_w_moe_ : d_bf16_w_;
  uint16_t*  bf16_x    = is_secondary ? d_bf16_x_moe_ : d_bf16_x_;

  {
    int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_ROUTER_LATENT) : -1;
    RunLinearOn(s, blas, q8_sc, pq8_sc, bf16_w, bf16_x, l.ffn_gate_inp, routed, routed_q8, routed_pq8, d_router_logits_, n_tokens);
    LaunchMoeRouteTopK(d_router_logits_,
                       static_cast<const float*>(l.ffn_exp_probs_b.ptr),
                       cfg_.router_bias_on_logits, cfg_.expert_weights_scale, cfg_.expert_weights_norm,
                       d_exp_ids_, d_exp_w_,
                       n_tokens, cfg_.n_expert, cfg_.n_expert_used, s);
    RunLinearOn(s, blas, q8_sc, pq8_sc, bf16_w, bf16_x, l.ffn_latent_down, routed, routed_q8, routed_pq8, d_lat_, n_tokens);
    if (profile_phases) ProfEnd(pidx);
  }

  // 2) Native Planar MXFP4 routed experts in latent=768 -> ff=4096 -> latent=768
  if (n_tokens <= 8) {
    const bool use_dedup = (n_tokens >= 2 && cfg_.n_expert <= 512 && n_tokens * cfg_.n_expert_used <= 80);
    PlanarActQ8 h_pq8;
    h_pq8.i8 = reinterpret_cast<int8_t*>(d_moe_h_);
    h_pq8.sc = d_moe_h_ + (static_cast<size_t>(n_tokens) * cfg_.n_expert_used * 4096 + 3) / 4;
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_UP) : -1;
      LaunchQuantizePlanarQ8(d_lat_, pq8_sc, n_tokens, cfg_.moe_latent_size, s);
      if (use_dedup) {
        LaunchMoeDecodeDedupRoutes(d_exp_ids_, moe_sc_, n_tokens, cfg_.n_expert_used, cfg_.n_expert, s);
        LaunchMoePlanarUpActGrouped(pq8_sc, l.ffn_up_exps.pmx, moe_sc_, h_pq8,
                                    n_tokens, cfg_.n_expert_used, 4096, cfg_.moe_latent_size,
                                    cfg_.relu_clamp, s);
      } else {
        LaunchMoePlanarUpAct(pq8_sc, l.ffn_up_exps.pmx,
                             d_exp_ids_, d_moe_h_,
                             n_tokens, cfg_.n_expert_used, 4096, cfg_.moe_latent_size,
                             cfg_.relu_clamp, s);
      }
      if (profile_phases) ProfEnd(pidx);
    }
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_DOWN) : -1;
      if (use_dedup) {
        LaunchMoePlanarDownGroupedReduce(h_pq8, l.ffn_down_exps.pmx, moe_sc_,
                                         d_exp_w_, d_lat_,
                                         n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, s);
      } else {
        LaunchQuantizePlanarQ8(d_moe_h_, pq8_sc, n_tokens * cfg_.n_expert_used, 4096, s);
        LaunchMoePlanarDownReduce(pq8_sc, l.ffn_down_exps.pmx,
                                  d_exp_ids_, d_exp_w_, d_lat_,
                                  n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, s, moe_sc_.sorted_lat_out);
      }
      if (profile_phases) ProfEnd(pidx);
    }
  } else if (opts_.moe_bf16 && cfg_.moe_latent_size == 768 && moe_sc_.sorted_h_bf16 != nullptr) {
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_UP) : -1;
      LaunchMoeGroupedPrepareBf16(d_exp_ids_, d_lat_, moe_sc_,
                                  n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, s);
      LaunchMoeGroupedBf16W1(moe_sc_.sorted_lat_bf16, l.ffn_up_exps.pmx,
                             moe_sc_, moe_sc_.sorted_h_bf16,
                             n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.relu_clamp, s);
      if (profile_phases) ProfEnd(pidx);
    }
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_DOWN) : -1;
      LaunchMoeGroupedBf16W2(moe_sc_.sorted_h_bf16, l.ffn_down_exps.pmx,
                             moe_sc_, moe_sc_.sorted_lat_out,
                             n_tokens, cfg_.n_expert_used, cfg_.n_expert, s);
      LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, d_exp_w_, d_lat_,
                             n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, s);
      if (profile_phases) ProfEnd(pidx);
    }
  } else {
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_UP) : -1;
      LaunchQuantizePlanarQ8(d_lat_, pq8_sc, n_tokens, cfg_.moe_latent_size, s);
      LaunchMoeGroupedPreparePlanar(d_exp_ids_, pq8_sc, moe_sc_,
                                    n_tokens, cfg_.n_expert_used, cfg_.n_expert, cfg_.moe_latent_size, s);
      // Zero-spill EBM=256, BN=64, BK=64 double-buffered WMMA + fused ACT+PlanarActQ8 into sorted_h_pq8!
      LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_lat_pq8, l.ffn_up_exps.pmx,
                                      moe_sc_, nullptr, &moe_sc_.sorted_h_pq8,
                                      n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                      4096, cfg_.moe_latent_size, true, cfg_.relu_clamp, s);
      if (profile_phases) ProfEnd(pidx);
    }
    {
      int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_EXPERTS_DOWN) : -1;
      LaunchMoeGroupedPlanarMxfp4Wmma(moe_sc_.sorted_h_pq8, l.ffn_down_exps.pmx,
                                      moe_sc_, moe_sc_.sorted_lat_out, nullptr,
                                      n_tokens, cfg_.n_expert_used, cfg_.n_expert,
                                      cfg_.moe_latent_size, 4096, false, 0.0f, s);
      LaunchMoeGroupedReduce(moe_sc_.sorted_lat_out, moe_sc_.unsort_pos, d_exp_w_, d_lat_,
                             n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, s);
      if (profile_phases) ProfEnd(pidx);
    }
  }

  // 3) Routed norm + latent up
  {
    int pidx = profile_phases ? ProfBegin(ProfPhase::MOE_ROUTER_LATENT) : -1;
    LaunchRmsNorm(d_lat_, static_cast<const float*>(l.ffn_routed_norm.ptr),
                  d_moe_norm_, n_tokens, cfg_.moe_latent_size, cfg_.rms_eps, s);
    RunLinearOn(s, blas, q8_sc, pq8_sc, bf16_w, bf16_x, l.ffn_latent_up, d_moe_norm_, nullptr, nullptr, out_moe, n_tokens);
    if (profile_phases) ProfEnd(pidx);
  }
}

void NemoEngine::RunSharedExpert(const DevLayer& l, const float* x_ffn, const BlockQ8_1* x_ffn_q8,
                                 const PlanarActQ8* x_ffn_pq8,
                                 float* out_shexp, int n_tokens) {
  ProfScope ps(this, ProfPhase::MOE_SHEXP);
  const int m_pad = (n_tokens + 127) & ~127;
  if (UseBf16DensePrefill() && n_tokens >= 128 &&
      l.ffn_up_shexp.pq8.w != nullptr && l.ffn_down_shexp.pq8.w != nullptr &&
      (l.ffn_up_shexp.rows & 127) == 0 && (l.ffn_up_shexp.cols & 31) == 0 &&
      (l.ffn_down_shexp.rows & 127) == 0 && l.ffn_down_shexp.cols == l.ffn_up_shexp.rows &&
      static_cast<size_t>(m_pad) * l.ffn_up_shexp.rows <= static_cast<size_t>(opts_.max_batch) * 12288) {
    uint16_t* x_pan = reinterpret_cast<uint16_t*>(d_buf_a_);
    LaunchPackF32ToBf16Panel(x_ffn, x_pan, n_tokens, l.ffn_up_shexp.cols, stream_);
    LaunchExpandPlanarQ8ToBf16Panel(l.ffn_up_shexp.pq8, d_bf16_w_, l.ffn_up_shexp.rows, l.ffn_up_shexp.cols, stream_);
    LaunchGemmBf16TileProductPanelOut(x_pan, d_bf16_w_, d_bf16_x_, n_tokens,
                                      l.ffn_up_shexp.rows, l.ffn_up_shexp.cols, cfg_.relu_clamp, stream_);
    LaunchExpandPlanarQ8ToBf16Panel(l.ffn_down_shexp.pq8, d_bf16_w_, l.ffn_down_shexp.rows, l.ffn_down_shexp.cols, stream_);
    LaunchGemmBf16TileProduct(d_bf16_x_, d_bf16_w_, out_shexp, n_tokens,
                              l.ffn_down_shexp.rows, l.ffn_down_shexp.cols, false, cfg_.relu_clamp, stream_);
    return;
  }
  RunLinear(l.ffn_up_shexp, x_ffn, x_ffn_q8, d_buf_a_, n_tokens, /*apply_act=*/true, x_ffn_pq8);
  RunLinear(l.ffn_down_shexp, d_buf_a_, nullptr, out_shexp, n_tokens);
}

void NemoEngine::RunMoeBlock(const DevLayer& l, const float* x_ffn, const BlockQ8_1* x_ffn_q8,
                             const PlanarActQ8* x_ffn_pq8,
                             const float* routed, const BlockQ8_1* routed_q8,
                             const PlanarActQ8* routed_pq8,
                             float* out_moe, int n_tokens) {
  // Run Shared Expert FIRST while x_ffn_pq8 / x_ffn_q8 (d_x_*) are live; writes d_buf_b_!
  RunSharedExpert(l, x_ffn, x_ffn_q8, x_ffn_pq8, d_buf_b_, n_tokens);
  RunRoutedMoe(l, routed, routed_q8, routed_pq8, out_moe, n_tokens, stream_, true);
  {
    ProfScope ps(this, ProfPhase::MOE_SHEXP);
    LaunchAddInplace(out_moe, d_buf_b_, n_tokens * cfg_.n_embd, stream_);
  }
}

bool NemoEngine::EncodeOrGetImage(uint64_t hash_lo, uint64_t hash_hi,
                                  const uint8_t* bytes, size_t nbytes,
                                  int32_t* out_img_id, int32_t* out_n_vis,
                                  int32_t* out_w, int32_t* out_h,
                                  std::string* err) {
  if (!vision_.IsLoaded()) {
    if (err) *err = "vision encoder not loaded (--mmproj not provided)";
    return false;
  }
  char hkey_buf[33];
  std::snprintf(hkey_buf, sizeof(hkey_buf), "%016llx%016llx",
                static_cast<unsigned long long>(hash_lo),
                static_cast<unsigned long long>(hash_hi));
  std::string hkey(hkey_buf);
  auto it = vis_hash_to_id_.find(hkey);
  if (it != vis_hash_to_id_.end()) {
    auto cit = vis_by_id_.find(it->second);
    if (cit != vis_by_id_.end()) {
      cit->second.last_use = ++vis_use_seq_;
      if (out_img_id) *out_img_id = cit->second.img_id;
      if (out_n_vis)  *out_n_vis  = cit->second.n_vis;
      if (out_w)      *out_w      = cit->second.w_t;
      if (out_h)      *out_h      = cit->second.h_t;
      return true;
    }
  }

  CachedImage ci;
  if (!vision_.EncodeImageBytes(bytes, nbytes, ci.embd_bf16, ci.n_vis, ci.w_t, ci.h_t, err)) {
    return false;
  }
  if (ci.n_vis <= 0 || ci.n_vis >= 65536) {
    if (err) *err = "vision token count out of range";
    return false;
  }

  // LRU evict if > 32 cached images
  if (vis_by_id_.size() >= 32) {
    int32_t victim = -1;
    uint64_t oldest = ~0ULL;
    for (const auto& kv : vis_by_id_) {
      if (kv.second.last_use < oldest) { oldest = kv.second.last_use; victim = kv.first; }
    }
    if (victim >= 0) {
      vis_by_id_.erase(victim);
      for (auto hit = vis_hash_to_id_.begin(); hit != vis_hash_to_id_.end(); ) {
        if (hit->second == victim) hit = vis_hash_to_id_.erase(hit);
        else ++hit;
      }
    }
  }

  ci.img_id = next_vis_id_++;
  if (next_vis_id_ >= 32760) next_vis_id_ = 1;
  ci.last_use = ++vis_use_seq_;
  if (out_img_id) *out_img_id = ci.img_id;
  if (out_n_vis)  *out_n_vis  = ci.n_vis;
  if (out_w)      *out_w      = ci.w_t;
  if (out_h)      *out_h      = ci.h_t;
  vis_hash_to_id_[hkey] = ci.img_id;
  vis_by_id_[ci.img_id] = std::move(ci);
  return true;
}

void NemoEngine::OverlayVisionEmbeddings(const int32_t* ids_host, int n_tokens, float* out_x_dev) {
  if (!ids_host || n_tokens <= 0 || vis_by_id_.empty()) return;
  int n_vis_rows = 0;
  for (int t = 0; t < n_tokens; ++t) {
    if (ids_host[t] < 0) ++n_vis_rows;
  }
  if (n_vis_rows == 0) return;

  const size_t E = cfg_.n_embd;
  std::vector<int32_t> rows;
  std::vector<uint16_t> bf16_buf;
  rows.reserve(static_cast<size_t>(n_vis_rows));
  bf16_buf.resize(static_cast<size_t>(n_vis_rows) * E, 0);

  int r = 0;
  for (int t = 0; t < n_tokens; ++t) {
    int32_t tid = ids_host[t];
    if (tid >= 0) continue;
    uint32_t val = static_cast<uint32_t>(-(tid + 1));
    int32_t img_id = static_cast<int32_t>(val >> 16);
    int32_t k = static_cast<int32_t>(val & 0xFFFFu);
    rows.push_back(t);
    auto it = vis_by_id_.find(img_id);
    if (it != vis_by_id_.end() && k >= 0 && k < it->second.n_vis) {
      std::memcpy(bf16_buf.data() + static_cast<size_t>(r) * E,
                  it->second.embd_bf16.data() + static_cast<size_t>(k) * E,
                  E * sizeof(uint16_t));
    }
    ++r;
  }

  // Sync copies are safe against host vector lifetimes and only execute on image-containing chunks (~0.1 ms)
  (void)hipStreamSynchronize(stream_);
  (void)hipMemcpy(d_vis_rows_, rows.data(), rows.size() * sizeof(int32_t), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_bf16_x_, bf16_buf.data(), bf16_buf.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
  LaunchScatterBf16RowsToF32(d_bf16_x_, d_vis_rows_, out_x_dev, n_vis_rows, static_cast<int>(E), stream_);
}

static bool UseHcBf16() {
  static const bool enabled = []() {
    const char* v = std::getenv("TOBU_NEMO_HC_BF16");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

void NemoEngine::ForwardTrunkChunk(const int32_t* ids_host, int n_tokens, int pos_start,
                                   bool compute_logits, int logits_token_idx, bool save_rb_slots,
                                   bool screen_logits, double screen_margin,
                                   const TreeFork& fork,
                                   const BatchSlotSlice* batch) {
  {
    ProfScope ps(this, ProfPhase::EMBED_HC);
    (void)hipMemcpyAsync(d_tok_ids_, ids_host, n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
    LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_tok_ids_, d_x_, n_tokens, cfg_.n_embd, stream_);
    OverlayVisionEmbeddings(ids_host, n_tokens, d_x_);
    LaunchInitStreams3(d_x_, d_streams_, n_tokens, cfg_.n_embd, stream_, UseHcBf16());
  }
  ForwardTrunkChunkDev(d_tok_ids_, n_tokens, pos_start, compute_logits, logits_token_idx,
                       save_rb_slots, /*embeds_ready=*/true, screen_logits, screen_margin, fork, batch);
}

void NemoEngine::ForwardTrunkChunkDev(const int32_t* d_ids, int n_tokens, int pos_start,
                                      bool compute_logits, int logits_token_idx,
                                      bool save_rb_slots, bool embeds_ready,
                                      bool screen_logits, double screen_margin,
                                      const TreeFork& fork,
                                      const BatchSlotSlice* batch) {
  fence_.Check("trunk");
  if (n_tokens > kTreeMaxRows && !gdp_map_.Canonical()) {
    CanonicalizeGdpBank();
  }
  const bool hc_bf16 = UseHcBf16();
  const int m_pad = (n_tokens + 127) & ~127;
  const bool hc_write_q8 = !(UseBf16DensePrefill() && n_tokens >= 128 &&
                             static_cast<size_t>(m_pad) * cfg_.n_embd <= static_cast<size_t>(opts_.max_batch) * 12288);
  if (!embeds_ready) {
    ProfScope ps(this, ProfPhase::EMBED_HC);
    LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_ids, d_x_, n_tokens, cfg_.n_embd, stream_);
    LaunchInitStreams3(d_x_, d_streams_, n_tokens, cfg_.n_embd, stream_, hc_bf16);
  }

  BlockQ8_1* q8_opt    = has_legacy_q8_1_ ? d_x_q8_ : nullptr;
  BlockQ8_1* sc_q8_opt = has_legacy_q8_1_ ? d_shortcut_q8_ : nullptr;

  // Prime layer 0's HC read(s) once before the loop; every subsequent read is fused into the preceding HcMixWrite!
  if (cfg_.n_layer > 0) {
    ProfScope ps(this, ProfPhase::EMBED_HC);
    const auto& l0 = layers_[0];
    if (l0.has_moe) {
      LaunchHcReadRmsNormDualPair(d_streams_,
                                  static_cast<const float*>(l0.hc_attn_read.ptr),
                                  static_cast<const float*>(l0.attn_norm.ptr),
                                  d_x_, d_x_pq8_, q8_opt,
                                  static_cast<const float*>(l0.hc_moe_read.ptr),
                                  static_cast<const float*>(l0.ffn_pre_exp_norm.ptr),
                                  d_shortcut_, d_shortcut_pq8_, sc_q8_opt,
                                  n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_, hc_bf16, hc_write_q8);
    } else {
      LaunchHcReadRmsNormDualQ8(d_streams_,
                                static_cast<const float*>(l0.hc_attn_read.ptr),
                                static_cast<const float*>(l0.attn_norm.ptr),
                                d_x_, d_x_pq8_, q8_opt, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_,
                                hc_bf16, hc_write_q8);
    }
  }


  for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
    const auto& l = layers_[il];
    const bool do_split_overlap = split_r9700_ && l.has_moe && (n_tokens <= kTreeMaxRows);
    const bool do_split_pf_overlap = split_r9700_ && l.has_moe && (n_tokens >= 128) && split_pf_overlap_;
    const bool do_overlap = !split_r9700_ && opts_.overlap_moe && l.has_moe && (moe_stream_ != nullptr) && (n_tokens <= kTreeMaxRows);
    const bool use_hot_layer = do_split_overlap && (n_tokens >= 2 && l.hot_count > 0);
    uint64_t split_seq_layer = 0;

    if (do_split_overlap) {
      split_seq_layer = SplitMoeEnqueueSend(il, l, d_shortcut_, sc_q8_opt,
                                            hc_write_q8 ? &d_shortcut_pq8_ : nullptr,
                                            n_tokens, use_hot_layer, stream_);
      SplitMoeDispatchIgpu(l, n_tokens, split_seq_layer, use_hot_layer);
    } else if (do_split_pf_overlap) {
      SplitPrefillEnqueueBegin(il, l, d_shortcut_, sc_q8_opt,
                               hc_write_q8 ? &d_shortcut_pq8_ : nullptr,
                               n_tokens);
    } else if (do_overlap) {
      (void)hipEventRecord(ev_moe_start_, stream_);
      (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
      RunRoutedMoe(l, d_shortcut_, sc_q8_opt, &d_shortcut_pq8_, d_moe_out_, n_tokens, moe_stream_, false);
      (void)hipEventRecord(ev_moe_done_, moe_stream_);
    }

    if (l.is_recr) {
      RunGdpBlock(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_cur_, n_tokens, save_rb_slots, fork, batch);
    } else {
      RunMqaDsaBlock(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_cur_, n_tokens, pos_start, fork, batch);
    }

    auto finish_layer_mix = [&](const void* mix_p, const void* write_p, const float* upd_p,
                                const float* upd_extra_p = nullptr) {
      ProfScope ps(this, ProfPhase::EMBED_HC);
      if (il + 1 < cfg_.n_layer) {
        const auto& nxt = layers_[il + 1];
        if (nxt.has_moe) {
          LaunchHcMixWriteReadDualPair(d_streams_,
                                       static_cast<const float*>(mix_p),
                                       static_cast<const float*>(write_p),
                                       upd_p,
                                       static_cast<const float*>(nxt.hc_attn_read.ptr),
                                       static_cast<const float*>(nxt.attn_norm.ptr),
                                       d_x_, d_x_pq8_, q8_opt,
                                       static_cast<const float*>(nxt.hc_moe_read.ptr),
                                       static_cast<const float*>(nxt.ffn_pre_exp_norm.ptr),
                                       d_shortcut_, d_shortcut_pq8_, sc_q8_opt,
                                       n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_,
                                       upd_extra_p, hc_bf16, hc_write_q8);
        } else {
          LaunchHcMixWriteReadDualQ8(d_streams_,
                                     static_cast<const float*>(mix_p),
                                     static_cast<const float*>(write_p),
                                     upd_p,
                                     static_cast<const float*>(nxt.hc_attn_read.ptr),
                                     static_cast<const float*>(nxt.attn_norm.ptr),
                                     d_x_, d_x_pq8_, q8_opt,
                                     n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_,
                                     upd_extra_p, hc_bf16, hc_write_q8);
        }
      } else {
        LaunchHcMixWrite(d_streams_,
                         static_cast<const float*>(mix_p),
                         static_cast<const float*>(write_p),
                         upd_p, n_tokens, cfg_.n_embd, stream_, upd_extra_p, hc_bf16);
      }
    };

    if (l.has_ffn) {
      {
        ProfScope ps(this, ProfPhase::EMBED_HC);
        LaunchHcMixWriteReadDualQ8(d_streams_,
                                   static_cast<const float*>(l.hc_attn_mix.ptr),
                                   static_cast<const float*>(l.hc_attn_write.ptr),
                                   d_cur_,
                                   static_cast<const float*>(l.hc_ffn_read.ptr),
                                   static_cast<const float*>(l.ffn_norm.ptr),
                                   d_x_, d_x_pq8_, q8_opt,
                                   n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_,
                                   nullptr, hc_bf16, hc_write_q8);
      }
      const float* moe_extra = nullptr;
      if (l.has_moe) {
        if (do_split_overlap) {
          RunSharedExpert(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_buf_b_, n_tokens);
          SplitMoeEnqueueFinish(l, d_moe_out_, n_tokens, split_seq_layer, use_hot_layer, stream_);
          moe_extra = d_buf_b_;
        } else if (do_split_pf_overlap) {
          RunSharedExpert(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_buf_b_, n_tokens);
          SplitPrefillFinish(l, d_moe_out_, n_tokens);
          moe_extra = d_buf_b_;
        } else if (do_overlap) {
          RunSharedExpert(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_buf_b_, n_tokens);
          (void)hipStreamWaitEvent(stream_, ev_moe_done_, 0);
          moe_extra = d_buf_b_;
        } else {
          RunSharedExpert(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_buf_b_, n_tokens);
          RunRoutedMoe(l, d_shortcut_, sc_q8_opt, hc_write_q8 ? &d_shortcut_pq8_ : nullptr, d_moe_out_, n_tokens, stream_, true);
          moe_extra = d_buf_b_;
        }
      } else {
        ProfScope ps(this, ProfPhase::DENSE_FFN);
        if (UseBf16DensePrefill() && n_tokens >= 128 &&
            l.ffn_up.pq8.w != nullptr && l.ffn_down.pq8.w != nullptr &&
            (l.ffn_up.rows & 127) == 0 && (l.ffn_up.cols & 31) == 0 &&
            (l.ffn_down.rows & 127) == 0 && l.ffn_down.cols == l.ffn_up.rows &&
            static_cast<size_t>(m_pad) * l.ffn_up.rows <= static_cast<size_t>(opts_.max_batch) * 12288) {
          uint16_t* x_pan = reinterpret_cast<uint16_t*>(d_buf_a_);
          LaunchPackF32ToBf16Panel(d_x_, x_pan, n_tokens, l.ffn_up.cols, stream_);
          LaunchExpandPlanarQ8ToBf16Panel(l.ffn_up.pq8, d_bf16_w_, l.ffn_up.rows, l.ffn_up.cols, stream_);
          LaunchGemmBf16TileProductPanelOut(x_pan, d_bf16_w_, d_bf16_x_, n_tokens,
                                            l.ffn_up.rows, l.ffn_up.cols, cfg_.relu_clamp, stream_);
          LaunchExpandPlanarQ8ToBf16Panel(l.ffn_down.pq8, d_bf16_w_, l.ffn_down.rows, l.ffn_down.cols, stream_);
          LaunchGemmBf16TileProduct(d_bf16_x_, d_bf16_w_, d_moe_out_, n_tokens,
                                    l.ffn_down.rows, l.ffn_down.cols, false, cfg_.relu_clamp, stream_);
        } else {
          RunLinear(l.ffn_up, d_x_, q8_opt, d_buf_a_, n_tokens, /*apply_act=*/true, hc_write_q8 ? &d_x_pq8_ : nullptr);
          RunLinear(l.ffn_down, d_buf_a_, nullptr, d_moe_out_, n_tokens);
        }
      }
      finish_layer_mix(l.hc_ffn_mix.ptr, l.hc_ffn_write.ptr, d_moe_out_, moe_extra);
    } else {
      finish_layer_mix(l.hc_attn_mix.ptr, l.hc_attn_write.ptr, d_cur_);
    }
  }

  // Final head read + output norm -> d_x_[n_tokens, n_embd] + fused d_x_pq8_!
  {
    ProfScope ps(this, ProfPhase::EMBED_HC);
    LaunchHcReadRmsNormDualQ8(d_streams_,
                              static_cast<const float*>(hc_head_read_.ptr),
                              static_cast<const float*>(output_norm_.ptr),
                              d_x_, d_x_pq8_, q8_opt, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_,
                              hc_bf16, /*write_q8=*/true);
    if (batch == nullptr) {
      (void)hipMemcpyAsync(d_h_last_, d_x_ + static_cast<size_t>(logits_token_idx) * cfg_.n_embd,
                           cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    }
  }

  if (compute_logits) {
    ProfScope ps(this, ProfPhase::LM_HEAD);
    const BlockQ8_1* h_q8 = q8_opt ? (q8_opt + static_cast<size_t>(logits_token_idx) * (cfg_.n_embd / 32)) : nullptr;
    PlanarActQ8 h_pq8{
        d_x_pq8_.i8 + static_cast<size_t>(logits_token_idx) * cfg_.n_embd,
        d_x_pq8_.sc + static_cast<size_t>(logits_token_idx) * (cfg_.n_embd / 32)};
    RunLmHead(d_h_last_, h_q8, &h_pq8, 1, d_logits_, screen_logits, screen_margin);
  }
}

void NemoEngine::ForwardMtpBatch(const int32_t* next_ids_host, const float* h_prev_dev,
                                 int n_tokens, int pos_start,
                                 float* h_next_dev, bool compute_draft_tok, int32_t* out_draft_tok_host,
                                 const TreeFork& fork, const int32_t* page_table_override,
                                 const BatchKvArgs* batch_kv,
                                 const BatchSlotSlice* batch_slot) {
  fence_.Check("draft");
  ProfScope ps_mtp(this, ProfPhase::MTP_DRAFT);
  const auto& l = layers_[cfg_.n_layer];  // blk.40
  (void)hipMemcpyAsync(d_tok_ids_, next_ids_host, n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
  LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_tok_ids_, d_x_, n_tokens, cfg_.n_embd, stream_);
  OverlayVisionEmbeddings(next_ids_host, n_tokens, d_x_);

  LaunchRmsNorm(d_x_, static_cast<const float*>(l.nextn_enorm.ptr), d_buf_a_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchRmsNorm(h_prev_dev, static_cast<const float*>(l.nextn_hnorm.ptr), d_buf_b_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchConcat2(d_buf_a_, d_buf_b_, d_concat_, n_tokens, cfg_.n_embd, cfg_.n_embd, stream_);

  // x = eh_proj(concat(e, h))
  RunLinear(l.nextn_eh_proj, d_concat_, nullptr, d_x_, n_tokens);

  // Keys-only fast path for prefill & post-accept blk.40 KV catch-up (skips wq, DSA, attention, wo, MoE!)
  LaunchRmsNorm(d_x_, static_cast<const float*>(l.attn_norm.ptr), d_cur_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
  if (!compute_draft_tok && h_next_dev == nullptr) {
    const BlockQ8_1* xq = nullptr;
    const PlanarActQ8* xpq = nullptr;
    if (l.wk.pq8.w != nullptr) {
      LaunchQuantizePlanarQ8(d_cur_, d_x_pq8_, n_tokens, cfg_.n_embd, stream_);
      xpq = &d_x_pq8_;
    } else if (l.wk.type == GgmlType::IQ4_NL || (n_tokens <= kTreeMaxRows && l.wk.type == GgmlType::Q6_K)) {
      LaunchQuantizeQ8_1(d_cur_, d_x_q8_, n_tokens, cfg_.n_embd, stream_);
      xq = d_x_q8_;
    }
    RunLinear(l.wk, d_cur_, xq, d_k_, n_tokens, false, xpq);
    RunLinear(l.wv, d_cur_, xq, d_v_, n_tokens, false, xpq);
    RunLinear(l.idx_attn_k, d_cur_, xq, d_buf_a_, n_tokens, false, xpq);
    LaunchLayerNorm(d_buf_a_,
                    static_cast<const float*>(l.idx_k_norm.ptr),
                    static_cast<const float*>(l.idx_k_norm_b.ptr),
                    d_idx_k_, n_tokens, cfg_.indexer_head_dim, cfg_.ln_eps, stream_);
    if (batch_kv != nullptr) {
      LaunchKvAppendBatched(d_k_, d_v_, d_idx_k_,
                            kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                            *batch_kv, cfg_.head_dim, cfg_.indexer_head_dim, stream_);
    } else {
      LaunchKvAppend(d_k_, d_v_, d_idx_k_,
                     kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                     n_tokens, pos_start, cfg_.head_dim, cfg_.indexer_head_dim, stream_,
                     page_table_override != nullptr ? page_table_override : d_page_table_);
    }
    return;
  }

  // Overlap blk.40 Routed-MoE on moe_stream_ (with the card: on the iGPU) concurrently with MQA+DSA+SharedExpert (exact FP32 order!)
  const bool mtp_split = (split_r9700_ && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr &&
                          n_tokens <= kTreeMaxRows && (compute_draft_tok || h_next_dev != nullptr));
  const bool mtp_overlap = (!split_r9700_ && opts_.overlap_moe && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr &&
                            moe_stream_ != nullptr && n_tokens <= kTreeMaxRows &&
                            (compute_draft_tok || h_next_dev != nullptr));
  if (mtp_split || mtp_overlap) {
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_shortcut_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    const PlanarActQ8* rpq = nullptr;
    if (l.ffn_latent_down.pq8.w != nullptr || l.ffn_latent_down.piq4.w != nullptr) {
      LaunchQuantizePlanarQ8(d_shortcut_, d_shortcut_pq8_, n_tokens, cfg_.n_embd, stream_);
      rpq = &d_shortcut_pq8_;
    }
    uint64_t mtp_seq = 0;
    if (mtp_split) {
      mtp_seq = SplitMoeEnqueueSend(cfg_.n_layer, l, d_shortcut_, nullptr, rpq, n_tokens, false, stream_);
      SplitMoeDispatchIgpu(l, n_tokens, mtp_seq, false);
    } else {
      (void)hipEventRecord(ev_moe_start_, stream_);
      (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
      RunRoutedMoe(l, d_shortcut_, nullptr, rpq, d_moe_out_, n_tokens, moe_stream_, false);
      (void)hipEventRecord(ev_moe_done_, moe_stream_);
    }

    RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, n_tokens, pos_start, fork, batch_slot);
    LaunchAddInplace(d_x_, d_buf_a_, n_tokens * cfg_.n_embd, stream_);
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    RunSharedExpert(l, d_cur_, nullptr, nullptr, d_buf_b_, n_tokens);
    if (mtp_split) {
      SplitMoeEnqueueFinish(l, d_moe_out_, n_tokens, mtp_seq, false, stream_);
    } else {
      (void)hipStreamWaitEvent(stream_, ev_moe_done_, 0);
    }
    LaunchAddInplace(d_moe_out_, d_buf_b_, n_tokens * cfg_.n_embd, stream_);
    LaunchAddInplace(d_x_, d_moe_out_, n_tokens * cfg_.n_embd, stream_);
    if (h_next_dev != nullptr) {
      LaunchRmsNorm(d_x_, static_cast<const float*>(l.nextn_shared_head_norm.ptr),
                    h_next_dev, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    }
    if (compute_draft_tok && out_draft_tok_host != nullptr && h_next_dev != nullptr) {
      const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
      RunLinear(draft_head, h_next_dev + static_cast<size_t>(n_tokens - 1) * cfg_.n_embd, nullptr, d_logits_, 1);
      LaunchArgmax(d_logits_, d_argmax_vals_, d_argmax_ids_, d_argmax_, cfg_.n_vocab, stream_);
      (void)hipMemcpyAsync(out_draft_tok_host, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    }
    return;
  }

  // Attention residual (populates blk.40 KV + DSA indexer cache at pos_start .. pos_start + n_tokens - 1!)
  RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, n_tokens, pos_start, fork, batch_slot);
  (void)hipMemcpyAsync(d_shortcut_, d_x_, static_cast<size_t>(n_tokens) * cfg_.n_embd * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_);
  LaunchAddInplace(d_shortcut_, d_buf_a_, n_tokens * cfg_.n_embd, stream_);  // residual = x + attn

  if (compute_draft_tok || h_next_dev != nullptr) {
    LaunchRmsNorm(d_shortcut_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    const float* routed_ptr = d_cur_;
    if (l.ffn_pre_exp_norm.ptr != nullptr) {
      LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_x_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
      routed_ptr = d_x_;
    }
    RunMoeBlock(l, d_cur_, nullptr, nullptr, routed_ptr, nullptr, nullptr, d_moe_out_, n_tokens);
    LaunchAddInplace(d_shortcut_, d_moe_out_, n_tokens * cfg_.n_embd, stream_);
    if (h_next_dev != nullptr) {
      LaunchRmsNorm(d_shortcut_, static_cast<const float*>(l.nextn_shared_head_norm.ptr),
                    h_next_dev, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    }
    if (compute_draft_tok && out_draft_tok_host != nullptr && h_next_dev != nullptr) {
      const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
      RunLinear(draft_head, h_next_dev + static_cast<size_t>(n_tokens - 1) * cfg_.n_embd, nullptr, d_logits_, 1);
      LaunchArgmax(d_logits_, d_argmax_vals_, d_argmax_ids_, d_argmax_, cfg_.n_vocab, stream_);
      (void)hipMemcpyAsync(out_draft_tok_host, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    }
  }
}

void NemoEngine::ForwardMtpStepDev(const int32_t* d_tok_in, const float* h_prev_dev, int pos,
                                   float* h_next_dev, int32_t* d_tok_out) {
  fence_.Check("draft step");
  ProfScope ps_mtp(this, ProfPhase::MTP_DRAFT);
  const auto& l = layers_[cfg_.n_layer];  // blk.40
  LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_tok_in, d_x_, 1, cfg_.n_embd, stream_);
  LaunchRmsNorm(d_x_, static_cast<const float*>(l.nextn_enorm.ptr), d_buf_a_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchRmsNorm(h_prev_dev, static_cast<const float*>(l.nextn_hnorm.ptr), d_buf_b_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchConcat2(d_buf_a_, d_buf_b_, d_concat_, 1, cfg_.n_embd, cfg_.n_embd, stream_);
  RunLinear(l.nextn_eh_proj, d_concat_, nullptr, d_x_, 1);

  LaunchRmsNorm(d_x_, static_cast<const float*>(l.attn_norm.ptr), d_cur_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  const bool mtp_step_split = (split_r9700_ && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr);
  const bool mtp_step_overlap = (!split_r9700_ && opts_.overlap_moe && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr && moe_stream_ != nullptr);
  if (mtp_step_split || mtp_step_overlap) {
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_shortcut_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
    const PlanarActQ8* rpq = nullptr;
    if (l.ffn_latent_down.pq8.w != nullptr || l.ffn_latent_down.piq4.w != nullptr) {
      LaunchQuantizePlanarQ8(d_shortcut_, d_shortcut_pq8_, 1, cfg_.n_embd, stream_);
      rpq = &d_shortcut_pq8_;
    }
    uint64_t mtp_seq = 0;
    if (mtp_step_split) {
      mtp_seq = SplitMoeEnqueueSend(cfg_.n_layer, l, d_shortcut_, nullptr, rpq, 1, false, stream_);
      SplitMoeDispatchIgpu(l, 1, mtp_seq, false);
    } else {
      (void)hipEventRecord(ev_moe_start_, stream_);
      (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
      RunRoutedMoe(l, d_shortcut_, nullptr, rpq, d_moe_out_, 1, moe_stream_, false);
      (void)hipEventRecord(ev_moe_done_, moe_stream_);
    }

    RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, 1, pos);
    LaunchAddInplace(d_x_, d_buf_a_, cfg_.n_embd, stream_);
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
    RunSharedExpert(l, d_cur_, nullptr, nullptr, d_buf_b_, 1);
    if (mtp_step_split) {
      SplitMoeEnqueueFinish(l, d_moe_out_, 1, mtp_seq, false, stream_);
    } else {
      (void)hipStreamWaitEvent(stream_, ev_moe_done_, 0);
    }
    LaunchAddInplace(d_moe_out_, d_buf_b_, cfg_.n_embd, stream_);
    LaunchAddInplace(d_x_, d_moe_out_, cfg_.n_embd, stream_);
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.nextn_shared_head_norm.ptr),
                  h_next_dev, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  } else {
    RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, 1, pos);
    (void)hipMemcpyAsync(d_shortcut_, d_x_, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    LaunchAddInplace(d_shortcut_, d_buf_a_, cfg_.n_embd, stream_);

    LaunchRmsNorm(d_shortcut_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
    const float* routed_ptr = d_cur_;
    if (l.ffn_pre_exp_norm.ptr != nullptr) {
      LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_x_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
      routed_ptr = d_x_;
    }
    RunMoeBlock(l, d_cur_, nullptr, nullptr, routed_ptr, nullptr, nullptr, d_moe_out_, 1);
    LaunchAddInplace(d_shortcut_, d_moe_out_, cfg_.n_embd, stream_);
    LaunchRmsNorm(d_shortcut_, static_cast<const float*>(l.nextn_shared_head_norm.ptr),
                  h_next_dev, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  }

  static const int draft_prefix = []() {
    const char* v = std::getenv("TOBU_NEMO_DRAFT_PREFIX");
    return (v && v[0]) ? std::atoi(v) : 32768;
  }();
  if (output_draft_q4_.piq4.w != nullptr && draft_prior_dev_ != nullptr && draft_prefix > 0) {
    LaunchQuantizePlanarQ8(h_next_dev, d_x_pq8_, 1, static_cast<int>(cfg_.n_embd), stream_);
    LaunchDraftHeadPrefixBands(output_draft_q4_.piq4, d_x_pq8_, draft_prior_dev_, d_logits_,
                               static_cast<int>(cfg_.n_vocab), static_cast<int>(cfg_.n_embd),
                               draft_prefix, stream_);
  } else {
    const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
    RunLinear(draft_head, h_next_dev, nullptr, d_logits_, 1);
  }
  LaunchArgmax(d_logits_, d_argmax_vals_, d_argmax_ids_, d_tok_out, cfg_.n_vocab, stream_);
}

void NemoEngine::ForwardMtpStep(int32_t tok, const float* h_prev_dev, int pos,
                                float* h_next_dev, int32_t* out_draft_tok_host) {
  ForwardMtpBatch(&tok, h_prev_dev, 1, pos, h_next_dev, true, out_draft_tok_host);
}

DraftPair NemoEngine::ProposeDraftOne(int step, int32_t tok, const float* h_in_dev, int pos, float* h_out_dev) {
  if (compact_ctx_slot_ != active_slot_) UpdateCompactDraftCtx();
  ForwardMtpBatch(&tok, h_in_dev, 1, pos, h_out_dev, false, nullptr);
  ProfScope ps_mtp(this, ProfPhase::MTP_HEAD);
  const float beta = std::max(0.25f, 0.7f - 0.1f * static_cast<float>(step));
  if (compact_use_for_slot_ && compact_draft_q4_.w != nullptr && output_draft_q4_.piq4.w != nullptr) {
    const int use_bands = (draft_prior_dev_ != nullptr && compact_tail_bands_ > 0) ? compact_tail_bands_ : 0;
    LaunchQuantizePlanarQ8(h_out_dev, d_x_pq8_, 1, static_cast<int>(cfg_.n_embd), stream_);
    LaunchDraftHeadCompact(compact_draft_q4_, output_draft_q4_.piq4, d_x_pq8_,
                           d_compact_id_map_ + compact_draft_rows_, compact_ctx_count_,
                           draft_prior_dev_, compact_tail_start_, use_bands,
                           d_compact_id_map_, d_logits_batch_,
                           compact_draft_rows_, static_cast<int>(cfg_.n_vocab),
                           static_cast<int>(cfg_.n_embd), stream_, 1);
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 1,
                        compact_draft_rows_ + compact_ctx_count_ + use_bands, beta, stream_, d_compact_id_map_);
  } else {
    static const int draft_prefix = []() {
      const char* v = std::getenv("TOBU_NEMO_DRAFT_PREFIX");
      return (v && v[0]) ? std::atoi(v) : 32768;
    }();
    if (output_draft_q4_.piq4.w != nullptr && draft_prior_dev_ != nullptr && draft_prefix > 0) {
      LaunchQuantizePlanarQ8(h_out_dev, d_x_pq8_, 1, static_cast<int>(cfg_.n_embd), stream_);
      LaunchDraftHeadPrefixBands(output_draft_q4_.piq4, d_x_pq8_, draft_prior_dev_, d_logits_batch_,
                                 static_cast<int>(cfg_.n_vocab), static_cast<int>(cfg_.n_embd),
                                 draft_prefix, stream_, 1);
    } else {
      const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
      RunLinear(draft_head, h_out_dev, nullptr, d_logits_batch_, 1);
    }
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 1, static_cast<int>(cfg_.n_vocab), beta, stream_);
  }
  DraftPair dp{};
  (void)hipMemcpyAsync(&dp, d_draft_pairs_, sizeof(DraftPair), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return dp;
}

std::pair<DraftPair, DraftPair> NemoEngine::ProposeDraftPair(int32_t t0, int32_t t1, const float* h0_dev, int pos,
                                                             float* h_out_2_dev) {
  if (compact_ctx_slot_ != active_slot_) UpdateCompactDraftCtx();
  // Copy shared h0 into both rows of h_out_2_dev, then run batched m=2 sibling draft with TreeFork::Siblings()!
  (void)hipMemcpyAsync(h_out_2_dev, h0_dev, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  (void)hipMemcpyAsync(h_out_2_dev + cfg_.n_embd, h0_dev, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  const int32_t pair_ids[2] = {t0, t1};
  ForwardMtpBatch(pair_ids, h_out_2_dev, 2, pos, h_out_2_dev, false, nullptr, TreeFork::Siblings());
  ProfScope ps_mtp(this, ProfPhase::MTP_HEAD);
  const float beta = std::max(0.25f, 0.7f - 0.1f * 1.0f);
  if (compact_use_for_slot_ && compact_draft_q4_.w != nullptr && output_draft_q4_.piq4.w != nullptr) {
    const int use_bands = (draft_prior_dev_ != nullptr && compact_tail_bands_ > 0) ? compact_tail_bands_ : 0;
    LaunchQuantizePlanarQ8(h_out_2_dev, d_x_pq8_, 2, static_cast<int>(cfg_.n_embd), stream_);
    LaunchDraftHeadCompact(compact_draft_q4_, output_draft_q4_.piq4, d_x_pq8_,
                           d_compact_id_map_ + compact_draft_rows_, compact_ctx_count_,
                           draft_prior_dev_, compact_tail_start_, use_bands,
                           d_compact_id_map_, d_logits_batch_,
                           compact_draft_rows_, static_cast<int>(cfg_.n_vocab),
                           static_cast<int>(cfg_.n_embd), stream_, 2);
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 2,
                        compact_draft_rows_ + compact_ctx_count_ + use_bands, beta, stream_, d_compact_id_map_);
  } else {
    static const int draft_prefix = []() {
      const char* v = std::getenv("TOBU_NEMO_DRAFT_PREFIX");
      return (v && v[0]) ? std::atoi(v) : 32768;
    }();
    if (output_draft_q4_.piq4.w != nullptr && draft_prior_dev_ != nullptr && draft_prefix > 0) {
      LaunchQuantizePlanarQ8(h_out_2_dev, d_x_pq8_, 2, static_cast<int>(cfg_.n_embd), stream_);
      LaunchDraftHeadPrefixBands(output_draft_q4_.piq4, d_x_pq8_, draft_prior_dev_, d_logits_batch_,
                                 static_cast<int>(cfg_.n_vocab), static_cast<int>(cfg_.n_embd),
                                 draft_prefix, stream_, 2);
    } else {
      const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
      RunLinear(draft_head, h_out_2_dev, nullptr, d_logits_batch_, 2);
    }
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 2, static_cast<int>(cfg_.n_vocab), beta, stream_);
  }
  DraftPair out[2]{};
  (void)hipMemcpyAsync(out, d_draft_pairs_, 2 * sizeof(DraftPair), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return {out[0], out[1]};
}

void NemoEngine::ProposeDraftMultiSlot(int step, const int32_t* toks_host, const float* h_in_dev,
                                       const BatchSlotSlice& mtp_batch, float* h_out_dev,
                                       DraftPair* out_pairs_host) {
  const int M = mtp_batch.count;
  if (M <= 0 || M > kTreeMaxRows) return;
  ForwardMtpBatch(toks_host, h_in_dev, M, /*pos_start=*/0, h_out_dev, false, nullptr,
                  TreeFork{}, nullptr, nullptr, &mtp_batch);
  ProfScope ps_mtp(this, ProfPhase::MTP_HEAD);
  const float beta = std::max(0.25f, 0.7f - 0.1f * static_cast<float>(step));
  // Strict tenant isolation: in multi-slot batches score ONLY the shared static compact Latin table
  // (never merge tenant A's ctx_extra IDs into tenant B's draft head — zero cross-tenant side-channel!).
  if (M <= 4 && compact_draft_rows_ > 0 && compact_draft_q4_.w != nullptr &&
      output_draft_q4_.piq4.w != nullptr && d_compact_id_map_ != nullptr) {
    LaunchQuantizePlanarQ8(h_out_dev, d_x_pq8_, M, static_cast<int>(cfg_.n_embd), stream_);
    LaunchDraftHeadCompact(compact_draft_q4_, output_draft_q4_.piq4, d_x_pq8_,
                           nullptr, 0, nullptr, compact_tail_start_, 0,
                           d_compact_id_map_, d_logits_batch_,
                           compact_draft_rows_, static_cast<int>(cfg_.n_vocab),
                           static_cast<int>(cfg_.n_embd), stream_, M);
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, M,
                        compact_draft_rows_, beta, stream_, d_compact_id_map_);
  } else {
    const DevTensor& draft_head = (output_draft_q4_.ptr != nullptr) ? output_draft_q4_ : output_;
    RunLinear(draft_head, h_out_dev, nullptr, d_logits_batch_, M);
    LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, M,
                        static_cast<int>(cfg_.n_vocab), beta, stream_);
  }
  (void)hipMemcpyAsync(out_pairs_host, d_draft_pairs_, static_cast<size_t>(M) * sizeof(DraftPair),
                       hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
}

void NemoEngine::SaveGdpSlot(int /*slot*/) {}
void NemoEngine::RestoreGdpSlot(int /*slot*/) {}

bool NemoEngine::SyncPrompt(const std::vector<int32_t>& ids, double* out_us) {
  auto t0 = std::chrono::steady_clock::now();
  if (ids.empty() || ids.size() > opts_.max_context) return false;
  ProfFlush();
  prof_mode_ = 0;
  double prev_ms[kProfPhases];
  uint64_t prev_calls[kProfPhases];
  std::memcpy(prev_ms, prof_ms_[0], sizeof(prev_ms));
  std::memcpy(prev_calls, prof_calls_[0], sizeof(prev_calls));

  // Check common prefix with existing tokens_
  size_t common = 0;
  while (common < tokens_.size() && common < ids.size() && tokens_[common] == ids[common]) {
    ++common;
  }
  if (common < tokens_.size()) {
    // Non-matching suffix: reset (GDP recurrent state cannot rewind arbitrarily without snapshot)
    Reset();
    common = 0;
  }
  if (common == ids.size() && has_logits_) {
    has_cached_sampled_ = false;
    if (out_us) *out_us = 0.0;
    return true;
  }
  if (!EnsureSlotPages(active_slot_, static_cast<int>(ids.size()))) {
    return false;
  }

  size_t start = common;
  while (start < ids.size()) {
    int chunk = static_cast<int>(std::min<size_t>(opts_.max_batch, ids.size() - start));
    bool last_chunk = (start + chunk == ids.size());

    // Save previous chunk's final hidden state before ForwardTrunkChunk overwrites d_x_
    if (HasMtp() && opts_.draft_depth > 0 && has_prev_h_) {
      // Populate blk.40 KV at position (start - 1) using previous trunk h and ids[start]
      ForwardMtpBatch(&ids[start], d_h_last_, 1, static_cast<int>(start - 1), nullptr, false, nullptr);
    }

    ForwardTrunkChunk(ids.data() + start, chunk, static_cast<int>(start),
                      last_chunk, chunk - 1);

    // Populate blk.40 KV for intra-chunk pairs (t -> t+1) using trunk hidden states in d_x_[0..chunk-2]
    if (HasMtp() && opts_.draft_depth > 0 && chunk > 1) {
      (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                           static_cast<size_t>(chunk - 1) * cfg_.n_embd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_);
      ForwardMtpBatch(ids.data() + start + 1, d_h_prev_chunk_, chunk - 1,
                      static_cast<int>(start), nullptr, false, nullptr);
    }
    has_prev_h_ = true;
    start += chunk;
  }
  if (last_lm_head_used_screen_ && head_sc_.rough != nullptr) {
    draft_prior_dev_ = head_sc_.rough;
  } else {
    (void)hipMemcpyAsync(d_logits_batch_, d_logits_, cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    draft_prior_dev_ = d_logits_batch_;
  }
  (void)hipStreamSynchronize(stream_);
  int eval_toks = static_cast<int>(ids.size() - common);
  tokens_ = ids;
  pos_ = static_cast<int>(ids.size());
  turn_gen_start_ = tokens_.size();
  has_logits_ = true;
  has_cached_sampled_ = false;
  if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slots_.size())) {
    auto& lu = slots_[active_slot_].lookup;
    if (lu.Size() < tokens_.size()) {
      lu.Append(tokens_.data() + lu.Size(), tokens_.size() - lu.Size());
    } else if (lu.Size() > tokens_.size()) {
      lu.Rebuild(tokens_);
    }
    slots_[active_slot_].lookup_streak = 0;
  }
  if (active_slot_ == compact_ctx_slot_) compact_ctx_slot_ = -1;
  SaveActiveSlotMeta();

  auto t1 = std::chrono::steady_clock::now();
  double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  if (out_us) *out_us = elapsed_us;
  ProfFlush();
  if (prof_enabled_ && eval_toks > 0) {
    ProfDump("PREFILL", 0, eval_toks, elapsed_us / 1000.0, prev_ms, prev_calls);
  }
  return true;
}

int NemoEngine::AppendTokensChunk(int slot_id, const int32_t* ids, int n_ids,
                                  bool compute_logits, double* out_us) {
  auto t0 = std::chrono::steady_clock::now();
  if (!SelectSlot(slot_id)) return -1;
  if (n_ids < 0) return -1;
  if (pos_ + n_ids > static_cast<int>(opts_.max_context)) return -1;
  if (n_ids == 0) {
    if (out_us) *out_us = 0.0;
    return 0;
  }
  if (!EnsureSlotPages(slot_id, pos_ + n_ids)) {
    return -3;  // POOL_FULL
  }

  int offset = 0;
  while (offset < n_ids) {
    int chunk = std::min<int>(static_cast<int>(opts_.max_batch), n_ids - offset);
    bool last_chunk = (offset + chunk == n_ids);
    int cur_pos = pos_ + offset;

    if (HasMtp() && opts_.draft_depth > 0 && has_prev_h_ && cur_pos > 0) {
      ForwardMtpBatch(&ids[offset], d_h_last_, 1, cur_pos - 1, nullptr, false, nullptr);
    }

    ForwardTrunkChunk(ids + offset, chunk, cur_pos, last_chunk && compute_logits, chunk - 1);

    if (HasMtp() && opts_.draft_depth > 0 && chunk > 1) {
      (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                           static_cast<size_t>(chunk - 1) * cfg_.n_embd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_);
      ForwardMtpBatch(ids + offset + 1, d_h_prev_chunk_, chunk - 1,
                      cur_pos, nullptr, false, nullptr);
    }
    has_prev_h_ = true;
    offset += chunk;
  }

  if (compute_logits) {
    if (last_lm_head_used_screen_ && head_sc_.rough != nullptr) {
      draft_prior_dev_ = head_sc_.rough;
    } else {
      (void)hipMemcpyAsync(d_logits_batch_, d_logits_, cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      draft_prior_dev_ = d_logits_batch_;
    }
  }
  (void)hipStreamSynchronize(stream_);
  tokens_.insert(tokens_.end(), ids, ids + n_ids);
  pos_ += n_ids;
  if (compute_logits) {
    turn_gen_start_ = tokens_.size();
    has_logits_ = true;
    has_cached_sampled_ = false;
  }
  if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slots_.size())) {
    slots_[active_slot_].lookup.Append(ids, static_cast<size_t>(n_ids));
    if (compute_logits) slots_[active_slot_].lookup_streak = 0;
  }
  if (active_slot_ == compact_ctx_slot_) compact_ctx_slot_ = -1;
  SaveActiveSlotMeta();
  if (out_us) {
    *out_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  return 0;
}

bool NemoEngine::EvalToken(int32_t tok) {
  if (pos_ >= static_cast<int>(opts_.max_context)) return false;
  if (!EnsureSlotPages(active_slot_, pos_ + 1)) return false;
  ForwardTrunkChunk(&tok, 1, pos_, true, 0);
  (void)hipStreamSynchronize(stream_);
  tokens_.push_back(tok);
  ++pos_;
  has_logits_ = true;
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slots_.size())) {
    slots_[active_slot_].lookup.AppendOne(tok);
    slots_[active_slot_].lookup_streak = 0;
  }
  AppendCompactCtxTokens(&tok, 1);
  SaveActiveSlotMeta();
  return true;
}

int32_t NemoEngine::ArgmaxCurrentLogits() {
  int32_t tok = 0;
  LaunchArgmax(d_logits_, d_argmax_vals_, d_argmax_ids_, d_argmax_, cfg_.n_vocab, stream_);
  (void)hipMemcpyAsync(&tok, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return tok;
}

bool NemoEngine::CopyLogits(std::vector<float>& out) {
  if (!has_logits_) return false;
  out.resize(cfg_.n_vocab);
  return hipMemcpy(out.data(), d_logits_, cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
}

namespace {

// Two-branch confidence-gated speculative tree planner (Portions adapted from Crucible tree.h, Apache-2.0).
struct TreeWindow {
  int32_t  tokens[kTreeMaxRows]{};
  int      count = 1;
  TreeFork fork{};
  void Add(int parent, int32_t id) {
    if (parent != count - 1) fork.branched = true;
    fork.parent[count] = static_cast<int8_t>(parent);
    tokens[count++] = id;
  }
  void Append(int32_t id) { Add(count - 1, id); }
};

template <class ProposeOne, class ProposePair>
TreeWindow PlanTree2(int32_t root, ProposeOne propose_one, ProposePair propose_pair,
                     int depth, int budget, bool allow_pair) {
  TreeWindow w;
  w.tokens[0] = root;
  budget = std::min(budget, kTreeMaxRows);
  depth  = std::min({depth, kTreeDepth, budget - 1});
  if (depth < 1) return w;

  const DraftPair a = propose_one(0, root);
  // Q8_0-tuned reach thresholds (30 ms trunk vs ~1 ms draft -> deeper chains & 2-branch rescue pay off down to ~12-15%!)
  constexpr float kFirst = 0.12f, kExtend = 0.22f, kExtra = 0.10f, kExtraWide = 0.14f, kAltDraft = 0.15f;
  if (a.first < 0 || a.primary < kFirst) return w;
  w.Append(a.first);

  const bool want_b1 = (depth >= 2 && a.primary >= kExtend);
  const bool want_b2 = (allow_pair && want_b1 && budget >= 5 && a.second >= 0 && a.alternate >= kAltDraft);
  DraftPair b1{}, b2{};
  if (want_b2) {
    auto p = propose_pair(a.first, a.second);
    b1 = p.first;
    b2 = p.second;
  } else if (want_b1) {
    b1 = propose_one(1, a.first);
  }

  float path = a.primary * b1.primary;
  if (b1.first < 0 || path < kExtra) {
    if (w.count < budget && a.second >= 0 && a.alternate >= kFirst) {
      const int alt_row = w.count;
      w.Add(0, a.second);
      if (w.count < budget && want_b2 && b2.first >= 0 && a.alternate * b2.primary >= kExtra) {
        w.Add(alt_row, b2.first);
      }
    }
    return w;
  }
  w.Append(b1.first);

  const float p_alt1 = (a.second >= 0) ? a.alternate : 0.0f;
  const float p_alt2 = (b1.second >= 0) ? (a.primary * b1.alternate) : 0.0f;
  const float p_d2b  = (want_b2 && b2.first >= 0) ? (a.alternate * b2.primary) : 0.0f;
  const float side   = std::max(p_alt1, p_alt2);

  for (int j = 2; j < depth && path >= kExtend; ++j) {
    const bool last = (w.count + 1 == budget);
    if (last && path * 0.5f < side) break;
    const float floor_p = (w.count >= 4) ? kExtraWide : kExtra;
    const DraftPair next = propose_one(j, w.tokens[w.count - 1]);
    path *= next.primary;
    if (next.first < 0 || path < floor_p || (last && path < side)) break;
    w.Append(next.first);
  }

  const int branch_cap = std::min(budget, depth > 3 ? budget : 6);
  auto bar = [&]() { return (w.count >= 6) ? 0.20f : ((w.count >= 4) ? kExtraWide : kExtra); };
  int alt1_row = -1;
  auto try_alt1 = [&]() {
    if (alt1_row < 0 && w.count < branch_cap && a.second >= 0 && p_alt1 >= bar()) {
      alt1_row = w.count;
      w.Add(0, a.second);
    }
  };
  auto try_alt2 = [&]() {
    if (w.count < branch_cap && b1.second >= 0 && p_alt2 >= bar()) w.Add(1, b1.second);
  };
  auto try_d2b = [&]() {
    if (alt1_row >= 0 && w.count < branch_cap && want_b2 && b2.first >= 0 && p_d2b >= bar()) {
      w.Add(alt1_row, b2.first);
    }
  };

  if (p_alt1 >= p_alt2) {
    try_alt1();
    if (p_d2b >= p_alt2) { try_d2b(); try_alt2(); }
    else { try_alt2(); try_d2b(); }
  } else {
    try_alt2();
    try_alt1();
    try_d2b();
  }
  return w;
}

bool UsePromptLookup() {
  static const bool enabled = []() {
    const char* v = std::getenv("TOBU_NEMO_LOOKUP");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

bool UseAdaptiveTree() {
  static const bool enabled = []() {
    const char* v = std::getenv("TOBU_NEMO_ADAPTIVE_TREE");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

template <class ProposeOne, class ProposePair>
TreeWindow PlanAdaptiveTree(int32_t root, ProposeOne propose_one, ProposePair propose_pair,
                            ProbDeciles& dec, const LookupMatch& lm, int lookup_streak,
                            int max_depth, int budget, int ctx, bool allow_pair,
                            AdaptivePlanMeta& meta, bool& skipped_mtp_draft) {
  meta = AdaptivePlanMeta{};
  skipped_mtp_draft = false;
  TreeWindow w;
  w.tokens[0] = root;
  budget = std::max(1, std::min(budget, kTreeMaxRows));
  max_depth = std::max(0, std::min({max_depth, kTreeMaxRows - 1, budget - 1}));
  if (max_depth < 1 || budget < 2) return w;

  // 0) Optional skip-draft when sustained acceptance is below 1-row vs 2-row break-even
  //    and no strong prompt-lookup match is active.
  if (lm.match_len < 4 && dec.ShouldSkipDraft(ctx)) {
    skipped_mtp_draft = true;
    return w;
  }

  constexpr size_t kMaxPoolNodes = 28;
  std::vector<CandNode> pool;
  pool.reserve(kMaxPoolNodes);
  pool.push_back(CandNode{-1, root, 1.0f, 1.0f, 0, 0, 0});

  auto find_or_add = [&](int parent, int32_t tok, float reach, float raw_conf,
                         uint8_t is_mtp, uint8_t is_alt) -> int {
    for (int i = 1; i < static_cast<int>(pool.size()); ++i) {
      if (pool[i].parent == parent && pool[i].tok == tok) {
        if (reach > pool[i].reach) pool[i].reach = reach;
        return i;
      }
    }
    if (pool.size() >= kMaxPoolNodes) return -1;
    CandNode cn;
    cn.parent = parent;
    cn.tok = tok;
    cn.reach = reach;
    cn.raw_conf = raw_conf;
    cn.is_mtp = is_mtp;
    cn.is_alt = is_alt;
    cn.depth = static_cast<uint8_t>(pool[parent].depth + 1);
    pool.push_back(cn);
    return static_cast<int>(pool.size()) - 1;
  };

  // 1) Root draft (step 0) — preserve PlanTree2's proven kFirst=0.12 floor so short low-acceptance
  //    replies never discard a paid step-0 draft unless a.primary < 0.12.
  float draft_ms = VerifyCostModel::kDraftOneMs;
  const DraftPair a = propose_one(0, root);
  meta.ran_step0_mtp = true;
  meta.step0_raw_conf = a.primary;
  meta.step0_tok = a.first;
  if (a.first < 0 || a.primary < 0.12f) return w;

  const float p0 = dec.CalPrimary(a.primary);
  const float pa0 = (a.second >= 0 && a.second != a.first) ? dec.CalAlt(a.alternate) : 0.0f;

  int r_a1 = find_or_add(0, a.first, p0, a.primary, 1, 0);
  int r_a2 = -1;
  if (a.second >= 0 && a.second != a.first && a.alternate >= 0.08f) {
    r_a2 = find_or_add(0, a.second, pa0, a.alternate, 1, 1);
  }

  // 2) Step 1 (optional pair for a.first + a.second) — preserve PlanTree2's proven kExtend=0.22
  //    and kAltDraft=0.15 pair-rescue thresholds for ambiguous prose!
  int spine_idx = r_a1;
  float spine_reach = p0;
  float last_cal_p = p0;
  bool did_step1 = false;
  if (r_a1 >= 0 && max_depth >= 2 && a.primary >= 0.22f) {
    did_step1 = true;
    const bool want_pair = allow_pair && r_a2 >= 0 && budget >= 5 && a.alternate >= 0.15f;
    DraftPair b1{}, b2{};
    if (want_pair) {
      draft_ms += VerifyCostModel::kDraftPairMs;
      auto pr = propose_pair(a.first, a.second);
      b1 = pr.first;
      b2 = pr.second;
    } else {
      draft_ms += VerifyCostModel::kDraftOneMs;
      b1 = propose_one(1, a.first);
    }

    if (b1.first >= 0) {
      const float p1 = dec.CalPrimary(b1.primary);
      spine_reach = p0 * p1;
      last_cal_p = p1;
      spine_idx = find_or_add(r_a1, b1.first, spine_reach, b1.primary, 1, 0);
      if (b1.second >= 0 && b1.second != b1.first && b1.alternate >= 0.08f) {
        const float pa1 = dec.CalAlt(b1.alternate);
        if (p0 * pa1 > 0.02f) find_or_add(r_a1, b1.second, p0 * pa1, b1.alternate, 1, 1);
      }
    } else {
      spine_idx = -1;
    }
    if (want_pair && b2.first >= 0) {
      const float pb2 = dec.CalPrimary(b2.primary);
      if (pa0 * pb2 > 0.02f) find_or_add(r_a2, b2.first, pa0 * pb2, b2.primary, 1, 0);
    }
  }

  // 3) Dynamic spine extension: step j = 2 (depth 3, PlanTree2-parity) and j = 3..max_depth-1
  //    (depth 4..7 ONLY when calibrated reach beats marginal verify+draft cost with depth conservatism).
  if (did_step1 && spine_idx >= 0) {
    for (int j = 2; j < max_depth && spine_idx >= 0; ++j) {
      if (j == 2) {
        if (spine_reach < 0.20f) break;
      } else {
        // Past depth 3: require strong calibrated spine reach and positive marginal E[tok]/ms gain.
        const float depth_discount = 0.90f;
        const float est_next = std::max(0.45f, std::min(0.90f, last_cal_p * depth_discount));
        if (spine_reach < 0.30f ||
            !WorthDraftingMore(pool, spine_idx, spine_reach * est_next, budget, ctx,
                               draft_ms, VerifyCostModel::kDraftOneMs)) {
          break;
        }
      }
      draft_ms += VerifyCostModel::kDraftOneMs;
      const DraftPair nxt = propose_one(j, pool[spine_idx].tok);
      if (nxt.first < 0) break;
      const float pj = dec.CalPrimary(nxt.primary);
      const float prev_reach = spine_reach;
      spine_reach *= pj;
      last_cal_p = pj;
      const int next_idx = find_or_add(spine_idx, nxt.first, spine_reach, nxt.primary, 1, 0);
      if (nxt.second >= 0 && nxt.second != nxt.first && j == 2) {
        const float paj = dec.CalAlt(nxt.alternate);
        if (prev_reach * paj > 0.04f) {
          find_or_add(spine_idx, nxt.second, prev_reach * paj, nxt.alternate, 1, 1);
        }
      }
      spine_idx = next_idx;
    }
  }

  // 4) Merge prompt-lookup candidates into the same cost-optimal pool (prevents cold-graft bloat!).
  if (lm.match_len >= 3 && lm.cand_len > 0) {
    const float base_lu_p = (lm.match_len >= 5) ? 0.90f : ((lm.match_len == 4) ? 0.80f : 0.65f);
    int cur_p = 0;
    float cur_r = 1.0f;
    bool diverged = false;
    for (int k = 0; k < lm.cand_len; ++k) {
      int32_t ltok = lm.cands[k];
      int match_child = -1;
      float sib_sum = 0.0f;
      for (int i = 1; i < static_cast<int>(pool.size()); ++i) {
        if (pool[i].parent == cur_p) {
          sib_sum += pool[i].reach;
          if (pool[i].tok == ltok) match_child = i;
        }
      }
      if (match_child >= 0) {
        const float boost = cur_r * std::min(0.96f, base_lu_p + 0.06f);
        if (boost > pool[match_child].reach) pool[match_child].reach = boost;
        cur_p = match_child;
        cur_r = pool[match_child].reach;
        continue;
      }
      if (!diverged && sib_sum > 0.0f) {
        if (lm.match_len < 4 && lookup_streak == 0) break;
        const float rem_mass = std::max(0.0f, cur_r - sib_sum);
        cur_r = rem_mass * base_lu_p;
        diverged = true;
      } else {
        if (k == 0 && lm.match_len < 4) break;
        const float step_p = std::max(0.40f, base_lu_p * std::pow(0.94f, static_cast<float>(k)));
        cur_r *= step_p;
      }
      if (cur_r < 0.04f) break;
      const int nr = find_or_add(cur_p, ltok, cur_r, 0.0f, 0, 0);
      if (nr < 0) break;
      cur_p = nr;
    }
  }

  // 5) Exact cost-optimal subtree selection maximizing (1 + sum r_i) / (T_verify(|S|, ctx) + draft_ms).
  //    Keep min_rows=2 once a.primary >= 0.12 so short low-acceptance replies never discard a paid
  //    draft due to the r=1->r=2 cliff unless sustained low acceptance is empirically confirmed.
  const int min_rows = (dec.Rounds() >= 16 && dec.Step0Ema() < 0.20f) ? 1 : 2;
  std::vector<int> sel;
  SelectOptimalSubtree(pool, budget, ctx, draft_ms, sel, min_rows);
  if (sel.size() <= 1) return w;

  int pool_to_row[32];
  for (int& x : pool_to_row) x = -1;
  pool_to_row[0] = 0;
  for (size_t i = 1; i < sel.size(); ++i) {
    const int pidx = sel[i];
    const int prow = pool_to_row[pool[pidx].parent];
    if (prow < 0 || w.count >= budget) continue;
    const int row = w.count;
    w.Add(prow, pool[pidx].tok);
    pool_to_row[pidx] = row;
    meta.nodes[row] = AdaptiveNodeMeta{pool[pidx].raw_conf, pool[pidx].is_mtp, pool[pidx].is_alt};
  }
  return w;
}

// Merge clean-room n-gram prompt-lookup continuations into an MTP TreeWindow (kTreeMaxRows=8).
// Returns number of newly appended draft nodes.
int MergeLookupIntoTree(TreeWindow& w, const LookupMatch& lm, int tree_budget, int lookup_streak) {
  if (lm.match_len < 3 || lm.cand_len <= 0 || w.count >= tree_budget) return 0;
  int added = 0;
  int cur = 0;
  for (int k = 0; k < lm.cand_len && w.count < tree_budget; ++k) {
    int32_t tok = lm.cands[k];
    int existing = -1;
    bool has_any_child = false;
    for (int r = cur + 1; r < w.count; ++r) {
      if (w.fork.Parent(r) == cur) {
        has_any_child = true;
        if (w.tokens[r] == tok) {
          existing = r;
          break;
        }
      }
    }
    if (existing >= 0) {
      cur = existing;
      continue;
    }
    if (!has_any_child) {
      // Free spine extension past MTP leaf (or root when match_len >= 4).
      if (k == 0 && lm.match_len < 4) break;
      for (int j = k; j < lm.cand_len && w.count < tree_budget; ++j) {
        int nr = w.count;
        w.Add(cur, lm.cands[j]);
        cur = nr;
        ++added;
      }
      break;
    }
    // Divergence graft: MTP proposed a different token at cur; graft lookup branch on strong matches.
    if (lm.match_len >= 4) {
      const int max_graft = (k >= 1 || lookup_streak >= 1 || lm.match_len >= 5)
                                ? (tree_budget - w.count)
                                : std::min(3, tree_budget - w.count);
      for (int j = k, g = 0; j < lm.cand_len && g < max_graft && w.count < tree_budget; ++j, ++g) {
        int nr = w.count;
        w.Add(cur, lm.cands[j]);
        cur = nr;
        ++added;
      }
    }
    break;
  }
  return added;
}

void UpdateLookupStreak(int& streak, const LookupMatch& lm, const int32_t* committed_ids,
                        int depth_acc, bool skipped_mtp) {
  int matched = 0;
  while (matched < depth_acc && matched < lm.cand_len && committed_ids[1 + matched] == lm.cands[matched]) {
    ++matched;
  }
  if ((lm.match_len >= 3 && matched >= 3) || (skipped_mtp && matched >= 2)) {
    streak = std::min(streak + 1, 8);
  } else {
    streak = 0;
  }
}

}  // namespace

StepStats NemoEngine::DecodeGreedy(int max_tokens, int draft_depth_override) {
  StepStats st;
  auto t0 = std::chrono::steady_clock::now();
  if (!has_logits_ || max_tokens <= 0) return st;
  ProfFlush();
  prof_mode_ = 1;
  double prev_ms[kProfPhases];
  uint64_t prev_calls[kProfPhases];
  std::memcpy(prev_ms, prof_ms_[1], sizeof(prev_ms));
  std::memcpy(prev_calls, prof_calls_[1], sizeof(prev_calls));

  int depth = (draft_depth_override >= 0) ? draft_depth_override : opts_.draft_depth;
  if (!HasMtp()) depth = 0;
  depth = std::max(0, std::min(kTreeDepth, depth));

  bool has_cached_next = false;
  int32_t cached_next_tok = 0;

  while (static_cast<int>(st.tokens.size()) < max_tokens && pos_ < static_cast<int>(opts_.max_context)) {
    ++st.cycles;
    ++total_cycles_;

    if (depth == 0) {
      int32_t next_tok = ArgmaxCurrentLogits();
      st.tokens.push_back(next_tok);
      if (next_tok == cfg_.eos_token_id) {
        st.stopped = true;
        break;
      }
      if (static_cast<int>(st.tokens.size()) >= max_tokens || pos_ >= static_cast<int>(opts_.max_context)) {
        break;
      }
      ForwardTrunkChunk(&next_tok, 1, pos_, true, 0, false, /*screen_logits=*/true, 0.0);
      (void)hipStreamSynchronize(stream_);
      tokens_.push_back(next_tok);
      slots_[active_slot_].lookup.AppendOne(next_tok);
      ++pos_;
      continue;
    }

    // Zero-Replay Multi-Column Speculative Decode with built-in MTP (depth 1..3)!
    int32_t first_tok = has_cached_next ? cached_next_tok : ArgmaxCurrentLogits();
    has_cached_next = false;
    st.tokens.push_back(first_tok);
    if (first_tok == cfg_.eos_token_id) {
      st.stopped = true;
      break;
    }
    int rem = std::min(depth, max_tokens - static_cast<int>(st.tokens.size()));
    rem = std::min(rem, static_cast<int>(opts_.max_context) - pos_ - 1);
    if (rem <= 0) {
      ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, false, /*screen_logits=*/true, 0.0);
      (void)hipStreamSynchronize(stream_);
      tokens_.push_back(first_tok);
      slots_[active_slot_].lookup.AppendOne(first_tok);
      ++pos_;
      break;
    }

    // Confidence-gated 2-branch speculative tree (PlanTree2) when depth >= 3 (TOBU_NEMO_TREE=0 forces linear)!
    static const bool use_tree = []() {
      const char* v = std::getenv("TOBU_NEMO_TREE");
      return !(v != nullptr && std::strcmp(v, "0") == 0);
    }();
    const int ctx_left = static_cast<int>(opts_.max_context) - pos_;
    if (use_tree && depth >= 3 && rem >= 2 && ctx_left >= 2) {
      bool paired_step1 = false;
      auto propose_one = [&](int step, int32_t tok) -> DraftPair {
        const float* h_in = (step == 0) ? d_h_last_
                                        : ((step == 2 && paired_step1) ? d_h_mtp_pair_ : d_h_mtp_);
        ++st.drafted;
        ++total_drafted_;
        return ProposeDraftOne(step, tok, h_in, pos_ - 1 + step, d_h_mtp_);
      };
      auto propose_pair = [&](int32_t t0, int32_t t1) -> std::pair<DraftPair, DraftPair> {
        paired_step1 = true;
        st.drafted += 2;
        total_drafted_ += 2;
        return ProposeDraftPair(t0, t1, d_h_mtp_, pos_, d_h_mtp_pair_);
      };
      const int max_extra = max_tokens - static_cast<int>(st.tokens.size());
      const int tree_budget = std::min({ctx_left, kTreeMaxRows, 1 + max_extra});
      const int budget = std::min({ctx_left, TreeRows(rem), kTreeMaxRows});
      const bool allow_pair = (ctx_left >= 3);
      auto& sl_cur = slots_[active_slot_];
      LookupMatch lm{};
      if (UsePromptLookup() && tree_budget >= 2) {
        lm = sl_cur.lookup.Query(first_tok, std::min(kTreeMaxRows - 1, tree_budget - 1), cfg_.eos_token_id);
      }
      TreeWindow w;
      AdaptivePlanMeta plan_meta{};
      bool skipped_mtp_draft = false;
      if (lm.match_len >= 5 && lm.cand_len >= 4 && sl_cur.lookup_streak >= 1 && tree_budget >= 5) {
        // Confirmed copy-streak fast path: verify up to 7 lookup tokens directly with 0 ms MTP draft!
        w.tokens[0] = first_tok;
        const int take = std::min(lm.cand_len, tree_budget - 1);
        for (int k = 0; k < take; ++k) w.Append(lm.cands[k]);
        st.drafted += static_cast<uint64_t>(take);
        total_drafted_ += static_cast<uint64_t>(take);
        skipped_mtp_draft = true;
      } else if (UseAdaptiveTree()) {
        const int cap_d = (split_r9700_ && draft_depth_override > 0) ? draft_depth_override : (kTreeMaxRows - 1);
        const int adapt_depth = mtp_cap_depth_
            ? std::min({rem, kTreeMaxRows - 1, max_extra, ctx_left - 1})
            : std::min({cap_d, kTreeMaxRows - 1, max_extra, ctx_left - 1});
        w = PlanAdaptiveTree(first_tok, propose_one, propose_pair, sl_cur.deciles, lm,
                             sl_cur.lookup_streak, adapt_depth, tree_budget, pos_,
                             allow_pair, plan_meta, skipped_mtp_draft);
      } else {
        w = PlanTree2(first_tok, propose_one, propose_pair, rem, budget, allow_pair);
        if (lm.match_len >= 3 && lm.cand_len > 0) {
          int lu_add = MergeLookupIntoTree(w, lm, tree_budget, sl_cur.lookup_streak);
          st.drafted += static_cast<uint64_t>(lu_add);
          total_drafted_ += static_cast<uint64_t>(lu_add);
        }
      }

      if (w.count == 1) {
        if (skipped_mtp_draft && has_prev_h_ && pos_ > 0) {
          ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
        }
        ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, /*save_rb_slots=*/false, /*screen_logits=*/true, 0.0);
        cached_next_tok = ArgmaxCurrentLogits();
        has_cached_next = true;
        if (UseAdaptiveTree() && plan_meta.ran_step0_mtp && plan_meta.step0_tok >= 0) {
          const bool hit0 = (cached_next_tok == plan_meta.step0_tok);
          sl_cur.deciles.ObserveStep0(hit0);
          sl_cur.deciles.ObservePrimary(plan_meta.step0_raw_conf, hit0);
        }
        draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr) ? head_sc_.rough : d_logits_;
        tokens_.push_back(first_tok);
        sl_cur.lookup.AppendOne(first_tok);
        sl_cur.lookup_streak = 0;
        AppendCompactCtxTokens(&first_tok, 1);
        ++pos_;
        continue;
      }

      // If MTP draft was skipped on a lookup copy streak, keep blk.40 KV exact at pos_ - 1 (~0.06 ms keys-only).
      if (skipped_mtp_draft && has_prev_h_ && pos_ > 0) {
        ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
      }

      // Batched trunk verification with exact TreeFork masking & zero-copy GDP snapshots!
      (void)hipMemcpyAsync(d_verify_ids_, w.tokens, static_cast<size_t>(w.count) * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream_);
      ForwardTrunkChunkDev(d_verify_ids_, w.count, pos_, false, 0, /*save_rb_slots=*/true,
                           /*embeds_ready=*/false, false, 0.0, w.fork);
      {
        ProfScope ps_mc(this, ProfPhase::MEMCPY_OTHER);
        (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                             static_cast<size_t>(w.count) * cfg_.n_embd * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_);
      }
      int32_t preds[kTreeMaxRows] = {};
      {
        ProfScope ps_lh(this, ProfPhase::LM_HEAD);
        RunLmHead(d_h_prev_chunk_, has_legacy_q8_1_ ? d_x_q8_ : nullptr, &d_x_pq8_, w.count, d_logits_batch_,
                  /*use_screen=*/true, 0.0);
        for (int k = 0; k < w.count; ++k) {
          LaunchArgmax(d_logits_batch_ + static_cast<size_t>(k) * cfg_.n_vocab,
                       d_argmax_vals_, d_argmax_ids_, d_argmax_ + k, cfg_.n_vocab, stream_);
        }
        (void)hipMemcpyAsync(preds, d_argmax_, static_cast<size_t>(w.count) * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
      }

      // Exact greedy tree walk along w.fork (100% lossless vs AR d=0!)
      int cur = 0;
      int depth_acc = 0;
      int8_t accepted_rows[kTreeMaxRows]{};
      accepted_rows[0] = 0;
      while (depth_acc < max_extra) {
        int32_t pred = preds[cur];
        int child = -1;
        for (int r = cur + 1; r < w.count; ++r) {
          if (w.fork.Parent(r) == cur && w.tokens[r] == pred) {
            child = r;
            break;
          }
        }
        if (child < 0) break;
        ++depth_acc;
        accepted_rows[depth_acc] = static_cast<int8_t>(child);
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(pred);
        cur = child;
        if (pred == cfg_.eos_token_id) {
          st.stopped = true;
          break;
        }
      }


      cached_next_tok = preds[cur];
      has_cached_next = !st.stopped;

      // Compact off-spine KV/DSA rows and hidden states in topological order (src >= d always!)
      int32_t committed_ids[kTreeMaxRows]{};
      committed_ids[0] = w.tokens[0];
      {
        ProfScope ps_mc(this, ProfPhase::MEMCPY_OTHER);
        (void)hipMemcpyAsync(d_h_last_, d_h_prev_chunk_ + static_cast<size_t>(cur) * cfg_.n_embd,
                             cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
        (void)hipMemcpyAsync(d_logits_, d_logits_batch_ + static_cast<size_t>(cur) * cfg_.n_vocab,
                             cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
        for (int d = 1; d <= depth_acc; ++d) {
          int src = static_cast<int>(accepted_rows[d]);
          committed_ids[d] = w.tokens[src];
          if (src != d) {
            for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
              if (!layers_[il].is_recr) {
                int ai = layers_[il].attn_idx;
                LaunchKvCopyRow(kv_k_[ai], kv_v_[ai], idx_k_[ai], pos_ + d, pos_ + src,
                                cfg_.head_dim, cfg_.indexer_head_dim, stream_, d_page_table_);
              }
            }
            (void)hipMemcpyAsync(d_h_prev_chunk_ + static_cast<size_t>(d) * cfg_.n_embd,
                                 d_h_prev_chunk_ + static_cast<size_t>(src) * cfg_.n_embd,
                                 cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
          }
        }
      }
      draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr)
                             ? (head_sc_.rough + static_cast<size_t>(cur) * cfg_.n_vocab)
                             : d_logits_;

      // Zero-copy GDP bank commit along w.fork!
      gdp_map_.Commit(depth_acc + 1, cur, w.fork);

      // Catch up blk.40 KV on the exact compacted accepted path
      if (depth_acc > 0 && !st.stopped) {
        ForwardMtpBatch(&committed_ids[1], d_h_prev_chunk_, depth_acc, pos_, nullptr, false, nullptr);
      }

      for (int d = 0; d <= depth_acc; ++d) tokens_.push_back(committed_ids[d]);
      sl_cur.lookup.Append(committed_ids, static_cast<size_t>(depth_acc + 1));
      UpdateLookupStreak(sl_cur.lookup_streak, lm, committed_ids, depth_acc, skipped_mtp_draft);
      if (UseAdaptiveTree()) {
        UpdateDecilesAfterVerify(sl_cur.deciles, plan_meta, accepted_rows, committed_ids,
                                 depth_acc, preds[cur], w.tokens, w.fork, w.count);
      }
      AppendCompactCtxTokens(committed_ids, depth_acc + 1);
      pos_ += depth_acc + 1;
      if (st.stopped) break;
      continue;
    }

    // 1) Zero-sync GPU-side drafting of `rem` tokens into d_verify_ids_[1..rem]!
    int nv = 1 + rem;
    (void)hipMemcpyAsync(d_verify_ids_, &first_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_);
    (void)hipMemcpyAsync(d_h_mtp_, d_h_last_, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    for (int k = 0; k < rem; ++k) {
      ForwardMtpStepDev(d_verify_ids_ + k, d_h_mtp_, pos_ - 1 + k, d_h_mtp_, d_verify_ids_ + k + 1);
      ++st.drafted;
      ++total_drafted_;
    }

    // 2) Multi-column batched trunk verification directly from d_verify_ids_[0..nv-1] (0 syncs so far!)
    ForwardTrunkChunkDev(d_verify_ids_, nv, pos_, false, 0, /*save_rb_slots=*/true);

    // Save trunk hidden states of all `nv` verified tokens in d_h_prev_chunk_
    {
      ProfScope ps_mc(this, ProfPhase::MEMCPY_OTHER);
      (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                           static_cast<size_t>(nv) * cfg_.n_embd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_);
    }

    // 3) Single multi-column lm_head call over ALL `nv` tokens + ONE single D2H sync for draft IDs & preds!
    int32_t verify_ids[kTreeMaxRows] = {};
    int32_t preds[kTreeMaxRows] = {};
    {
      ProfScope ps_lh(this, ProfPhase::LM_HEAD);
      RunLmHead(d_h_prev_chunk_, has_legacy_q8_1_ ? d_x_q8_ : nullptr, &d_x_pq8_, nv, d_logits_batch_,
                /*use_screen=*/true, 0.0);
      for (int k = 0; k < nv; ++k) {
        LaunchArgmax(d_logits_batch_ + static_cast<size_t>(k) * cfg_.n_vocab,
                     d_argmax_vals_, d_argmax_ids_, d_argmax_ + k, cfg_.n_vocab, stream_);
      }
      (void)hipMemcpyAsync(verify_ids, d_verify_ids_, static_cast<size_t>(nv) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipMemcpyAsync(preds, d_argmax_, static_cast<size_t>(nv) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    }

    int n_accept = 0;
    for (int k = 0; k < rem; ++k) {
      if (preds[k] == verify_ids[k + 1]) {
        ++n_accept;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(preds[k]);
        if (preds[k] == cfg_.eos_token_id) {
          st.stopped = true;
          break;
        }
      } else {
        break;
      }
    }

    int committed = 1 + n_accept;  // 1 .. nv
    int win = committed - 1;       // 0 .. nv - 1
    cached_next_tok = preds[win];
    has_cached_next = !st.stopped;

    // Copy winning h_last and winning logits (0.005 ms D2D!)
    {
      ProfScope ps_mc(this, ProfPhase::MEMCPY_OTHER);
      (void)hipMemcpyAsync(d_h_last_, d_h_prev_chunk_ + static_cast<size_t>(win) * cfg_.n_embd,
                           cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      (void)hipMemcpyAsync(d_logits_, d_logits_batch_ + static_cast<size_t>(win) * cfg_.n_vocab,
                           cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    }
    draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr)
                           ? (head_sc_.rough + static_cast<size_t>(win) * cfg_.n_vocab)
                           : d_logits_;

    // Zero-copy GDP bank commit (0 B hipMemcpy — simply swaps 14-byte slot map on host!)
    gdp_map_.Commit(committed, win);

    // Keep blk.40 KV exact for accepted positions using true trunk hidden states (attention-only, ~0.06 ms)
    if (n_accept > 0 && !st.stopped) {
      ForwardMtpBatch(&verify_ids[1], d_h_prev_chunk_, n_accept, pos_, nullptr, false, nullptr);
    }

    for (int k = 0; k < committed; ++k) tokens_.push_back(verify_ids[k]);
    slots_[active_slot_].lookup.Append(verify_ids, static_cast<size_t>(committed));
    pos_ += committed;

    if (st.stopped) break;
  }
  (void)hipStreamSynchronize(stream_);

  auto t1 = std::chrono::steady_clock::now();
  st.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  ProfFlush();
  if (prof_enabled_ && !st.tokens.empty()) {
    ProfDump("DECODE", 1, static_cast<int>(st.tokens.size()), st.elapsed_us / 1000.0, prev_ms, prev_calls);
  }
  return st;
}

namespace {

struct CandProb {
  int32_t id;
  float   p;
};

// Top-k, normalisation and top-p on the tokens above the min_p cutoff (id order).
void FinishFilteredProbs(const SampleParams& sp, int32_t best_id, std::vector<CandProb>& out) {
  if (out.empty()) {
    out.push_back({best_id, 1.0f});
    return;
  }

  // Sort descending by prob if top_k or top_p active
  bool need_sort = (sp.top_k > 0 && static_cast<int>(out.size()) > sp.top_k) ||
                   (sp.top_p > 0.0f && sp.top_p < 0.9999f);
  if (need_sort) {
    std::sort(out.begin(), out.end(), [](const CandProb& a, const CandProb& b) { return a.p > b.p; });
    if (sp.top_k > 0 && static_cast<int>(out.size()) > sp.top_k) {
      out.resize(static_cast<size_t>(sp.top_k));
    }
  }

  double sum = 0.0;
  for (const auto& c : out) sum += c.p;
  if (sum <= 0.0) {
    out.assign({{best_id, 1.0f}});
    return;
  }
  float inv_sum = static_cast<float>(1.0 / sum);
  for (auto& c : out) c.p *= inv_sum;

  if (sp.top_p > 0.0f && sp.top_p < 0.9999f) {
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      cum += out[i].p;
      keep = i + 1;
      if (cum >= static_cast<double>(sp.top_p)) break;
    }
    if (keep < out.size()) {
      out.resize(keep);
      float inv_c = static_cast<float>(1.0 / std::max(cum, 1e-12));
      for (auto& c : out) c.p *= inv_c;
    }
  }
}

// Build exact filtered target distribution (temperature + min_p + top_k + top_p) in <0.15ms!
void BuildFilteredProbs(const float* logits, int vocab, const SampleParams& sp,
                        std::vector<CandProb>& out, int32_t& out_argmax) {
  out.clear();
  float max_l = -1e30f;
  int32_t best_id = 0;
  for (int i = 0; i < vocab; ++i) {
    float v = logits[i];
    if (v > max_l) { max_l = v; best_id = i; }
  }
  out_argmax = best_id;

  float temp = std::max(sp.temperature, 1e-5f);
  float inv_t = 1.0f / temp;
  // Exact logit cutoff for min_p: exp((l - max_l)/T) >= min_p  <=>  l >= max_l + T * log(min_p)
  float cutoff = -1e30f;
  if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
    cutoff = max_l + temp * std::log(sp.min_p);
  } else {
    // Still skip tokens with exp((l - max_l)/T) < 1e-7 (< -16.12) to avoid sorting 262K dead tokens
    cutoff = max_l - 16.5f * temp;
  }

  for (int i = 0; i < vocab; ++i) {
    float v = logits[i];
    if (v >= cutoff) {
      out.push_back({i, std::exp((v - max_l) * inv_t)});
    }
  }
  FinishFilteredProbs(sp, best_id, out);
}

// The same distribution from the GPU's list: tokens in id order, everything above the cutoff is in it.
void BuildFilteredProbsFromPicks(const HeadPick* picks, int n, const SampleParams& sp,
                                 std::vector<CandProb>& out, int32_t& out_argmax) {
  out.clear();
  float max_l = -1e30f;
  int32_t best_id = 0;
  for (int i = 0; i < n; ++i) {
    if (picks[i].score > max_l) { max_l = picks[i].score; best_id = picks[i].id; }
  }
  out_argmax = best_id;
  float temp = std::max(sp.temperature, 1e-5f);
  float inv_t = 1.0f / temp;
  float cutoff = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? (max_l + temp * std::log(sp.min_p)) : (max_l - 16.5f * temp);
  for (int i = 0; i < n; ++i) {
    if (picks[i].score >= cutoff) out.push_back({picks[i].id, std::exp((picks[i].score - max_l) * inv_t)});
  }
  FinishFilteredProbs(sp, best_id, out);
}

int32_t SampleFromCands(const std::vector<CandProb>& cands, std::mt19937_64& rng, int32_t exclude_id = -1) {
  double sum = 0.0;
  for (const auto& c : cands) {
    if (c.id != exclude_id) sum += c.p;
  }
  if (sum <= 0.0) return cands.empty() ? 0 : cands[0].id;
  std::uniform_real_distribution<double> uni(0.0, sum);
  double r = uni(rng);
  double acc = 0.0;
  int32_t last = cands[0].id;
  for (const auto& c : cands) {
    if (c.id == exclude_id) continue;
    last = c.id;
    acc += c.p;
    if (acc >= r) return c.id;
  }
  return last;
}

bool HasPenalties(const SampleParams& sp) {
  return sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f ||
         (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0);
}

// Apply exact OpenAI/gufo presence + frequency (over current turn's generated tokens)
// and multiplicative repeat_penalty (over last repeat_last_n tokens of prompt+generated).
void ApplyPenaltiesToSlice(float* logits, int vocab, const SampleParams& sp,
                           const std::vector<int32_t>& tokens, size_t gen_start,
                           const int32_t* extra, int n_extra) {
  if (!HasPenalties(sp)) return;
  const size_t total = tokens.size() + static_cast<size_t>(n_extra);
  auto tok_at = [&](size_t idx) -> int32_t {
    return (idx < tokens.size()) ? tokens[idx] : extra[idx - tokens.size()];
  };

  if (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0 && total > 0) {
    size_t win = static_cast<size_t>(sp.repeat_last_n);
    size_t beg = (total > win) ? (total - win) : 0;
    std::unordered_map<int32_t, bool> seen;
    seen.reserve(std::min<size_t>(win, total - beg) * 2);
    for (size_t i = beg; i < total; ++i) {
      int32_t tid = tok_at(i);
      if (tid >= 0 && tid < vocab) seen[tid] = true;
    }
    const float rp = sp.repeat_penalty;
    for (const auto& kv : seen) {
      float& l = logits[kv.first];
      l = (l <= 0.0f) ? (l * rp) : (l / rp);
    }
  }

  if ((sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) && gen_start < total) {
    std::unordered_map<int32_t, int> gen_cnt;
    gen_cnt.reserve(std::min<size_t>(total - gen_start, 4096) * 2);
    for (size_t i = gen_start; i < total; ++i) {
      int32_t tid = tok_at(i);
      if (tid >= 0 && tid < vocab) ++gen_cnt[tid];
    }
    for (const auto& kv : gen_cnt) {
      float& l = logits[kv.first];
      l -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(kv.second);
    }
  }
}

// ApplyPenaltiesToSlice for a picked list: screening excludes frequency and repeat penalties, only presence is left.
void ApplyPresenceToPicks(HeadPick* picks, int n, const SampleParams& sp, const std::vector<int32_t>& tokens,
                          size_t gen_start, const int32_t* extra, int n_extra) {
  if (sp.presence_penalty == 0.0f) return;
  std::vector<int32_t> seen(tokens.begin() + static_cast<long>(std::min(gen_start, tokens.size())), tokens.end());
  seen.insert(seen.end(), extra, extra + n_extra);
  std::sort(seen.begin(), seen.end());
  for (int i = 0; i < n; ++i) {
    if (std::binary_search(seen.begin(), seen.end(), picks[i].id)) picks[i].score -= sp.presence_penalty;
  }
}

int32_t ArgmaxPicks(const HeadPick* picks, int n) {
  float best_v = -1e30f;
  int32_t best_id = 0;
  for (int i = 0; i < n; ++i) {
    if (picks[i].score > best_v) { best_v = picks[i].score; best_id = picks[i].id; }
  }
  return best_id;
}

int32_t ArgmaxCpu(const float* logits, int vocab) {
  float best_v = -1e30f;
  int32_t best_id = 0;
  for (int i = 0; i < vocab; ++i) {
    if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
  }
  return best_id;
}

}  // namespace

// How far below the best score a token can lie and still matter to this request. Everything lower is dropped by
// BuildFilteredProbs anyway: min_p there means score >= best + T * ln(min_p), without min_p 16.5 * T. A presence
// penalty moves a score by at most its own size. 0.1 covers the rounding of the filter. Never wider than before.
double NemoEngine::HeadMargin(const SampleParams& sp) const {
  const bool greedy = (sp.temperature <= 1e-5f);
  if (greedy && !HasPenalties(sp)) return 0.0;
  const double pen = std::fabs(static_cast<double>(sp.presence_penalty));
  const double wide = -32.0 - pen;
  if (head_cut_ == 0) return wide;
  const double t = static_cast<double>(sp.temperature);
  const double cut = greedy ? 0.0
      : (sp.min_p > 0.0f && sp.min_p < 1.0f) ? t * std::log(static_cast<double>(sp.min_p)) : -16.5 * t;
  return std::max(wide, cut - pen - 0.1);
}

void NemoEngine::RunVerifyHead(int rows, bool screen, double margin, bool any_sampled, const double* row_margins) {
  static_assert(HeadRowMargins::kRows == kTreeMaxRows);
  for (int r = 0; r < kTreeMaxRows; ++r) head_margins_.m[r] = (row_margins && head_row_cut_ && r < rows) ? row_margins[r] : margin;
  head_ran_pick_ = screen && any_sampled && head_cut_ == 2 &&
                   head_sc_.picks != nullptr && head_picks_host_ != nullptr;
  RunLmHead(d_h_prev_chunk_, has_legacy_q8_1_ ? d_x_q8_ : nullptr, &d_x_pq8_, rows, d_logits_batch_, screen, margin);
  head_ran_pick_ = head_ran_pick_ && last_lm_head_used_screen_;
}

bool NemoEngine::FetchHeadPicks(int rows) {
  head_picks_ok_ = false;
  if (!head_ran_pick_) return false;
  head_ran_pick_ = false;
  const size_t n = (HeadScreenScratch::kPickHead + 2ULL * HeadScreenScratch::kPickCap * static_cast<size_t>(rows)) * sizeof(uint32_t);
  if (hipMemcpyAsync(head_picks_host_, head_sc_.picks, n, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
  if (hipStreamSynchronize(stream_) != hipSuccess) return false;
  std::fill(std::begin(head_row_sorted_), std::end(head_row_sorted_), false);
  bool any = false;
  for (int r = 0; r < rows; ++r) {
    const uint32_t k = head_picks_host_[2 * r + 1];
    head_row_ok_[r] = k > 0 && k <= static_cast<uint32_t>(HeadScreenScratch::kPickCap);  // otherwise the full scores of this row
    if (!head_row_ok_[r] && !head_row_cut_) return false;
    any = any || head_row_ok_[r];
  }
  head_picks_ok_ = any;
  return any;
}

// One row whose list did not fit: only this row travels in full.
float* NemoEngine::HeadRowFull(int row) {
  const size_t vocab = cfg_.n_vocab;
  head_row_full_.resize(vocab);
  (void)hipMemcpyAsync(head_row_full_.data(), d_logits_batch_ + static_cast<size_t>(row) * vocab,
                       vocab * sizeof(float), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return head_row_full_.data();
}

const HeadPick* NemoEngine::HeadRowPicks(int row, int& n) {
  n = 0;
  if (!head_picks_ok_ || !head_row_ok_[row]) return nullptr;
  auto* p = reinterpret_cast<HeadPick*>(head_picks_host_ + HeadScreenScratch::kPickHead) +
            static_cast<size_t>(row) * HeadScreenScratch::kPickCap;
  n = static_cast<int>(head_picks_host_[2 * row + 1]);
  if (!head_row_sorted_[row]) {
    std::sort(p, p + n, [](const HeadPick& a, const HeadPick& b) { return a.id < b.id; });
    head_row_sorted_[row] = true;
  }
  return p;
}

// Scores kept from an earlier answer hold only the tokens that request needed (greedy: just the best).
void NemoEngine::RestoreFullLogits(const SampleParams& sp) {
  if (head_cut_ == 0 || !sp.reseed) return;
  const size_t vocab = cfg_.n_vocab;
  if (std::none_of(host_logits_buf_.begin(), host_logits_buf_.begin() + static_cast<long>(vocab),
                   [](float v) { return v == -INFINITY; })) return;
  head_ran_pick_ = false;
  RunLmHead(d_h_last_, nullptr, nullptr, 1, d_logits_, false);
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
  (void)hipMemcpy(host_logits_buf_.data(), d_logits_, vocab * sizeof(float), hipMemcpyDeviceToHost);
}

StepStats NemoEngine::DecodeCycle(int max_tokens_left, int draft_depth_override, const SampleParams& sp) {
  StepStats st;
  auto t0 = std::chrono::steady_clock::now();
  if (!has_logits_ || max_tokens_left <= 0 || pos_ >= static_cast<int>(opts_.max_context)) return st;

  if (sp.reseed) {
    turn_gen_start_ = tokens_.size();
    if (sp.seed != 0) {
      rng_.seed(sp.seed);
    } else {
      std::random_device rd;
      rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
    }
  }

  int depth = (draft_depth_override >= 0) ? draft_depth_override : opts_.draft_depth;
  if (!HasMtp()) depth = 0;
  depth = std::max(0, std::min(kTreeDepth, depth));

  bool greedy = (sp.temperature <= 1e-5f);
  bool has_pen = HasPenalties(sp);
  ++st.cycles;
  ++total_cycles_;

  const int vocab = static_cast<int>(cfg_.n_vocab);
  std::vector<CandProb> cands;
  int32_t first_tok = 0;

  if (has_cached_sampled_) {
    first_tok = cached_sampled_tok_;
    has_cached_sampled_ = false;
  } else if (greedy && !has_pen) {
    first_tok = ArgmaxCurrentLogits();
  } else {
    host_logits_buf_.resize(static_cast<size_t>(vocab));
    (void)hipMemcpy(host_logits_buf_.data(), d_logits_, static_cast<size_t>(vocab) * sizeof(float), hipMemcpyDeviceToHost);
    RestoreFullLogits(sp);
    if (has_pen) {
      ApplyPenaltiesToSlice(host_logits_buf_.data(), vocab, sp, tokens_, turn_gen_start_, nullptr, 0);
    }
    if (greedy) {
      first_tok = ArgmaxCpu(host_logits_buf_.data(), vocab);
    } else {
      int32_t am = 0;
      BuildFilteredProbs(host_logits_buf_.data(), vocab, sp, cands, am);
      first_tok = SampleFromCands(cands, rng_);
    }
  }

  st.tokens.push_back(first_tok);
  if (first_tok == cfg_.eos_token_id) {
    st.stopped = true;
    st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return st;
  }

  const bool can_screen = (sp.repeat_penalty == 1.0f && sp.frequency_penalty == 0.0f);
  const double screen_margin = HeadMargin(sp);

  // Paged KV check before writing into KV cache: if even +1 token does not fit, cache first_tok & signal POOL_FULL!
  if (!EnsureSlotPages(active_slot_, pos_ + 1)) {
    cached_sampled_tok_ = first_tok;
    has_cached_sampled_ = true;
    SaveActiveSlotMeta();
    st.tokens.clear();
    st.pool_full = true;
    st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return st;
  }

  int rem = std::min(depth, max_tokens_left - 1);
  rem = std::min(rem, static_cast<int>(opts_.max_context) - pos_ - 1);
  if (rem > 0 && !EnsureSlotPages(active_slot_, pos_ + kTreeMaxRows)) {
    // Pool almost full: fall back to 1-token exact step so this slot keeps making progress cleanly
    rem = 0;
  }
  if (rem <= 0) {
    // Advance trunk by 1 token so d_logits_ & d_h_last_ are ready for next call
    if (pos_ < static_cast<int>(opts_.max_context)) {
      if (HasMtp() && opts_.draft_depth > 0 && has_prev_h_) {
        ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
      }
      ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, false, can_screen, screen_margin);
      (void)hipStreamSynchronize(stream_);
      tokens_.push_back(first_tok);
      slots_[active_slot_].lookup.AppendOne(first_tok);
      ++pos_;
      has_prev_h_ = true;
    }
    SaveActiveSlotMeta();
    st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return st;
  }

  // Confidence-gated 2-branch speculative tree (PlanTree2) when depth >= 3 (TOBU_NEMO_TREE=0 forces linear)!
  static const bool use_tree = []() {
    const char* v = std::getenv("TOBU_NEMO_TREE");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  const int ctx_left = static_cast<int>(opts_.max_context) - pos_;
  if (use_tree && depth >= 3 && rem >= 2 && ctx_left >= 2) {
    bool paired_step1 = false;
    auto propose_one = [&](int step, int32_t tok) -> DraftPair {
      const float* h_in = (step == 0) ? d_h_last_
                                      : ((step == 2 && paired_step1) ? d_h_mtp_pair_ : d_h_mtp_);
      ++st.drafted;
      ++total_drafted_;
      return ProposeDraftOne(step, tok, h_in, pos_ - 1 + step, d_h_mtp_);
    };
    auto propose_pair = [&](int32_t t0, int32_t t1) -> std::pair<DraftPair, DraftPair> {
      paired_step1 = true;
      st.drafted += 2;
      total_drafted_ += 2;
      return ProposeDraftPair(t0, t1, d_h_mtp_, pos_, d_h_mtp_pair_);
    };
    const int max_extra_cyc = max_tokens_left - 1;
    const int tree_budget = std::min({ctx_left, kTreeMaxRows, 1 + max_extra_cyc});
    const int budget = std::min({ctx_left, TreeRows(rem), kTreeMaxRows});
    const bool allow_pair = (ctx_left >= 3);
    auto& sl_cur = slots_[active_slot_];
    LookupMatch lm{};
    if (UsePromptLookup() && tree_budget >= 2) {
      lm = sl_cur.lookup.Query(first_tok, std::min(kTreeMaxRows - 1, tree_budget - 1), cfg_.eos_token_id);
    }
    TreeWindow w;
    AdaptivePlanMeta plan_meta{};
    bool skipped_mtp_draft = false;
    if (lm.match_len >= 5 && lm.cand_len >= 4 && sl_cur.lookup_streak >= 1 && tree_budget >= 5) {
      w.tokens[0] = first_tok;
      const int take = std::min(lm.cand_len, tree_budget - 1);
      for (int k = 0; k < take; ++k) w.Append(lm.cands[k]);
      st.drafted += static_cast<uint64_t>(take);
      total_drafted_ += static_cast<uint64_t>(take);
      skipped_mtp_draft = true;
    } else if (UseAdaptiveTree()) {
      const int adapt_depth = mtp_cap_depth_
          ? std::min({rem, kTreeMaxRows - 1, max_extra_cyc, ctx_left - 1})
          : std::min({kTreeMaxRows - 1, max_extra_cyc, ctx_left - 1});
      w = PlanAdaptiveTree(first_tok, propose_one, propose_pair, sl_cur.deciles, lm,
                           sl_cur.lookup_streak, adapt_depth, tree_budget, pos_,
                           allow_pair, plan_meta, skipped_mtp_draft);
    } else {
      w = PlanTree2(first_tok, propose_one, propose_pair, rem, budget, allow_pair);
      if (lm.match_len >= 3 && lm.cand_len > 0) {
        int lu_add = MergeLookupIntoTree(w, lm, tree_budget, sl_cur.lookup_streak);
        st.drafted += static_cast<uint64_t>(lu_add);
        total_drafted_ += static_cast<uint64_t>(lu_add);
      }
    }

    if (w.count == 1) {
      if (skipped_mtp_draft && has_prev_h_ && pos_ > 0) {
        ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
      }
      ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, /*save_rb_slots=*/false, can_screen, screen_margin);
      (void)hipStreamSynchronize(stream_);
      if (UseAdaptiveTree() && plan_meta.ran_step0_mtp && plan_meta.step0_tok >= 0 && greedy && !has_pen) {
        const int32_t next_am = ArgmaxCurrentLogits();
        cached_sampled_tok_ = next_am;
        has_cached_sampled_ = true;
        const bool hit0 = (next_am == plan_meta.step0_tok);
        sl_cur.deciles.ObserveStep0(hit0);
        sl_cur.deciles.ObservePrimary(plan_meta.step0_raw_conf, hit0);
      }
      draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr) ? head_sc_.rough : d_logits_;
      tokens_.push_back(first_tok);
      sl_cur.lookup.AppendOne(first_tok);
      sl_cur.lookup_streak = 0;
      AppendCompactCtxTokens(&first_tok, 1);
      ++pos_;
      has_prev_h_ = true;
      SaveActiveSlotMeta();
      st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      return st;
    }

    if (skipped_mtp_draft && has_prev_h_ && pos_ > 0) {
      ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
    }

    (void)hipMemcpyAsync(d_verify_ids_, w.tokens, static_cast<size_t>(w.count) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);
    ForwardTrunkChunkDev(d_verify_ids_, w.count, pos_, false, 0, /*save_rb_slots=*/true,
                         /*embeds_ready=*/false, false, 0.0, w.fork);
    (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                         static_cast<size_t>(w.count) * cfg_.n_embd * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    RunVerifyHead(w.count, can_screen, screen_margin, !(greedy && !has_pen));

    int cur = 0;
    int depth_acc = 0;
    int8_t accepted_rows[kTreeMaxRows]{};
    int32_t committed_ids[kTreeMaxRows]{};
    accepted_rows[0] = 0;
    committed_ids[0] = w.tokens[0];
    int32_t next_cached = 0;
    const int max_extra = max_tokens_left - 1;

    if (greedy && !has_pen) {
      int32_t preds[kTreeMaxRows] = {};
      for (int k = 0; k < w.count; ++k) {
        LaunchArgmax(d_logits_batch_ + static_cast<size_t>(k) * cfg_.n_vocab,
                     d_argmax_vals_, d_argmax_ids_, d_argmax_ + k, cfg_.n_vocab, stream_);
      }
      (void)hipMemcpyAsync(preds, d_argmax_, static_cast<size_t>(w.count) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);

      while (depth_acc < max_extra) {
        int32_t pred = preds[cur];
        int child = -1;
        for (int r = cur + 1; r < w.count; ++r) {
          if (w.fork.Parent(r) == cur && w.tokens[r] == pred) { child = r; break; }
        }
        if (child < 0) break;
        ++depth_acc;
        accepted_rows[depth_acc] = static_cast<int8_t>(child);
        committed_ids[depth_acc] = pred;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(pred);
        cur = child;
        if (pred == cfg_.eos_token_id) { st.stopped = true; break; }
      }
      next_cached = preds[cur];
    } else {
      // Exact tree walk for penalties and/or temperature/top-p/min-p sampling (provably identical distribution!)
      const bool picked = FetchHeadPicks(w.count);
      if (!picked) {
        host_logits_buf_.resize(static_cast<size_t>(w.count) * vocab);
        (void)hipMemcpyAsync(host_logits_buf_.data(), d_logits_batch_,
                             static_cast<size_t>(w.count) * vocab * sizeof(float),
                             hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
      }

      while (true) {
        int n_pick = 0;
        HeadPick* pk = picked ? const_cast<HeadPick*>(HeadRowPicks(cur, n_pick)) : nullptr;
        const bool listed = pk != nullptr;
        float* lk = listed ? nullptr
                  : picked ? HeadRowFull(cur) : host_logits_buf_.data() + static_cast<size_t>(cur) * vocab;
        if (has_pen) {
          if (listed) ApplyPresenceToPicks(pk, n_pick, sp, tokens_, turn_gen_start_, committed_ids, depth_acc + 1);
          else ApplyPenaltiesToSlice(lk, vocab, sp, tokens_, turn_gen_start_, committed_ids, depth_acc + 1);
        }
        int32_t draw = 0;
        if (greedy) {
          draw = listed ? ArgmaxPicks(pk, n_pick) : ArgmaxCpu(lk, vocab);
        } else if (listed) {
          int32_t am = 0;
          BuildFilteredProbsFromPicks(pk, n_pick, sp, cands, am);
          draw = SampleFromCands(cands, rng_);
        } else {
          int32_t am = 0;
          BuildFilteredProbs(lk, vocab, sp, cands, am);
          draw = SampleFromCands(cands, rng_);
        }
        int child = -1;
        if (depth_acc < max_extra) {
          for (int r = cur + 1; r < w.count; ++r) {
            if (w.fork.Parent(r) == cur && w.tokens[r] == draw) { child = r; break; }
          }
        }
        if (child < 0) {
          next_cached = draw;
          break;
        }
        ++depth_acc;
        accepted_rows[depth_acc] = static_cast<int8_t>(child);
        committed_ids[depth_acc] = draw;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(draw);
        cur = child;
        if (draw == cfg_.eos_token_id) { st.stopped = true; break; }
      }
    }


    cached_sampled_tok_ = next_cached;
    has_cached_sampled_ = !st.stopped;
    (void)hipMemcpyAsync(d_h_last_, d_h_prev_chunk_ + static_cast<size_t>(cur) * cfg_.n_embd,
                         cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(d_logits_, d_logits_batch_ + static_cast<size_t>(cur) * cfg_.n_vocab,
                         cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    for (int d = 1; d <= depth_acc; ++d) {
      int src = static_cast<int>(accepted_rows[d]);
      if (src != d) {
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
          if (!layers_[il].is_recr) {
            int ai = layers_[il].attn_idx;
            LaunchKvCopyRow(kv_k_[ai], kv_v_[ai], idx_k_[ai], pos_ + d, pos_ + src,
                            cfg_.head_dim, cfg_.indexer_head_dim, stream_, d_page_table_);
          }
        }
        (void)hipMemcpyAsync(d_h_prev_chunk_ + static_cast<size_t>(d) * cfg_.n_embd,
                             d_h_prev_chunk_ + static_cast<size_t>(src) * cfg_.n_embd,
                             cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      }
    }
    draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr)
                           ? (head_sc_.rough + static_cast<size_t>(cur) * cfg_.n_vocab)
                           : d_logits_;
    gdp_map_.Commit(depth_acc + 1, cur, w.fork);
    if (depth_acc > 0 && !st.stopped) {
      ForwardMtpBatch(&committed_ids[1], d_h_prev_chunk_, depth_acc, pos_, nullptr, false, nullptr);
    }
    (void)hipStreamSynchronize(stream_);
    for (int d = 0; d <= depth_acc; ++d) tokens_.push_back(committed_ids[d]);
    sl_cur.lookup.Append(committed_ids, static_cast<size_t>(depth_acc + 1));
    UpdateLookupStreak(sl_cur.lookup_streak, lm, committed_ids, depth_acc, skipped_mtp_draft);
    if (UseAdaptiveTree()) {
      UpdateDecilesAfterVerify(sl_cur.deciles, plan_meta, accepted_rows, committed_ids,
                               depth_acc, next_cached, w.tokens, w.fork, w.count);
    }
    AppendCompactCtxTokens(committed_ids, depth_acc + 1);
    pos_ += depth_acc + 1;
    has_prev_h_ = true;
    SaveActiveSlotMeta();
    st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return st;
  }

  // 1) Zero-sync GPU-side drafting of `rem` tokens into d_verify_ids_[1..rem]
  int nv = 1 + rem;
  (void)hipMemcpyAsync(d_verify_ids_, &first_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_);
  (void)hipMemcpyAsync(d_h_mtp_, d_h_last_, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  for (int k = 0; k < rem; ++k) {
    ForwardMtpStepDev(d_verify_ids_ + k, d_h_mtp_, pos_ - 1 + k, d_h_mtp_, d_verify_ids_ + k + 1);
    ++st.drafted;
    ++total_drafted_;
  }

  // 2) Multi-column batched trunk verification
  ForwardTrunkChunkDev(d_verify_ids_, nv, pos_, false, 0, /*save_rb_slots=*/true);
  (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                       static_cast<size_t>(nv) * cfg_.n_embd * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_);
  RunLmHead(d_h_prev_chunk_, has_legacy_q8_1_ ? d_x_q8_ : nullptr, &d_x_pq8_, nv, d_logits_batch_,
            can_screen, screen_margin);

  int32_t verify_ids[kTreeMaxRows] = {};
  int32_t next_cached = 0;
  int n_accept = 0;

  if (greedy && !has_pen) {
    int32_t preds[kTreeMaxRows] = {};
    for (int k = 0; k < nv; ++k) {
      LaunchArgmax(d_logits_batch_ + static_cast<size_t>(k) * cfg_.n_vocab,
                   d_argmax_vals_, d_argmax_ids_, d_argmax_ + k, cfg_.n_vocab, stream_);
    }
    (void)hipMemcpyAsync(verify_ids, d_verify_ids_, static_cast<size_t>(nv) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipMemcpyAsync(preds, d_argmax_, static_cast<size_t>(nv) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    for (int k = 0; k < rem; ++k) {
      if (preds[k] == verify_ids[k + 1]) {
        ++n_accept;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(preds[k]);
        if (preds[k] == cfg_.eos_token_id) {
          st.stopped = true;
          break;
        }
      } else {
        break;
      }
    }
    next_cached = preds[n_accept];
  } else if (greedy && has_pen) {
    host_logits_buf_.resize(static_cast<size_t>(nv) * vocab);
    (void)hipMemcpyAsync(verify_ids, d_verify_ids_, static_cast<size_t>(nv) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipMemcpyAsync(host_logits_buf_.data(), d_logits_batch_,
                         static_cast<size_t>(nv) * vocab * sizeof(float),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    bool rejected = false;
    for (int k = 0; k < rem; ++k) {
      float* lk = host_logits_buf_.data() + static_cast<size_t>(k) * vocab;
      ApplyPenaltiesToSlice(lk, vocab, sp, tokens_, turn_gen_start_, verify_ids, k + 1);
      int32_t pred_k = ArgmaxCpu(lk, vocab);
      if (pred_k == verify_ids[k + 1]) {
        ++n_accept;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(pred_k);
        if (pred_k == cfg_.eos_token_id) {
          st.stopped = true;
          break;
        }
      } else {
        next_cached = pred_k;
        rejected = true;
        break;
      }
    }
    if (!rejected && !st.stopped) {
      float* lr = host_logits_buf_.data() + static_cast<size_t>(rem) * vocab;
      ApplyPenaltiesToSlice(lr, vocab, sp, tokens_, turn_gen_start_, verify_ids, rem + 1);
      next_cached = ArgmaxCpu(lr, vocab);
    }
  } else {
    // Exact speculative rejection sampling for deterministic argmax draft (q(d) = 1.0):
    // accept d with prob p_k(d); on reject sample residual from p_k \ {d}!
    host_logits_buf_.resize(static_cast<size_t>(nv) * vocab);
    (void)hipMemcpyAsync(verify_ids, d_verify_ids_, static_cast<size_t>(nv) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipMemcpyAsync(host_logits_buf_.data(), d_logits_batch_,
                         static_cast<size_t>(nv) * vocab * sizeof(float),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    bool rejected = false;
    for (int k = 0; k < rem; ++k) {
      float* lk = host_logits_buf_.data() + static_cast<size_t>(k) * vocab;
      if (has_pen) {
        ApplyPenaltiesToSlice(lk, vocab, sp, tokens_, turn_gen_start_, verify_ids, k + 1);
      }
      int32_t am = 0;
      BuildFilteredProbs(lk, vocab, sp, cands, am);
      int32_t d = verify_ids[k + 1];
      float pd = 0.0f;
      for (const auto& c : cands) {
        if (c.id == d) { pd = c.p; break; }
      }
      if (pd > 0.0f && (pd >= 1.0f || u01(rng_) < pd)) {
        ++n_accept;
        ++st.accepted;
        ++total_accepted_;
        st.tokens.push_back(d);
        if (d == cfg_.eos_token_id) {
          st.stopped = true;
          break;
        }
      } else {
        next_cached = SampleFromCands(cands, rng_, d);
        rejected = true;
        break;
      }
    }
    if (!rejected && !st.stopped) {
      float* lr = host_logits_buf_.data() + static_cast<size_t>(rem) * vocab;
      if (has_pen) {
        ApplyPenaltiesToSlice(lr, vocab, sp, tokens_, turn_gen_start_, verify_ids, rem + 1);
      }
      int32_t am = 0;
      BuildFilteredProbs(lr, vocab, sp, cands, am);
      next_cached = SampleFromCands(cands, rng_);
    }
  }

  int committed = 1 + n_accept;
  int win = committed - 1;
  cached_sampled_tok_ = next_cached;
  has_cached_sampled_ = !st.stopped;

  (void)hipMemcpyAsync(d_h_last_, d_h_prev_chunk_ + static_cast<size_t>(win) * cfg_.n_embd,
                       cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  (void)hipMemcpyAsync(d_logits_, d_logits_batch_ + static_cast<size_t>(win) * cfg_.n_vocab,
                       cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr)
                         ? (head_sc_.rough + static_cast<size_t>(win) * cfg_.n_vocab)
                         : d_logits_;

  gdp_map_.Commit(committed, win);
  if (n_accept > 0 && !st.stopped) {
    ForwardMtpBatch(&verify_ids[1], d_h_prev_chunk_, n_accept, pos_, nullptr, false, nullptr);
  }
  (void)hipStreamSynchronize(stream_);

  for (int k = 0; k < committed; ++k) tokens_.push_back(verify_ids[k]);
  slots_[active_slot_].lookup.Append(verify_ids, static_cast<size_t>(committed));
  pos_ += committed;
  has_prev_h_ = true;
  SaveActiveSlotMeta();

  st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  return st;
}

int32_t NemoEngine::SampleSlotToken(SlotState& sl, const SampleParams& sp) {
  if (sl.has_cached_sampled) {
    sl.has_cached_sampled = false;
    return sl.cached_sampled_tok;
  }
  const int vocab = static_cast<int>(cfg_.n_vocab);
  const bool greedy = (sp.temperature <= 1e-5f);
  const bool has_pen = HasPenalties(sp);
  if (greedy && !has_pen) {
    int32_t tok = 0;
    LaunchArgmax(sl.d_logits, d_argmax_vals_, d_argmax_ids_, d_argmax_, vocab, stream_);
    (void)hipMemcpyAsync(&tok, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
    return tok;
  }
  host_logits_buf_.resize(static_cast<size_t>(vocab));
  (void)hipMemcpy(host_logits_buf_.data(), sl.d_logits, static_cast<size_t>(vocab) * sizeof(float), hipMemcpyDeviceToHost);
  if (head_cut_ > 0 && sp.reseed) {  // RestoreFullLogits works on the active slot's pointers
    float* const h = d_h_last_; float* const l = d_logits_;
    d_h_last_ = sl.d_h_last; d_logits_ = sl.d_logits;
    RestoreFullLogits(sp);
    d_h_last_ = h; d_logits_ = l;
  }
  if (has_pen) {
    ApplyPenaltiesToSlice(host_logits_buf_.data(), vocab, sp, sl.tokens, sl.turn_gen_start, nullptr, 0);
  }
  if (greedy) {
    return ArgmaxCpu(host_logits_buf_.data(), vocab);
  }
  std::vector<CandProb> cands;
  int32_t am = 0;
  BuildFilteredProbs(host_logits_buf_.data(), vocab, sp, cands, am);
  return SampleFromCands(cands, sl.rng);
}

bool NemoEngine::DecodeBatchStep(const std::vector<int32_t>& slot_ids,
                                 const std::vector<int32_t>& max_lefts,
                                 const std::vector<SampleParams>& sps,
                                 std::vector<BatchStepOut>& outs,
                                 double* out_us) {
  auto t0 = std::chrono::steady_clock::now();
  const int k_req = static_cast<int>(slot_ids.size());
  outs.assign(static_cast<size_t>(k_req), BatchStepOut{});
  if (k_req <= 0 || k_req > kTreeMaxRows ||
      static_cast<int>(max_lefts.size()) != k_req ||
      static_cast<int>(sps.size()) != k_req) {
    return false;
  }

  CanonicalizeGdpBank();
  SaveActiveSlotMeta();
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;

  BatchSlotSlice batch{};
  int32_t run_toks[kTreeMaxRows]{};
  int run_out_idx[kTreeMaxRows]{};
  bool all_can_screen = true;
  double min_margin = 0.0;

  // Pre-batch GPU argmax for all greedy penalty-free slots into a single sync instead of B serial syncs!
  int32_t pre_toks[kTreeMaxRows]{};
  bool    has_pre_tok[kTreeMaxRows]{};
  int     n_gpu_argmax = 0;
  for (int i = 0; i < k_req; ++i) {
    int sid = slot_ids[i];
    if (sid < 0 || sid >= static_cast<int>(slots_.size())) continue;
    auto& sl = slots_[sid];
    if (!sl.has_logits || max_lefts[i] <= 0 || sl.pos >= static_cast<int>(opts_.max_context)) continue;
    if (sl.has_cached_sampled) continue;
    const SampleParams& sp = sps[i];
    if (sp.temperature <= 1e-5f && !HasPenalties(sp)) {
      LaunchArgmax(sl.d_logits, d_argmax_vals_, d_argmax_ids_, d_argmax_ + i,
                   static_cast<int>(cfg_.n_vocab), stream_);
      has_pre_tok[i] = true;
      ++n_gpu_argmax;
    }
  }
  if (n_gpu_argmax > 0) {
    (void)hipMemcpyAsync(pre_toks, d_argmax_, static_cast<size_t>(k_req) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
  }

  for (int i = 0; i < k_req; ++i) {
    int sid = slot_ids[i];
    if (sid < 0 || sid >= static_cast<int>(slots_.size())) {
      outs[i].status = -1;
      outs[i].stopped = true;
      continue;
    }
    auto& sl = slots_[sid];
    if (!sl.has_logits || max_lefts[i] <= 0 || sl.pos >= static_cast<int>(opts_.max_context)) {
      outs[i].stopped = true;
      continue;
    }
    const SampleParams& sp = sps[i];
    if (sp.reseed) {
      sl.turn_gen_start = sl.tokens.size();
      if (sp.seed != 0) {
        sl.rng.seed(sp.seed);
      } else {
        std::random_device rd;
        sl.rng.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
      }
    }
    int32_t tok = has_pre_tok[i] ? pre_toks[i] : SampleSlotToken(sl, sp);
    if (tok == cfg_.eos_token_id) {
      outs[i].token = tok;
      outs[i].stopped = true;
      continue;
    }
    if (sl.pos + 1 > static_cast<int>(opts_.max_context)) {
      outs[i].token = tok;
      outs[i].stopped = true;
      continue;
    }
    if (!EnsureSlotPages(sid, sl.pos + 1)) {
      // Pool temporarily full: cache token and signal retry without losing or duplicating token!
      sl.cached_sampled_tok = tok;
      sl.has_cached_sampled = true;
      outs[i].status = -3;
      outs[i].stopped = false;
      continue;
    }
    outs[i].token = tok;
    outs[i].stopped = (max_lefts[i] <= 1);
    const bool greedy = (sp.temperature <= 1e-5f);
    const bool has_pen = HasPenalties(sp);
    if (sp.repeat_penalty != 1.0f || sp.frequency_penalty != 0.0f) all_can_screen = false;
    double m = HeadMargin(sp);
    if (m < min_margin) min_margin = m;

    int bi = batch.count++;
    batch.slot_ids[bi]       = sid;
    batch.pos[bi]            = sl.pos;
    batch.gdp_conv_base[bi]  = sl.gdp_conv[0];
    batch.gdp_state_base[bi] = sl.gdp_state[0];
    batch.page_table[bi]     = sl.d_page_table;
    run_toks[bi]             = tok;
    run_out_idx[bi]          = i;
  }

  if (batch.count > 0) {
    ++total_cycles_;
    // Keep blk.40 MTP KV synced in 1 batched pass (reads blk.40 weights ONCE across all B slots!)
    if (HasMtp() && opts_.draft_depth > 0) {
      int32_t mtp_ids[kTreeMaxRows]{};
      BatchKvArgs mtp_kv{};
      for (int bi = 0; bi < batch.count; ++bi) {
        auto& sl = slots_[batch.slot_ids[bi]];
        if (sl.has_prev_h && sl.pos > 0) {
          int mi = mtp_kv.count++;
          mtp_ids[mi]           = run_toks[bi];
          mtp_kv.pos[mi]        = sl.pos - 1;
          mtp_kv.page_table[mi] = sl.d_page_table;
          (void)hipMemcpyAsync(d_h_prev_chunk_ + static_cast<size_t>(mi) * cfg_.n_embd,
                               sl.d_h_last, cfg_.n_embd * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_);
        }
      }
      if (mtp_kv.count > 0) {
        ForwardMtpBatch(mtp_ids, d_h_prev_chunk_, mtp_kv.count, /*pos_start=*/0,
                        nullptr, false, nullptr, TreeFork{}, nullptr, &mtp_kv);
      }
    }

    // Batched 40-layer trunk forward: reads all 60 GB model weights ONCE for all B active slots!
    ForwardTrunkChunk(run_toks, batch.count, /*pos_start=*/0, /*compute_logits=*/false, 0,
                      /*save_rb_slots=*/false, false, 0.0, TreeFork{}, &batch);

    // Batched lm_head (with Cauchy-Schwarz Q4 screen when valid!) across all B slots
    BlockQ8_1* q8_opt = has_legacy_q8_1_ ? d_x_q8_ : nullptr;
    RunLmHead(d_x_, q8_opt, &d_x_pq8_, batch.count, d_logits_batch_, all_can_screen, min_margin);

    for (int bi = 0; bi < batch.count; ++bi) {
      auto& sl = slots_[batch.slot_ids[bi]];
      (void)hipMemcpyAsync(sl.d_h_last, d_x_ + static_cast<size_t>(bi) * cfg_.n_embd,
                           cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      (void)hipMemcpyAsync(sl.d_logits, d_logits_batch_ + static_cast<size_t>(bi) * cfg_.n_vocab,
                           cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    }
    (void)hipStreamSynchronize(stream_);

    for (int bi = 0; bi < batch.count; ++bi) {
      auto& sl = slots_[batch.slot_ids[bi]];
      sl.tokens.push_back(run_toks[bi]);
      sl.lookup.AppendOne(run_toks[bi]);
      sl.pos += 1;
      sl.has_logits = true;
      sl.has_prev_h = true;
      (void)run_out_idx[bi];
    }
  }

  LoadActiveSlotMeta(active_slot_);
  if (out_us) {
    *out_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
}

bool NemoEngine::DecodeBatchSpecStep(const std::vector<int32_t>& slot_ids,
                                     const std::vector<int32_t>& max_lefts,
                                     const std::vector<SampleParams>& sps,
                                     const std::vector<int32_t>& budget_hints,
                                     const std::vector<uint8_t>& prio_flags,
                                     std::vector<BatchSpecOut>& outs,
                                     double* out_us) {
  auto t0 = std::chrono::steady_clock::now();
  const int k_req = static_cast<int>(slot_ids.size());
  outs.assign(static_cast<size_t>(k_req), BatchSpecOut{});
  if (k_req <= 0 || k_req > kTreeMaxRows ||
      static_cast<int>(max_lefts.size()) != k_req ||
      static_cast<int>(sps.size()) != k_req ||
      static_cast<int>(budget_hints.size()) != k_req ||
      static_cast<int>(prio_flags.size()) != k_req) {
    return false;
  }

  CanonicalizeGdpBank();
  SaveActiveSlotMeta();
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;

  // Phase 1: Pre-batch GPU argmax for greedy penalty-free slots without cached token (1 single sync!)
  int32_t pre_toks[kTreeMaxRows]{};
  bool    has_pre_tok[kTreeMaxRows]{};
  int     n_gpu_argmax = 0;
  for (int i = 0; i < k_req; ++i) {
    int sid = slot_ids[i];
    if (sid < 0 || sid >= static_cast<int>(slots_.size())) continue;
    auto& sl = slots_[sid];
    if (!sl.has_logits || max_lefts[i] <= 0 || sl.pos >= static_cast<int>(opts_.max_context)) continue;
    const SampleParams& sp = sps[i];
    if (sl.has_cached_sampled && !sp.reseed) continue;
    if (sp.temperature <= 1e-5f && !HasPenalties(sp)) {
      LaunchArgmax(sl.d_logits, d_argmax_vals_, d_argmax_ids_, d_argmax_ + i,
                   static_cast<int>(cfg_.n_vocab), stream_);
      has_pre_tok[i] = true;
      ++n_gpu_argmax;
    }
  }
  if (n_gpu_argmax > 0) {
    (void)hipMemcpyAsync(pre_toks, d_argmax_, static_cast<size_t>(k_req) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
  }

  struct ActiveGroup {
    int req_idx{0};
    int slot_id{0};
    int32_t first_tok{0};
    int max_budget{1};
    int row_budget{1};
    bool prio{false};
    bool greedy{true};
    bool has_pen{false};
    bool ran_step0_mtp{false};
    bool skipped_mtp{false};
    int32_t step0_tok{-1};
    float step0_conf{0.0f};
    int32_t alt_tok{-1};
    float alt_conf{0.0f};
    float last_conf{0.0f};
    LookupMatch lm{};
    TreeWindow win{};
  };

  ActiveGroup grp[kTreeMaxRows]{};
  int G = 0;
  bool all_can_screen = true;
  double min_margin = 0.0;
  const bool can_spec = (HasMtp() && opts_.draft_depth > 0 && opts_.max_batch >= 24);

  for (int i = 0; i < k_req; ++i) {
    int sid = slot_ids[i];
    if (sid < 0 || sid >= static_cast<int>(slots_.size())) {
      outs[i].status = -1;
      outs[i].stopped = true;
      continue;
    }
    auto& sl = slots_[sid];
    if (!sl.has_logits || max_lefts[i] <= 0 || sl.pos >= static_cast<int>(opts_.max_context)) {
      outs[i].stopped = true;
      continue;
    }
    const SampleParams& sp = sps[i];
    if (sp.reseed) {
      sl.turn_gen_start = sl.tokens.size();
      sl.has_cached_sampled = false;
      if (sp.seed != 0) {
        sl.rng.seed(sp.seed);
      } else {
        std::random_device rd;
        sl.rng.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
      }
    }
    int32_t tok = 0;
    if (sl.has_cached_sampled) {
      tok = sl.cached_sampled_tok;
      sl.has_cached_sampled = false;
    } else if (has_pre_tok[i]) {
      tok = pre_toks[i];
    } else {
      tok = SampleSlotToken(sl, sp);
    }
    if (tok == cfg_.eos_token_id) {
      outs[i].tokens[0] = tok;
      outs[i].n_tokens = 1;
      outs[i].stopped = true;
      continue;
    }
    if (sl.pos + 1 > static_cast<int>(opts_.max_context)) {
      outs[i].tokens[0] = tok;
      outs[i].n_tokens = 1;
      outs[i].stopped = true;
      continue;
    }
    if (!EnsureSlotPages(sid, sl.pos + 1)) {
      sl.cached_sampled_tok = tok;
      sl.has_cached_sampled = true;
      outs[i].status = -3;
      outs[i].stopped = false;
      continue;
    }
    const bool greedy = (sp.temperature <= 1e-5f);
    const bool has_pen = HasPenalties(sp);
    if (sp.repeat_penalty != 1.0f || sp.frequency_penalty != 0.0f) all_can_screen = false;
    double m = HeadMargin(sp);
    if (m < min_margin) min_margin = m;

    auto& g = grp[G++];
    g.req_idx   = i;
    g.slot_id   = sid;
    g.first_tok = tok;
    g.prio      = (prio_flags[i] != 0);
    g.greedy    = greedy;
    g.has_pen   = has_pen;
    const int ctx_left = static_cast<int>(opts_.max_context) - sl.pos;
    int def_cap = mtp_cap_depth_ ? std::min(opts_.draft_depth + 1, kTreeMaxRows - 1) : 5;
    int cap = (budget_hints[i] > 0) ? std::min(budget_hints[i], kTreeMaxRows - 1) : def_cap;
    if (!can_spec || !sl.has_prev_h || sl.pos <= 0) cap = 1;
    g.max_budget = std::max(1, std::min({max_lefts[i], ctx_left, cap}));
    g.row_budget = 1;
    g.win.tokens[0] = tok;
    g.win.count = 1;
  }

  if (G == 0) {
    LoadActiveSlotMeta(active_slot_);
    if (out_us) *out_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  // Phase 2: Priority-aware row budget allocation (sum <= kTreeMaxRows = 8, zero starvation!)
  //   B=2 equal -> 4+4; B=2 (1 prio) -> 5+3; B=3 equal -> 3+3+2; B=3 (1 prio) -> 4+2+2;
  //   B=4 equal -> 2+2+2+2; B=4 (1 prio) -> 5+1+1+1!
  int spare = kTreeMaxRows - G;
  while (spare > 0) {
    int best_g = -1;
    float best_score = -1.0f;
    for (int gi = 0; gi < G; ++gi) {
      auto& g = grp[gi];
      if (g.row_budget >= g.max_budget) continue;
      auto& sl = slots_[g.slot_id];
      if (!EnsureSlotPages(g.slot_id, sl.pos + g.row_budget + 1)) continue;
      const float ema = std::max(0.20f, sl.deciles.Step0Ema());
      // Marginal expected token value decays with depth; priority slots get 3.5x weight so
      // 1 interactive + 3 batch allocates 5+1+1+1 and 1 interactive + 1 batch allocates 5+3!
      const float pw = g.prio ? 3.5f : 1.0f;
      const float depth_decay = std::pow(ema, static_cast<float>(g.row_budget));
      const float sc = pw * depth_decay;
      if (sc > best_score) {
        best_score = sc;
        best_g = gi;
      }
    }
    if (best_g < 0) break;
    grp[best_g].row_budget += 1;
    --spare;
  }

  // Ensure KV pages for final row_budget of every group
  for (int gi = 0; gi < G; ++gi) {
    auto& g = grp[gi];
    auto& sl = slots_[g.slot_id];
    while (g.row_budget > 1 && !EnsureSlotPages(g.slot_id, sl.pos + g.row_budget)) {
      g.row_budget -= 1;
    }
  }

  ++total_cycles_;

  // Phase 3: Batched Multi-Slot Drafting (amortizes blk.40 + compact IQ4 head across all slots!)
  const size_t E = cfg_.n_embd;
  float* d_h_slot = d_h_prev_chunk_;                         // [0..7] per-group latest MTP hidden
  float* d_h_in   = d_h_prev_chunk_ + static_cast<size_t>(kTreeMaxRows) * E;      // [8..15] packed input
  float* d_h_out  = d_h_prev_chunk_ + static_cast<size_t>(2 * kTreeMaxRows) * E;  // [16..23] packed output

  // Step 3a: Free CPU Prompt-Lookup Pre-Pass (strictly per-slot tenant isolated!)
  for (int gi = 0; gi < G; ++gi) {
    auto& g = grp[gi];
    if (g.row_budget < 2) continue;
    auto& sl = slots_[g.slot_id];
    if (UsePromptLookup()) {
      g.lm = sl.lookup.Query(g.first_tok, g.row_budget - 1, cfg_.eos_token_id);
      if (g.lm.match_len >= 5 && g.lm.cand_len >= 2 && sl.lookup_streak >= 1) {
        const int take = std::min(g.lm.cand_len, g.row_budget - 1);
        for (int k = 0; k < take; ++k) g.win.Append(g.lm.cands[k]);
        outs[g.req_idx].drafted += take;
        total_drafted_ += static_cast<uint64_t>(take);
        g.skipped_mtp = true;
      }
    }
  }

  // Step 3b: Batched MTP Step 0 across all groups needing MTP (max 4 groups with row_budget >= 2!)
  if (can_spec) {
    int step0_grps[kTreeMaxRows]{};
    int32_t step0_toks[kTreeMaxRows]{};
    BatchSlotSlice mtp_b{};
    mtp_b.all_single = true;
    for (int gi = 0; gi < G; ++gi) {
      auto& g = grp[gi];
      if (g.row_budget < 2 || g.skipped_mtp) continue;
      auto& sl = slots_[g.slot_id];
      if (!sl.has_prev_h || sl.pos <= 0) continue;
      int m = mtp_b.count++;
      step0_grps[m] = gi;
      step0_toks[m] = g.first_tok;
      mtp_b.slot_ids[m]   = g.slot_id;
      mtp_b.pos[m]        = sl.pos - 1;
      mtp_b.page_table[m] = sl.d_page_table;
      (void)hipMemcpyAsync(d_h_in + static_cast<size_t>(m) * E, sl.d_h_last,
                           E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    }
    if (mtp_b.count > 0) {
      mtp_b.total_rows = mtp_b.count;
      DraftPair dps[kTreeMaxRows]{};
      ProposeDraftMultiSlot(/*step=*/0, step0_toks, d_h_in, mtp_b, d_h_out, dps);
      for (int m = 0; m < mtp_b.count; ++m) {
        auto& g = grp[step0_grps[m]];
        g.ran_step0_mtp = true;
        outs[g.req_idx].drafted += 1;
        total_drafted_ += 1;
        g.step0_tok  = dps[m].first;
        g.step0_conf = dps[m].primary;
        g.last_conf  = dps[m].primary;
        if (dps[m].first >= 0 && dps[m].primary >= 0.12f) {
          g.win.Append(dps[m].first);
          if (dps[m].second >= 0 && dps[m].second != dps[m].first && dps[m].alternate >= 0.15f) {
            g.alt_tok  = dps[m].second;
            g.alt_conf = dps[m].alternate;
          }
          (void)hipMemcpyAsync(d_h_slot + static_cast<size_t>(step0_grps[m]) * E,
                               d_h_out + static_cast<size_t>(m) * E,
                               E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
        }
      }
    }

    // Step 3c: Batched MTP Depth 2..max_step Extension for slots with row_budget >= 3
    const int max_ext_step = mtp_cap_depth_ ? std::min(opts_.draft_depth, kTreeMaxRows - 2) : 4;
    for (int step = 1; step < max_ext_step; ++step) {
      int ext_grps[kTreeMaxRows]{};
      int32_t ext_toks[kTreeMaxRows]{};
      BatchSlotSlice ext_b{};
      ext_b.all_single = true;
      for (int gi = 0; gi < G; ++gi) {
        auto& g = grp[gi];
        if (!g.ran_step0_mtp || g.skipped_mtp) continue;
        // Reserve 1 slot for optional depth-1 alt sibling if row_budget >= 4 and alt_tok >= 0
        const int reserve_alt = (step >= 2 && g.alt_tok >= 0 && g.row_budget >= 4) ? 1 : 0;
        if (g.win.count + reserve_alt >= g.row_budget) continue;
        if (g.win.count <= step) continue;  // previous step didn't extend
        if (g.last_conf < 0.22f) continue;
        auto& sl = slots_[g.slot_id];
        if (sl.pos - 1 + step >= static_cast<int>(opts_.max_context)) continue;
        int m = ext_b.count++;
        ext_grps[m] = gi;
        ext_toks[m] = g.win.tokens[g.win.count - 1];
        ext_b.slot_ids[m]   = g.slot_id;
        ext_b.pos[m]        = sl.pos - 1 + step;
        ext_b.page_table[m] = sl.d_page_table;
        (void)hipMemcpyAsync(d_h_in + static_cast<size_t>(m) * E,
                             d_h_slot + static_cast<size_t>(gi) * E,
                             E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      }
      if (ext_b.count == 0) break;
      ext_b.total_rows = ext_b.count;
      DraftPair dps[kTreeMaxRows]{};
      ProposeDraftMultiSlot(step, ext_toks, d_h_in, ext_b, d_h_out, dps);
      for (int m = 0; m < ext_b.count; ++m) {
        auto& g = grp[ext_grps[m]];
        outs[g.req_idx].drafted += 1;
        total_drafted_ += 1;
        g.last_conf = dps[m].primary;
        if (dps[m].first >= 0 && dps[m].primary >= 0.12f) {
          g.win.Append(dps[m].first);
          (void)hipMemcpyAsync(d_h_slot + static_cast<size_t>(ext_grps[m]) * E,
                               d_h_out + static_cast<size_t>(m) * E,
                               E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
        }
      }
    }

    // Add free depth-1 alternate sibling branch where budget remains (0 extra draft cost!)
    for (int gi = 0; gi < G; ++gi) {
      auto& g = grp[gi];
      if (g.ran_step0_mtp && !g.skipped_mtp && g.alt_tok >= 0 && g.win.count < g.row_budget) {
        g.win.Add(/*parent=*/0, g.alt_tok);
      }
      // Opportunistically merge prompt-lookup candidates if spare row budget remains
      if (!g.skipped_mtp && g.lm.match_len >= 3 && g.lm.cand_len > 0 && g.win.count < g.row_budget) {
        int lu_add = MergeLookupIntoTree(g.win, g.lm, g.row_budget, slots_[g.slot_id].lookup_streak);
        outs[g.req_idx].drafted += lu_add;
        total_drafted_ += static_cast<uint64_t>(lu_add);
      }
    }

    // Step 3d: Keys-only blk.40 KV catch-up for groups that did NOT run Step 0 MTP (AR or lookup-only)
    int32_t kv_ids[kTreeMaxRows]{};
    BatchKvArgs mtp_kv{};
    for (int gi = 0; gi < G; ++gi) {
      auto& g = grp[gi];
      if (g.ran_step0_mtp) continue;
      auto& sl = slots_[g.slot_id];
      if (sl.has_prev_h && sl.pos > 0) {
        int mi = mtp_kv.count++;
        kv_ids[mi]           = g.first_tok;
        mtp_kv.pos[mi]       = sl.pos - 1;
        mtp_kv.page_table[mi] = sl.d_page_table;
        (void)hipMemcpyAsync(d_h_in + static_cast<size_t>(mi) * E, sl.d_h_last,
                             E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      }
    }
    if (mtp_kv.count > 0) {
      ForwardMtpBatch(kv_ids, d_h_in, mtp_kv.count, /*pos_start=*/0,
                      nullptr, false, nullptr, TreeFork{}, nullptr, &mtp_kv);
    }
  }

  // Phase 4: Single Joint Trunk Forward + Batched LM Head across ALL total_rows <= 8!
  BatchSlotSlice batch{};
  batch.count = G;
  batch.all_single = true;
  int32_t run_toks[kTreeMaxRows]{};
  int cur_row = 0;
  int cur_mat_off = 0;
  int cur_conv_off = 0;
  for (int gi = 0; gi < G; ++gi) {
    auto& g = grp[gi];
    auto& sl = slots_[g.slot_id];
    const int rc = g.win.count;
    batch.slot_ids[gi]       = g.slot_id;
    batch.row_offset[gi]     = cur_row;
    batch.row_count[gi]      = rc;
    batch.pos[gi]            = sl.pos;
    batch.fork[gi]           = g.win.fork;
    batch.gdp_conv_base[gi]  = sl.gdp_conv[0];
    batch.gdp_state_base[gi] = sl.gdp_state[0];
    batch.page_table[gi]     = sl.d_page_table;
    if (rc > 1) {
      batch.all_single = false;
      batch.snap_mat_off[gi]  = cur_mat_off;
      batch.snap_conv_off[gi] = cur_conv_off;
      cur_mat_off  += rc;
      cur_conv_off += rc + 2;
    }
    for (int r = 0; r < rc; ++r) {
      run_toks[cur_row + r] = g.win.tokens[r];
    }
    cur_row += rc;
  }
  batch.total_rows = cur_row;

  ForwardTrunkChunk(run_toks, batch.total_rows, /*pos_start=*/0, /*compute_logits=*/false, 0,
                    /*save_rb_slots=*/!batch.all_single, false, 0.0, TreeFork{}, &batch);
  (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                       static_cast<size_t>(batch.total_rows) * E * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_);
  bool any_sampled = false;
  for (int gi = 0; gi < G; ++gi) any_sampled = any_sampled || !(grp[gi].greedy && !grp[gi].has_pen);
  double row_margins[kTreeMaxRows]{};
  for (int gi = 0; gi < G; ++gi) {
    for (int r = 0; r < batch.row_count[gi]; ++r) row_margins[batch.row_offset[gi] + r] = HeadMargin(sps[grp[gi].req_idx]);
  }
  RunVerifyHead(batch.total_rows, all_can_screen, min_margin, any_sampled, row_margins);

  // Phase 5: Exact Per-Slot Tree Verification, KV Compaction, GDP Canonicalization & blk.40 Catch-up
  const size_t vocab = cfg_.n_vocab;
  int32_t greedy_preds[kTreeMaxRows]{};
  int n_greedy_rows = 0;
  for (int gi = 0; gi < G; ++gi) {
    if (grp[gi].greedy && !grp[gi].has_pen) {
      const int off = batch.row_offset[gi];
      const int rc  = batch.row_count[gi];
      for (int r = 0; r < rc; ++r) {
        LaunchArgmax(d_logits_batch_ + static_cast<size_t>(off + r) * vocab,
                     d_argmax_vals_, d_argmax_ids_, d_argmax_ + (off + r),
                     static_cast<int>(vocab), stream_);
        ++n_greedy_rows;
      }
    }
  }
  if (n_greedy_rows > 0) {
    (void)hipMemcpyAsync(greedy_preds, d_argmax_, static_cast<size_t>(batch.total_rows) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
  }

  int32_t catchup_ids[kTreeMaxRows]{};
  BatchKvArgs catchup_kv{};
  float* d_catchup_h = d_h_prev_chunk_ + static_cast<size_t>(kTreeMaxRows) * E;
  std::vector<CandProb> cands;
  const bool picked = any_sampled && FetchHeadPicks(batch.total_rows);

  for (int gi = 0; gi < G; ++gi) {
    auto& g = grp[gi];
    auto& sl = slots_[g.slot_id];
    auto& o = outs[g.req_idx];
    const int off = batch.row_offset[gi];
    const int rc  = batch.row_count[gi];
    const int max_extra = max_lefts[g.req_idx] - 1;
    const SampleParams& sp = sps[g.req_idx];

    int cur = 0;
    int depth_acc = 0;
    int8_t accepted_rows[kTreeMaxRows]{};
    int32_t committed_ids[kTreeMaxRows]{};
    accepted_rows[0] = 0;
    committed_ids[0] = g.first_tok;
    int32_t next_cached = 0;
    bool hit_eos = false;

    if (g.greedy && !g.has_pen) {
      while (depth_acc < max_extra) {
        int32_t pred = greedy_preds[off + cur];
        int child = -1;
        for (int r = cur + 1; r < rc; ++r) {
          if (g.win.fork.Parent(r) == cur && g.win.tokens[r] == pred) { child = r; break; }
        }
        if (child < 0) break;
        ++depth_acc;
        accepted_rows[depth_acc] = static_cast<int8_t>(child);
        committed_ids[depth_acc] = pred;
        cur = child;
        if (pred == cfg_.eos_token_id) { hit_eos = true; break; }
      }
      next_cached = greedy_preds[off + cur];
    } else {
      if (!picked) {
        host_logits_buf_.resize(static_cast<size_t>(rc) * vocab);
        (void)hipMemcpyAsync(host_logits_buf_.data(),
                             d_logits_batch_ + static_cast<size_t>(off) * vocab,
                             static_cast<size_t>(rc) * vocab * sizeof(float),
                             hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
      }
      while (true) {
        int n_pick = 0;
        HeadPick* pk = picked ? const_cast<HeadPick*>(HeadRowPicks(off + cur, n_pick)) : nullptr;
        const bool listed = pk != nullptr;
        float* lk = listed ? nullptr
                  : picked ? HeadRowFull(off + cur) : host_logits_buf_.data() + static_cast<size_t>(cur) * vocab;
        if (g.has_pen) {
          if (listed) ApplyPresenceToPicks(pk, n_pick, sp, sl.tokens, sl.turn_gen_start, committed_ids, depth_acc + 1);
          else ApplyPenaltiesToSlice(lk, vocab, sp, sl.tokens, sl.turn_gen_start, committed_ids, depth_acc + 1);
        }
        int32_t draw = 0;
        if (g.greedy) {
          draw = listed ? ArgmaxPicks(pk, n_pick) : ArgmaxCpu(lk, vocab);
        } else if (listed) {
          int32_t am = 0;
          BuildFilteredProbsFromPicks(pk, n_pick, sp, cands, am);
          draw = SampleFromCands(cands, sl.rng);
        } else {
          int32_t am = 0;
          BuildFilteredProbs(lk, vocab, sp, cands, am);
          draw = SampleFromCands(cands, sl.rng);
        }
        int child = -1;
        if (depth_acc < max_extra) {
          for (int r = cur + 1; r < rc; ++r) {
            if (g.win.fork.Parent(r) == cur && g.win.tokens[r] == draw) { child = r; break; }
          }
        }
        if (child < 0) {
          next_cached = draw;
          break;
        }
        ++depth_acc;
        accepted_rows[depth_acc] = static_cast<int8_t>(child);
        committed_ids[depth_acc] = draw;
        cur = child;
        if (draw == cfg_.eos_token_id) { hit_eos = true; break; }
      }
    }

    const int n_out = depth_acc + 1;
    o.n_tokens = n_out;
    for (int d = 0; d < n_out; ++d) o.tokens[d] = committed_ids[d];
    o.accepted = depth_acc;
    total_accepted_ += static_cast<uint64_t>(depth_acc);
    o.stopped = hit_eos || (n_out >= max_lefts[g.req_idx]) ||
                (sl.pos + n_out >= static_cast<int>(opts_.max_context));

    // Commit winning hidden state & logits to slot
    (void)hipMemcpyAsync(sl.d_h_last, d_h_prev_chunk_ + static_cast<size_t>(off + cur) * E,
                         E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(sl.d_logits, d_logits_batch_ + static_cast<size_t>(off + cur) * vocab,
                         vocab * sizeof(float), hipMemcpyDeviceToDevice, stream_);

    // Compact any off-spine accepted KV rows so slot KV remains contiguous
    for (int d = 1; d <= depth_acc; ++d) {
      int src = static_cast<int>(accepted_rows[d]);
      if (src != d) {
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
          if (!layers_[il].is_recr) {
            int ai = layers_[il].attn_idx;
            LaunchKvCopyRow(kv_k_[ai], kv_v_[ai], idx_k_[ai], sl.pos + d, sl.pos + src,
                            cfg_.head_dim, cfg_.indexer_head_dim, stream_, sl.d_page_table);
          }
        }
      }
    }

    // Canonicalize speculative group's GDP state immediately so every slot stays canonical!
    if (rc > 1) {
      const int gdp_cnt = static_cast<int>(gdp_state_.size());
      GdpBankMap local_map{};
      local_map.Commit(n_out, cur, g.win.fork);
      float* snap_mat_g = rb_gdp_all_ + static_cast<size_t>(batch.snap_mat_off[gi]) * gdp_cnt * gdp_layer_elems_;
      float* snap_conv_g = rb_conv_all_ + static_cast<size_t>(batch.snap_conv_off[gi]) * gdp_cnt * cfg_.GdpChannels();
      LaunchGdpCanonicalize(sl.gdp_conv[0], sl.gdp_state[0], snap_conv_g, snap_mat_g,
                            gdp_cnt, gdp_layer_elems_, static_cast<int>(cfg_.GdpChannels()),
                            local_map, stream_);
    }

    // Queue blk.40 keys-only KV catch-up for all accepted draft tokens (1 batched pass below!)
    if (can_spec && depth_acc > 0 && !o.stopped) {
      for (int d = 1; d <= depth_acc && catchup_kv.count < kTreeMaxRows; ++d) {
        int ci = catchup_kv.count++;
        catchup_ids[ci]           = committed_ids[d];
        catchup_kv.pos[ci]        = sl.pos + (d - 1);
        catchup_kv.page_table[ci] = sl.d_page_table;
        int prev_row = off + static_cast<int>(accepted_rows[d - 1]);
        (void)hipMemcpyAsync(d_catchup_h + static_cast<size_t>(ci) * E,
                             d_h_prev_chunk_ + static_cast<size_t>(prev_row) * E,
                             E * sizeof(float), hipMemcpyDeviceToDevice, stream_);
      }
    }

    // Update per-slot metadata, lookup index, and acceptance calibrator
    for (int d = 0; d < n_out; ++d) sl.tokens.push_back(committed_ids[d]);
    sl.lookup.Append(committed_ids, static_cast<size_t>(n_out));
    UpdateLookupStreak(sl.lookup_streak, g.lm, committed_ids, depth_acc, g.skipped_mtp);
    if (g.ran_step0_mtp && g.step0_tok >= 0) {
      const int32_t target_at_0 = (depth_acc >= 1) ? committed_ids[1] : next_cached;
      const bool hit0 = (target_at_0 == g.step0_tok);
      sl.deciles.ObserveStep0(hit0);
      sl.deciles.ObservePrimary(g.step0_conf, hit0);
    }
    sl.pos += n_out;
    sl.has_logits = true;
    sl.has_prev_h = true;
    sl.cached_sampled_tok = next_cached;
    sl.has_cached_sampled = !o.stopped;
  }

  // Batched blk.40 KV catch-up for all accepted draft tokens across all slots (1 pass!)
  if (catchup_kv.count > 0) {
    ForwardMtpBatch(catchup_ids, d_catchup_h, catchup_kv.count, /*pos_start=*/0,
                    nullptr, false, nullptr, TreeFork{}, nullptr, &catchup_kv);
  }
  (void)hipStreamSynchronize(stream_);

  LoadActiveSlotMeta(active_slot_);
  if (out_us) {
    *out_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
}

size_t NemoEngine::SaveSnapshot(int slot_id) {
  CanonicalizeGdpBank();
  SaveActiveSlotMeta();
  SlotSnapshot snap;
  snap.pos = pos_;
  snap.tokens = tokens_;
  snap.has_logits = has_logits_;
  size_t gdp_b  = gdp_state_.size() * gdp_layer_elems_ * sizeof(float);
  size_t conv_b = gdp_conv_.size() * conv_layer_elems_ * sizeof(float);
  size_t kv_b   = kv_k_.size() * static_cast<size_t>(pos_) * cfg_.head_dim * sizeof(uint16_t);
  size_t idx_b  = idx_k_.size() * static_cast<size_t>(pos_) * cfg_.indexer_head_dim * sizeof(uint16_t);

  snap.gdp_bytes.resize(gdp_b);
  snap.conv_bytes.resize(conv_b);
  snap.kv_k_bytes.resize(kv_b);
  snap.kv_v_bytes.resize(kv_b);
  snap.idx_k_bytes.resize(idx_b);
  snap.h_last.resize(cfg_.n_embd);

  (void)hipStreamSynchronize(stream_);
  if (gdp_b) (void)hipMemcpy(snap.gdp_bytes.data(), gdp_state_[0], gdp_b, hipMemcpyDeviceToHost);
  if (conv_b) (void)hipMemcpy(snap.conv_bytes.data(), gdp_conv_[0], conv_b, hipMemcpyDeviceToHost);
  const auto& pages = slots_[active_slot_].pages;
  for (size_t i = 0; i < kv_k_.size() && pos_ > 0; ++i) {
    size_t row_kv = static_cast<size_t>(pos_) * cfg_.head_dim * sizeof(uint16_t);
    size_t row_ix = static_cast<size_t>(pos_) * cfg_.indexer_head_dim * sizeof(uint16_t);
    if (!paged_kv_) {
      (void)hipMemcpy(snap.kv_k_bytes.data() + i * row_kv, kv_k_[i], row_kv, hipMemcpyDeviceToHost);
      (void)hipMemcpy(snap.kv_v_bytes.data() + i * row_kv, kv_v_[i], row_kv, hipMemcpyDeviceToHost);
      (void)hipMemcpy(snap.idx_k_bytes.data() + i * row_ix, idx_k_[i], row_ix, hipMemcpyDeviceToHost);
    } else {
      for (int p_off = 0; p_off < pos_; p_off += kKvPageSize) {
        int n_tok = std::min(kKvPageSize, pos_ - p_off);
        int phys_page = pages[static_cast<size_t>(p_off >> kKvPageShift)];
        size_t phys_tok = static_cast<size_t>(phys_page) * kKvPageSize;
        size_t b_kv = static_cast<size_t>(n_tok) * cfg_.head_dim * sizeof(uint16_t);
        size_t b_ix = static_cast<size_t>(n_tok) * cfg_.indexer_head_dim * sizeof(uint16_t);
        size_t dst_kv = i * row_kv + static_cast<size_t>(p_off) * cfg_.head_dim * sizeof(uint16_t);
        size_t dst_ix = i * row_ix + static_cast<size_t>(p_off) * cfg_.indexer_head_dim * sizeof(uint16_t);
        (void)hipMemcpy(snap.kv_k_bytes.data() + dst_kv, kv_k_[i] + phys_tok * cfg_.head_dim, b_kv, hipMemcpyDeviceToHost);
        (void)hipMemcpy(snap.kv_v_bytes.data() + dst_kv, kv_v_[i] + phys_tok * cfg_.head_dim, b_kv, hipMemcpyDeviceToHost);
        (void)hipMemcpy(snap.idx_k_bytes.data() + dst_ix, idx_k_[i] + phys_tok * cfg_.indexer_head_dim, b_ix, hipMemcpyDeviceToHost);
      }
    }
  }
  (void)hipMemcpy(snap.h_last.data(), d_h_last_, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToHost);
  if (has_logits_) {
    snap.logits.resize(cfg_.n_vocab);
    (void)hipMemcpy(snap.logits.data(), d_logits_, cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost);
  }

  size_t total = gdp_b + conv_b + 2 * kv_b + idx_b + snap.h_last.size() * 4 + snap.logits.size() * 4;
  snapshots_[slot_id] = std::move(snap);
  return total;
}

bool NemoEngine::LoadSnapshot(int slot_id) {
  auto it = snapshots_.find(slot_id);
  if (it == snapshots_.end()) return false;
  const auto& snap = it->second;
  if (snap.pos > static_cast<int>(opts_.max_context)) return false;
  FreeSlotPages(active_slot_);
  if (!EnsureSlotPages(active_slot_, snap.pos)) return false;
  pos_ = snap.pos;
  tokens_ = snap.tokens;
  has_logits_ = snap.has_logits;
  gdp_map_.Reset();
  if (!snap.gdp_bytes.empty()) {
    (void)hipMemcpy(gdp_state_[0], snap.gdp_bytes.data(), snap.gdp_bytes.size(), hipMemcpyHostToDevice);
  }
  if (!snap.conv_bytes.empty()) {
    (void)hipMemcpy(gdp_conv_[0], snap.conv_bytes.data(), snap.conv_bytes.size(), hipMemcpyHostToDevice);
  }
  const auto& pages = slots_[active_slot_].pages;
  for (size_t i = 0; i < kv_k_.size() && pos_ > 0; ++i) {
    size_t row_kv = static_cast<size_t>(pos_) * cfg_.head_dim * sizeof(uint16_t);
    size_t row_ix = static_cast<size_t>(pos_) * cfg_.indexer_head_dim * sizeof(uint16_t);
    if (!paged_kv_) {
      (void)hipMemcpy(kv_k_[i], snap.kv_k_bytes.data() + i * row_kv, row_kv, hipMemcpyHostToDevice);
      (void)hipMemcpy(kv_v_[i], snap.kv_v_bytes.data() + i * row_kv, row_kv, hipMemcpyHostToDevice);
      (void)hipMemcpy(idx_k_[i], snap.idx_k_bytes.data() + i * row_ix, row_ix, hipMemcpyHostToDevice);
    } else {
      for (int p_off = 0; p_off < pos_; p_off += kKvPageSize) {
        int n_tok = std::min(kKvPageSize, pos_ - p_off);
        int phys_page = pages[static_cast<size_t>(p_off >> kKvPageShift)];
        size_t phys_tok = static_cast<size_t>(phys_page) * kKvPageSize;
        size_t b_kv = static_cast<size_t>(n_tok) * cfg_.head_dim * sizeof(uint16_t);
        size_t b_ix = static_cast<size_t>(n_tok) * cfg_.indexer_head_dim * sizeof(uint16_t);
        size_t src_kv = i * row_kv + static_cast<size_t>(p_off) * cfg_.head_dim * sizeof(uint16_t);
        size_t src_ix = i * row_ix + static_cast<size_t>(p_off) * cfg_.indexer_head_dim * sizeof(uint16_t);
        (void)hipMemcpy(kv_k_[i] + phys_tok * cfg_.head_dim, snap.kv_k_bytes.data() + src_kv, b_kv, hipMemcpyHostToDevice);
        (void)hipMemcpy(kv_v_[i] + phys_tok * cfg_.head_dim, snap.kv_v_bytes.data() + src_kv, b_kv, hipMemcpyHostToDevice);
        (void)hipMemcpy(idx_k_[i] + phys_tok * cfg_.indexer_head_dim, snap.idx_k_bytes.data() + src_ix, b_ix, hipMemcpyHostToDevice);
      }
    }
  }
  (void)hipMemcpy(d_h_last_, snap.h_last.data(), cfg_.n_embd * sizeof(float), hipMemcpyHostToDevice);
  if (has_logits_ && !snap.logits.empty()) {
    (void)hipMemcpy(d_logits_, snap.logits.data(), cfg_.n_vocab * sizeof(float), hipMemcpyHostToDevice);
  }
  FinishStateRestore();
  return true;
}

// Host-side bookkeeping after pos_/tokens_ were set back to an earlier state.
void NemoEngine::FinishStateRestore() {
  turn_gen_start_ = tokens_.size();
  has_prev_h_ = (pos_ > 0);
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
  if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slots_.size())) {
    slots_[active_slot_].lookup.Rebuild(tokens_);
    slots_[active_slot_].lookup_streak = 0;
    slots_[active_slot_].deciles.Reset();
  }
  if (active_slot_ == compact_ctx_slot_) compact_ctx_slot_ = -1;
  SaveActiveSlotMeta();
}

void NemoEngine::DropSnapshot(int slot_id) {
  snapshots_.erase(slot_id);
}



namespace {
struct DiskSnapHdr {
  char     magic[8];     // "NEMOSNP1"
  uint64_t state_hash;
  int32_t  pos;
  uint32_t has_logits;
  uint64_t n_tokens;
  uint64_t gdp_bytes;
  uint64_t conv_bytes;
  uint64_t kv_k_bytes;
  uint64_t kv_v_bytes;
  uint64_t idx_k_bytes;
  uint64_t h_last_floats;
  uint64_t logits_floats;
};
}  // namespace

bool NemoEngine::PersistSnapshotToFile(int snap_id, const std::string& path) {
  auto it = snapshots_.find(snap_id);
  if (it == snapshots_.end() || path.empty()) return false;
  const auto& snap = it->second;
  DiskSnapHdr h{};
  std::memcpy(h.magic, "NEMOSNP1", 8);
  h.state_hash    = ModelStateHash();
  h.pos           = snap.pos;
  h.has_logits    = snap.has_logits ? 1u : 0u;
  h.n_tokens      = snap.tokens.size();
  h.gdp_bytes     = snap.gdp_bytes.size();
  h.conv_bytes    = snap.conv_bytes.size();
  h.kv_k_bytes    = snap.kv_k_bytes.size();
  h.kv_v_bytes    = snap.kv_v_bytes.size();
  h.idx_k_bytes   = snap.idx_k_bytes.size();
  h.h_last_floats = snap.h_last.size();
  h.logits_floats = snap.logits.size();

  std::string tmp = path + ".tmp";
  std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
  if (!snap.tokens.empty())     ofs.write(reinterpret_cast<const char*>(snap.tokens.data()),     static_cast<std::streamsize>(snap.tokens.size() * sizeof(int32_t)));
  if (!snap.gdp_bytes.empty())  ofs.write(reinterpret_cast<const char*>(snap.gdp_bytes.data()),  static_cast<std::streamsize>(snap.gdp_bytes.size()));
  if (!snap.conv_bytes.empty()) ofs.write(reinterpret_cast<const char*>(snap.conv_bytes.data()), static_cast<std::streamsize>(snap.conv_bytes.size()));
  if (!snap.kv_k_bytes.empty()) ofs.write(reinterpret_cast<const char*>(snap.kv_k_bytes.data()), static_cast<std::streamsize>(snap.kv_k_bytes.size()));
  if (!snap.kv_v_bytes.empty()) ofs.write(reinterpret_cast<const char*>(snap.kv_v_bytes.data()), static_cast<std::streamsize>(snap.kv_v_bytes.size()));
  if (!snap.idx_k_bytes.empty())ofs.write(reinterpret_cast<const char*>(snap.idx_k_bytes.data()),static_cast<std::streamsize>(snap.idx_k_bytes.size()));
  if (!snap.h_last.empty())     ofs.write(reinterpret_cast<const char*>(snap.h_last.data()),     static_cast<std::streamsize>(snap.h_last.size() * sizeof(float)));
  if (!snap.logits.empty())     ofs.write(reinterpret_cast<const char*>(snap.logits.data()),     static_cast<std::streamsize>(snap.logits.size() * sizeof(float)));
  ofs.flush();
  bool ok = ofs.good();
  ofs.close();
  if (!ok) {
    std::remove(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

bool NemoEngine::RestoreSnapshotFromFile(int snap_id, const std::string& path,
                                         std::vector<int32_t>* out_tokens) {
  if (path.empty()) return false;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  DiskSnapHdr h{};
  ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
  if (!ifs.good() || std::memcmp(h.magic, "NEMOSNP1", 8) != 0) return false;
  if (h.state_hash != ModelStateHash()) return false;
  if (h.pos <= 0 || h.pos > static_cast<int32_t>(opts_.max_context)) return false;

  SlotSnapshot snap;
  snap.pos = h.pos;
  snap.has_logits = (h.has_logits != 0);
  snap.tokens.resize(static_cast<size_t>(h.n_tokens));
  snap.gdp_bytes.resize(static_cast<size_t>(h.gdp_bytes));
  snap.conv_bytes.resize(static_cast<size_t>(h.conv_bytes));
  snap.kv_k_bytes.resize(static_cast<size_t>(h.kv_k_bytes));
  snap.kv_v_bytes.resize(static_cast<size_t>(h.kv_v_bytes));
  snap.idx_k_bytes.resize(static_cast<size_t>(h.idx_k_bytes));
  snap.h_last.resize(static_cast<size_t>(h.h_last_floats));
  snap.logits.resize(static_cast<size_t>(h.logits_floats));

  if (!snap.tokens.empty())     ifs.read(reinterpret_cast<char*>(snap.tokens.data()),     static_cast<std::streamsize>(snap.tokens.size() * sizeof(int32_t)));
  if (!snap.gdp_bytes.empty())  ifs.read(reinterpret_cast<char*>(snap.gdp_bytes.data()),  static_cast<std::streamsize>(snap.gdp_bytes.size()));
  if (!snap.conv_bytes.empty()) ifs.read(reinterpret_cast<char*>(snap.conv_bytes.data()), static_cast<std::streamsize>(snap.conv_bytes.size()));
  if (!snap.kv_k_bytes.empty()) ifs.read(reinterpret_cast<char*>(snap.kv_k_bytes.data()), static_cast<std::streamsize>(snap.kv_k_bytes.size()));
  if (!snap.kv_v_bytes.empty()) ifs.read(reinterpret_cast<char*>(snap.kv_v_bytes.data()), static_cast<std::streamsize>(snap.kv_v_bytes.size()));
  if (!snap.idx_k_bytes.empty())ifs.read(reinterpret_cast<char*>(snap.idx_k_bytes.data()),static_cast<std::streamsize>(snap.idx_k_bytes.size()));
  if (!snap.h_last.empty())     ifs.read(reinterpret_cast<char*>(snap.h_last.data()),     static_cast<std::streamsize>(snap.h_last.size() * sizeof(float)));
  if (!snap.logits.empty())     ifs.read(reinterpret_cast<char*>(snap.logits.data()),     static_cast<std::streamsize>(snap.logits.size() * sizeof(float)));
  if (!ifs.good()) return false;
  if (out_tokens) *out_tokens = snap.tokens;
  snapshots_[snap_id] = std::move(snap);
  return true;
}

}  // namespace tobu::nemo
