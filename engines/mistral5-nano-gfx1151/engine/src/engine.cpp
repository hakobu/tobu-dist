// tobu-nemochonk: Full NemoChonk-Nano-95B-A7B HIP execution engine implementation.
// Portions adapted from Crucible (jaedync/crucible-strix-halo), Apache-2.0.
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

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

void* AllocTracked(std::vector<void*>& list, size_t bytes, bool zero = false) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  hipError_t e = hipMalloc(&p, bytes);
  if (e != hipSuccess) {
    (void)hipGetLastError();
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
  head_sc_ = HeadScreenScratch{};
  layers_.clear();
  gdp_state_.clear();
  gdp_conv_.clear();
  kv_k_.clear();
  kv_v_.clear();
  idx_k_.clear();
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

  // Unlock native gfx1151 BF16->F32 WMMA kernels in hipBLASLt (unless caller explicitly overrides)
  setenv("ROCBLAS_USE_HIPBLASLT", "1", 0);

  GgufFile gf;
  if (!gf.Open(gguf_path, err)) return false;
  auto weights_opt = NemoWeights::Bind(gf, err);
  if (!weights_opt) return false;
  cfg_ = weights_opt->cfg;
  const auto& w = *weights_opt;

  HIP_CHECK(hipSetDevice(opts_.device_id));
  HIP_CHECK(hipStreamCreate(&stream_));
  if (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS) {
    if (err) *err = "hipblasCreate failed";
    return false;
  }
  if (opts_.overlap_moe) {
    HIP_CHECK(hipStreamCreateWithFlags(&moe_stream_, hipStreamNonBlocking));
    if (hipblasCreate(&blas_moe_) != HIPBLAS_STATUS_SUCCESS) {
      if (err) *err = "hipblasCreate(moe) failed";
      return false;
    }
    HIP_CHECK(hipEventCreateWithFlags(&ev_moe_start_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_moe_done_, hipEventDisableTiming));
  }
  ProfInit();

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
      size_t src_bytes = tv.nbytes();
      uint16_t* tmp = ensure_stage(src_bytes);
      if (!tmp) return false;
      if (copy_from_map(tmp, tv.data, src_bytes) != hipSuccess) return false;
      int raw_row = static_cast<int>(tv.cols() / 2);
      int row_gap = (raw_row >= 1024 && (raw_row % 512 == 0)) ? 128 : 0;
      int stride  = raw_row + row_gap;
      size_t w_bytes  = static_cast<size_t>(tv.experts()) * tv.rows() * stride;
      size_t sc_bytes = static_cast<size_t>(tv.experts()) * (tv.rows() / 32) * (tv.cols() / 32) * 32;
      void* d_w  = AllocTracked(owned_allocs_, w_bytes);
      void* d_sc = AllocTracked(owned_allocs_, sc_bytes);
      if (!d_w || !d_sc) return false;
      PlanarMxfp4 pmx{static_cast<uint8_t*>(d_w), static_cast<uint8_t*>(d_sc), stride};
      LaunchRepackMxfp4ToPlanar(reinterpret_cast<const BlockMxfp4*>(tmp), pmx,
                                static_cast<int>(tv.experts()), static_cast<int>(tv.rows()),
                                static_cast<int>(tv.cols()), stream_);
      if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      dst.ptr    = pmx.w;
      dst.type   = GgmlType::MXFP4;
      dst.nbytes = src_bytes;
      dst.pmx    = pmx;
      weight_bytes_gpu_ += w_bytes + sc_bytes;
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
      if (err) *err = "failed uploading layer " + std::to_string(i);
      return false;
    }
  }
  if (stage_bf16) (void)hipFree(stage_bf16);
  // Release the 56 GiB model GGUF mmap before scratch / mmproj allocation.
  gf.Close();

  // Allocate GDP recurrent states (32 layers * 24 * 64 * 128 F32 = 24 MiB!) + zero-copy 8-row/10-hist bank
  gdp_layer_elems_  = static_cast<size_t>(cfg_.ssm_n_group) * cfg_.ssm_v_head_dim * cfg_.ssm_state_size;
  conv_layer_elems_ = static_cast<size_t>(cfg_.ssm_conv_kernel - 1) * cfg_.GdpChannels();
  gdp_state_.resize(gdp_cnt);
  gdp_conv_.resize(gdp_cnt);
  float* gdp_base  = static_cast<float*>(AllocTracked(owned_allocs_, gdp_cnt * gdp_layer_elems_ * sizeof(float), true));
  float* conv_base = static_cast<float*>(AllocTracked(owned_allocs_, gdp_cnt * conv_layer_elems_ * sizeof(float), true));
  rb_gdp_all_      = static_cast<float*>(AllocTracked(owned_allocs_, static_cast<size_t>(kGdpWindowRows) * gdp_cnt * gdp_layer_elems_ * sizeof(float), true));
  rb_conv_all_     = static_cast<float*>(AllocTracked(owned_allocs_, static_cast<size_t>(kGdpWindowRows + 2) * gdp_cnt * cfg_.GdpChannels() * sizeof(float), true));
  gdp_map_.Reset();
  if (!gdp_base || !conv_base || !rb_gdp_all_ || !rb_conv_all_) {
    if (err) *err = "OOM allocating GDP states";
    return false;
  }
  for (int i = 0; i < gdp_cnt; ++i) {
    gdp_state_[i] = gdp_base + i * gdp_layer_elems_;
    gdp_conv_[i]  = conv_base + i * conv_layer_elems_;
  }

  // Allocate FP16 KV + Indexer caches (9 layers * max_ctx * (256 + 256 + 128) * 2 B)
  kv_k_.resize(attn_cnt);
  kv_v_.resize(attn_cnt);
  idx_k_.resize(attn_cnt);
  for (int i = 0; i < attn_cnt; ++i) {
    kv_k_[i]  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(opts_.max_context) * cfg_.head_dim * 2, true));
    kv_v_[i]  = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(opts_.max_context) * cfg_.head_dim * 2, true));
    idx_k_[i] = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(opts_.max_context) * cfg_.indexer_head_dim * 2, true));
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
  d_idx_topk_      = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * cfg_.indexer_top_k * sizeof(int32_t)));
  d_router_logits_ = alloc_f(B * cfg_.n_expert);
  d_exp_ids_       = static_cast<int32_t*>(AllocTracked(owned_allocs_, B * cfg_.n_expert_used * sizeof(int32_t)));
  d_exp_w_         = alloc_f(B * cfg_.n_expert_used);
  d_lat_           = alloc_f(B * cfg_.moe_latent_size);
  d_moe_h_         = alloc_f(B * cfg_.n_expert_used * 4096);
  d_moe_out_       = alloc_f(B * E);
  d_h_last_        = alloc_f(E);
  d_h_mtp_         = alloc_f(E);
  d_h_mtp_pair_    = alloc_f(2 * E);
  d_draft_rank_tmp_ = AllocTracked(owned_allocs_, 2 * 64 * 24);
  d_draft_pairs_   = static_cast<DraftPair*>(AllocTracked(owned_allocs_, 2 * sizeof(DraftPair)));
  d_h_prev_chunk_  = alloc_f(B * E);
  d_concat_        = alloc_f(B * 2 * E);
  d_logits_        = alloc_f(cfg_.n_vocab);
  d_logits_batch_  = alloc_f(static_cast<size_t>(kTreeMaxRows) * cfg_.n_vocab);
  if (opts_.head_rescore_k > 0) {
    d_head_topk_   = static_cast<int32_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * static_cast<size_t>(opts_.head_rescore_k) * sizeof(int32_t)));
  }
  if (opts_.head_screen && output_.pq8.w != nullptr && output_draft_q4_.piq4.w != nullptr) {
    head_sc_.radius = alloc_f(cfg_.n_vocab);
    head_sc_.rough  = alloc_f(static_cast<size_t>(kTreeMaxRows) * static_cast<size_t>(cfg_.n_vocab));
    head_sc_.peaks  = alloc_f(static_cast<size_t>(kTreeMaxRows) * HeadScreenScratch::kSeeds);
    head_sc_.cutoff = static_cast<float2*>(AllocTracked(owned_allocs_, static_cast<size_t>(kTreeMaxRows) * sizeof(float2)));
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
  const size_t max_q_cols = std::max<size_t>(12288, cfg_.n_expert_used * 4096);
  d_x_q8_          = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, B * (max_q_cols / 32) * sizeof(BlockQ8_1)));
  d_shortcut_q8_   = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, B * (E / 32) * sizeof(BlockQ8_1)));
  d_x_pq8_.i8      = static_cast<int8_t*>(AllocTracked(owned_allocs_, B * max_q_cols));
  d_x_pq8_.sc      = alloc_f(B * (max_q_cols / 32));
  d_shortcut_pq8_.i8 = static_cast<int8_t*>(AllocTracked(owned_allocs_, B * E));
  d_shortcut_pq8_.sc = alloc_f(B * (E / 32));
  d_moe_norm_      = alloc_f(B * cfg_.moe_latent_size);
  d_bf16_w_        = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(12288) * E * sizeof(uint16_t)));
  d_bf16_x_        = static_cast<uint16_t*>(AllocTracked(owned_allocs_, B * 12288 * sizeof(uint16_t)));
  if (opts_.overlap_moe) {
    d_x_q8_moe_      = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, B * ((cfg_.n_expert_used * 4096) / 32) * sizeof(BlockQ8_1)));
    d_x_pq8_moe_.i8  = static_cast<int8_t*>(AllocTracked(owned_allocs_, B * cfg_.n_expert_used * 4096));
    d_x_pq8_moe_.sc  = alloc_f(B * ((cfg_.n_expert_used * 4096) / 32));
    d_bf16_w_moe_    = static_cast<uint16_t*>(AllocTracked(owned_allocs_, static_cast<size_t>(E) * E * sizeof(uint16_t)));
    d_bf16_x_moe_    = static_cast<uint16_t*>(AllocTracked(owned_allocs_, B * E * sizeof(uint16_t)));
  }

  // Grouped-Expert Planar MXFP4 iu8 WMMA MoE scratch
  const size_t P_max = B * cfg_.n_expert_used;
  const size_t T_max = (P_max + 31) / 32 + cfg_.n_expert;
  moe_sc_.exp_cnt        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.exp_off        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.exp_cur        = static_cast<int32_t*>(AllocTracked(owned_allocs_, cfg_.n_expert * sizeof(int32_t)));
  moe_sc_.tile_exp       = static_cast<int32_t*>(AllocTracked(owned_allocs_, T_max * sizeof(int32_t)));
  moe_sc_.tile_off       = static_cast<int32_t*>(AllocTracked(owned_allocs_, T_max * sizeof(int32_t)));
  moe_sc_.tile_cnt       = static_cast<int32_t*>(AllocTracked(owned_allocs_, T_max * sizeof(int32_t)));
  moe_sc_.total_tiles    = static_cast<int32_t*>(AllocTracked(owned_allocs_, sizeof(int32_t)));
  moe_sc_.unsort_pos     = static_cast<int32_t*>(AllocTracked(owned_allocs_, P_max * sizeof(int32_t)));
  moe_sc_.sorted_tok     = static_cast<int32_t*>(AllocTracked(owned_allocs_, P_max * sizeof(int32_t)));
  moe_sc_.sorted_lat_q8  = static_cast<BlockQ8_1*>(AllocTracked(owned_allocs_, P_max * (cfg_.moe_latent_size / 32) * sizeof(BlockQ8_1)));
  if (opts_.moe_bf16) {
    moe_sc_.sorted_lat_bf16 = static_cast<uint16_t*>(AllocTracked(owned_allocs_, P_max * cfg_.moe_latent_size * sizeof(uint16_t)));
    moe_sc_.sorted_h_bf16   = static_cast<uint16_t*>(AllocTracked(owned_allocs_, P_max * 4096 * sizeof(uint16_t)));
  } else {
    moe_sc_.sorted_lat_pq8.i8 = static_cast<int8_t*>(AllocTracked(owned_allocs_, P_max * cfg_.moe_latent_size));
    moe_sc_.sorted_lat_pq8.sc = alloc_f(P_max * (cfg_.moe_latent_size / 32));
    moe_sc_.sorted_h_pq8.i8   = static_cast<int8_t*>(AllocTracked(owned_allocs_, P_max * 4096));
    moe_sc_.sorted_h_pq8.sc   = alloc_f(P_max * (4096 / 32));
  }
  moe_sc_.sorted_lat_out = alloc_f(P_max * cfg_.moe_latent_size);

  if (!d_logits_ || !d_bf16_w_ || !d_x_q8_ || !dsa_sc_.scores || !dsa_sc_.keep_ids[1] || !d_mqa_splitk_ || !moe_sc_.sorted_lat_out) {
    if (err) *err = "OOM allocating activation scratch";
    return false;
  }

  if (!opts_.mmproj_path.empty()) {
    if (!vision_.Load(opts_.mmproj_path, stream_, blas_, err)) {
      Unload();
      return false;
    }
  }

  std::fprintf(stderr,
               "[tobu-nemochonk] Loaded %s: %u layers (%zu GDP, %zu MQA+DSA), quant(gdp=%s/%s/%s/%s,attn=%s,dense=%s,shexp=%s,lat=%s,head=%s,rtr=%s,rescore=%d,dq4=%d,ovmoe=%d), weights=%.2f GiB, active=%.3f GB/tok, max_ctx=%u\n",
               gguf_path.c_str(), cfg_.block_count, gdp_state_.size(), kv_k_.size(),
               QuantModeName(opts_.quant_gdp_q), QuantModeName(opts_.quant_gdp_k),
               QuantModeName(opts_.quant_gdp_v), QuantModeName(opts_.quant_gdp_og),
               QuantModeName(opts_.quant_attn), QuantModeName(opts_.quant_dense),
               QuantModeName(opts_.quant_shexp), QuantModeName(opts_.quant_latent),
               QuantModeName(opts_.quant_lmhead), QuantModeName(opts_.quant_router),
               opts_.head_rescore_k, opts_.draft_q4_head ? 1 : 0, opts_.overlap_moe ? 1 : 0,
               static_cast<double>(weight_bytes_gpu_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(active_trunk_bytes) / 1e9,
               opts_.max_context);
  return true;
}

void NemoEngine::Reset() {
  if (!gdp_state_.empty()) {
    (void)hipMemsetAsync(gdp_state_[0], 0, gdp_state_.size() * gdp_layer_elems_ * sizeof(float), stream_);
    (void)hipMemsetAsync(gdp_conv_[0],  0, gdp_conv_.size() * conv_layer_elems_ * sizeof(float), stream_);
  }
  gdp_map_.Reset();
  pos_ = 0;
  tokens_.clear();
  turn_gen_start_ = 0;
  has_logits_ = false;
  has_prev_h_ = false;
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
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
                             static_cast<int>(cfg_.n_embd), screen_margin, stream_);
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
      "lm_head", "mtp_draft", "mtp_rollback", "memcpy_other"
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
                             bool save_rb_slots, const TreeFork& fork) {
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
                                int n_tokens, int pos_start, const TreeFork& fork) {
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

    LaunchKvAppend(d_k_, d_v_, d_idx_k_,
                   kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                   n_tokens, pos_start, cfg_.head_dim, cfg_.indexer_head_dim, stream_);
  }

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
                             cfg_.indexer_n_head, cfg_.indexer_head_dim, w_scale, stream_, fork);
    }
    topk_ptr = d_idx_topk_;
  }

  {
    ProfScope ps(this, ProfPhase::MQA_ATTN);
    LaunchMqaAttention(d_q_, kv_k_[l.attn_idx], kv_v_[l.attn_idx], topk_ptr, d_buf_a_, d_mqa_splitk_,
                       n_tokens, pos_start, n_kv, cfg_.indexer_top_k,
                       cfg_.n_head, cfg_.head_dim, stream_, fork);
  }
  {
    ProfScope ps(this, ProfPhase::MQA_PROJ);
    RunLinear(l.wo, d_buf_a_, nullptr, out, n_tokens);
  }
}

void NemoEngine::RunRoutedMoe(const DevLayer& l, const float* routed, const BlockQ8_1* routed_q8,
                              const PlanarActQ8* routed_pq8,
                              float* out_moe, int n_tokens, hipStream_t s, bool profile_phases) {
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
                                  n_tokens, cfg_.n_expert_used, cfg_.moe_latent_size, 4096, s);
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
                                   const TreeFork& fork) {
  {
    ProfScope ps(this, ProfPhase::EMBED_HC);
    (void)hipMemcpyAsync(d_tok_ids_, ids_host, n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
    LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_tok_ids_, d_x_, n_tokens, cfg_.n_embd, stream_);
    OverlayVisionEmbeddings(ids_host, n_tokens, d_x_);
    LaunchInitStreams3(d_x_, d_streams_, n_tokens, cfg_.n_embd, stream_, UseHcBf16());
  }
  ForwardTrunkChunkDev(d_tok_ids_, n_tokens, pos_start, compute_logits, logits_token_idx,
                       save_rb_slots, /*embeds_ready=*/true, screen_logits, screen_margin, fork);
}

void NemoEngine::ForwardTrunkChunkDev(const int32_t* d_ids, int n_tokens, int pos_start,
                                      bool compute_logits, int logits_token_idx,
                                      bool save_rb_slots, bool embeds_ready,
                                      bool screen_logits, double screen_margin,
                                      const TreeFork& fork) {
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
    bool do_overlap = opts_.overlap_moe && l.has_moe && (moe_stream_ != nullptr) && (n_tokens <= kTreeMaxRows);

    if (do_overlap) {
      (void)hipEventRecord(ev_moe_start_, stream_);
      (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
      RunRoutedMoe(l, d_shortcut_, sc_q8_opt, &d_shortcut_pq8_, d_moe_out_, n_tokens, moe_stream_, false);
      (void)hipEventRecord(ev_moe_done_, moe_stream_);
    }

    if (l.is_recr) {
      RunGdpBlock(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_cur_, n_tokens, save_rb_slots, fork);
    } else {
      RunMqaDsaBlock(l, d_x_, q8_opt, hc_write_q8 ? &d_x_pq8_ : nullptr, d_cur_, n_tokens, pos_start, fork);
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
        if (do_overlap) {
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
    (void)hipMemcpyAsync(d_h_last_, d_x_ + static_cast<size_t>(logits_token_idx) * cfg_.n_embd,
                         cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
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
                                 const TreeFork& fork) {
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
    LaunchKvAppend(d_k_, d_v_, d_idx_k_,
                   kv_k_[l.attn_idx], kv_v_[l.attn_idx], idx_k_[l.attn_idx],
                   n_tokens, pos_start, cfg_.head_dim, cfg_.indexer_head_dim, stream_);
    return;
  }

  // Overlap blk.40 Routed-MoE on moe_stream_ concurrently with MQA+DSA+SharedExpert (exact FP32 order!)
  const bool mtp_overlap = (opts_.overlap_moe && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr &&
                            moe_stream_ != nullptr && n_tokens <= kTreeMaxRows &&
                            (compute_draft_tok || h_next_dev != nullptr));
  if (mtp_overlap) {
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_shortcut_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    const PlanarActQ8* rpq = nullptr;
    if (l.ffn_latent_down.pq8.w != nullptr || l.ffn_latent_down.piq4.w != nullptr) {
      LaunchQuantizePlanarQ8(d_shortcut_, d_shortcut_pq8_, n_tokens, cfg_.n_embd, stream_);
      rpq = &d_shortcut_pq8_;
    }
    (void)hipEventRecord(ev_moe_start_, stream_);
    (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
    RunRoutedMoe(l, d_shortcut_, nullptr, rpq, d_moe_out_, n_tokens, moe_stream_, false);
    (void)hipEventRecord(ev_moe_done_, moe_stream_);

    RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, n_tokens, pos_start, fork);
    LaunchAddInplace(d_x_, d_buf_a_, n_tokens * cfg_.n_embd, stream_);
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, n_tokens, cfg_.n_embd, cfg_.rms_eps, stream_);
    RunSharedExpert(l, d_cur_, nullptr, nullptr, d_buf_b_, n_tokens);
    (void)hipStreamWaitEvent(stream_, ev_moe_done_, 0);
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
  RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, n_tokens, pos_start, fork);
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
  ProfScope ps_mtp(this, ProfPhase::MTP_DRAFT);
  const auto& l = layers_[cfg_.n_layer];  // blk.40
  LaunchEmbedLookup(tok_embd_.ptr, tok_embd_.type, d_tok_in, d_x_, 1, cfg_.n_embd, stream_);
  LaunchRmsNorm(d_x_, static_cast<const float*>(l.nextn_enorm.ptr), d_buf_a_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchRmsNorm(h_prev_dev, static_cast<const float*>(l.nextn_hnorm.ptr), d_buf_b_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  LaunchConcat2(d_buf_a_, d_buf_b_, d_concat_, 1, cfg_.n_embd, cfg_.n_embd, stream_);
  RunLinear(l.nextn_eh_proj, d_concat_, nullptr, d_x_, 1);

  LaunchRmsNorm(d_x_, static_cast<const float*>(l.attn_norm.ptr), d_cur_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
  if (opts_.overlap_moe && l.has_moe && l.ffn_pre_exp_norm.ptr != nullptr && moe_stream_ != nullptr) {
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_pre_exp_norm.ptr), d_shortcut_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
    const PlanarActQ8* rpq = nullptr;
    if (l.ffn_latent_down.pq8.w != nullptr || l.ffn_latent_down.piq4.w != nullptr) {
      LaunchQuantizePlanarQ8(d_shortcut_, d_shortcut_pq8_, 1, cfg_.n_embd, stream_);
      rpq = &d_shortcut_pq8_;
    }
    (void)hipEventRecord(ev_moe_start_, stream_);
    (void)hipStreamWaitEvent(moe_stream_, ev_moe_start_, 0);
    RunRoutedMoe(l, d_shortcut_, nullptr, rpq, d_moe_out_, 1, moe_stream_, false);
    (void)hipEventRecord(ev_moe_done_, moe_stream_);

    RunMqaDsaBlock(l, d_cur_, nullptr, nullptr, d_buf_a_, 1, pos);
    LaunchAddInplace(d_x_, d_buf_a_, cfg_.n_embd, stream_);
    LaunchRmsNorm(d_x_, static_cast<const float*>(l.ffn_norm.ptr), d_cur_, 1, cfg_.n_embd, cfg_.rms_eps, stream_);
    RunSharedExpert(l, d_cur_, nullptr, nullptr, d_buf_b_, 1);
    (void)hipStreamWaitEvent(stream_, ev_moe_done_, 0);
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
  ForwardMtpBatch(&tok, h_in_dev, 1, pos, h_out_dev, false, nullptr);
  ProfScope ps_mtp(this, ProfPhase::MTP_DRAFT);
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
  const float beta = std::max(0.25f, 0.7f - 0.1f * static_cast<float>(step));
  LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 1, static_cast<int>(cfg_.n_vocab), beta, stream_);
  DraftPair dp{};
  (void)hipMemcpyAsync(&dp, d_draft_pairs_, sizeof(DraftPair), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return dp;
}

std::pair<DraftPair, DraftPair> NemoEngine::ProposeDraftPair(int32_t t0, int32_t t1, const float* h0_dev, int pos,
                                                             float* h_out_2_dev) {
  // Copy shared h0 into both rows of h_out_2_dev, then run batched m=2 sibling draft with TreeFork::Siblings()!
  (void)hipMemcpyAsync(h_out_2_dev, h0_dev, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  (void)hipMemcpyAsync(h_out_2_dev + cfg_.n_embd, h0_dev, cfg_.n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream_);
  const int32_t pair_ids[2] = {t0, t1};
  ForwardMtpBatch(pair_ids, h_out_2_dev, 2, pos, h_out_2_dev, false, nullptr, TreeFork::Siblings());
  ProfScope ps_mtp(this, ProfPhase::MTP_DRAFT);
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
  const float beta = std::max(0.25f, 0.7f - 0.1f * 1.0f);
  LaunchDraftRankTop2(d_logits_batch_, d_draft_rank_tmp_, d_draft_pairs_, 2, static_cast<int>(cfg_.n_vocab), beta, stream_);
  DraftPair out[2]{};
  (void)hipMemcpyAsync(out, d_draft_pairs_, 2 * sizeof(DraftPair), hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return {out[0], out[1]};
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

  auto t1 = std::chrono::steady_clock::now();
  double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  if (out_us) *out_us = elapsed_us;
  ProfFlush();
  if (prof_enabled_ && eval_toks > 0) {
    ProfDump("PREFILL", 0, eval_toks, elapsed_us / 1000.0, prev_ms, prev_calls);
  }
  return true;
}

bool NemoEngine::EvalToken(int32_t tok) {
  if (pos_ >= static_cast<int>(opts_.max_context)) return false;
  ForwardTrunkChunk(&tok, 1, pos_, true, 0);
  (void)hipStreamSynchronize(stream_);
  tokens_.push_back(tok);
  ++pos_;
  has_logits_ = true;
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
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
      const int budget = std::min({ctx_left, TreeRows(rem), kTreeMaxRows});
      const bool allow_pair = (ctx_left >= 3);
      TreeWindow w = PlanTree2(first_tok, propose_one, propose_pair, rem, budget, allow_pair);

      if (w.count == 1) {
        ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, /*save_rb_slots=*/false, /*screen_logits=*/true, 0.0);
        cached_next_tok = ArgmaxCurrentLogits();
        has_cached_next = true;
        draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr) ? head_sc_.rough : d_logits_;
        tokens_.push_back(first_tok);
        ++pos_;
        continue;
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
      const int max_extra = max_tokens - static_cast<int>(st.tokens.size());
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
                                cfg_.head_dim, cfg_.indexer_head_dim, stream_);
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

int32_t ArgmaxCpu(const float* logits, int vocab) {
  float best_v = -1e30f;
  int32_t best_id = 0;
  for (int i = 0; i < vocab; ++i) {
    if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
  }
  return best_id;
}

}  // namespace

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
  const double screen_margin = (greedy && !has_pen) ? 0.0 : (-32.0 - std::fabs(static_cast<double>(sp.presence_penalty)));

  int rem = std::min(depth, max_tokens_left - 1);
  rem = std::min(rem, static_cast<int>(opts_.max_context) - pos_ - 1);
  if (rem <= 0) {
    // Advance trunk by 1 token so d_logits_ & d_h_last_ are ready for next call
    if (pos_ < static_cast<int>(opts_.max_context)) {
      if (HasMtp() && opts_.draft_depth > 0 && has_prev_h_) {
        ForwardMtpBatch(&first_tok, d_h_last_, 1, pos_ - 1, nullptr, false, nullptr);
      }
      ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, false, can_screen, screen_margin);
      (void)hipStreamSynchronize(stream_);
      tokens_.push_back(first_tok);
      ++pos_;
      has_prev_h_ = true;
    }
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
    const int budget = std::min({ctx_left, TreeRows(rem), kTreeMaxRows});
    const bool allow_pair = (ctx_left >= 3);
    TreeWindow w = PlanTree2(first_tok, propose_one, propose_pair, rem, budget, allow_pair);

    if (w.count == 1) {
      ForwardTrunkChunk(&first_tok, 1, pos_, true, 0, /*save_rb_slots=*/false, can_screen, screen_margin);
      (void)hipStreamSynchronize(stream_);
      draft_prior_dev_ = (last_lm_head_used_screen_ && head_sc_.rough != nullptr) ? head_sc_.rough : d_logits_;
      tokens_.push_back(first_tok);
      ++pos_;
      has_prev_h_ = true;
      st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      return st;
    }

    (void)hipMemcpyAsync(d_verify_ids_, w.tokens, static_cast<size_t>(w.count) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);
    ForwardTrunkChunkDev(d_verify_ids_, w.count, pos_, false, 0, /*save_rb_slots=*/true,
                         /*embeds_ready=*/false, false, 0.0, w.fork);
    (void)hipMemcpyAsync(d_h_prev_chunk_, d_x_,
                         static_cast<size_t>(w.count) * cfg_.n_embd * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    RunLmHead(d_h_prev_chunk_, has_legacy_q8_1_ ? d_x_q8_ : nullptr, &d_x_pq8_, w.count, d_logits_batch_,
              can_screen, screen_margin);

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
      host_logits_buf_.resize(static_cast<size_t>(w.count) * vocab);
      (void)hipMemcpyAsync(host_logits_buf_.data(), d_logits_batch_,
                           static_cast<size_t>(w.count) * vocab * sizeof(float),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);

      while (true) {
        float* lk = host_logits_buf_.data() + static_cast<size_t>(cur) * vocab;
        if (has_pen) {
          ApplyPenaltiesToSlice(lk, vocab, sp, tokens_, turn_gen_start_, committed_ids, depth_acc + 1);
        }
        int32_t draw = 0;
        if (greedy) {
          draw = ArgmaxCpu(lk, vocab);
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
                            cfg_.head_dim, cfg_.indexer_head_dim, stream_);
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
    pos_ += depth_acc + 1;
    has_prev_h_ = true;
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
  pos_ += committed;
  has_prev_h_ = true;

  st.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  return st;
}

size_t NemoEngine::SaveSnapshot(int slot_id) {
  CanonicalizeGdpBank();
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
  for (size_t i = 0; i < kv_k_.size() && pos_ > 0; ++i) {
    size_t row_kv = static_cast<size_t>(pos_) * cfg_.head_dim * sizeof(uint16_t);
    size_t row_ix = static_cast<size_t>(pos_) * cfg_.indexer_head_dim * sizeof(uint16_t);
    (void)hipMemcpy(snap.kv_k_bytes.data() + i * row_kv, kv_k_[i], row_kv, hipMemcpyDeviceToHost);
    (void)hipMemcpy(snap.kv_v_bytes.data() + i * row_kv, kv_v_[i], row_kv, hipMemcpyDeviceToHost);
    (void)hipMemcpy(snap.idx_k_bytes.data() + i * row_ix, idx_k_[i], row_ix, hipMemcpyDeviceToHost);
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
  pos_ = snap.pos;
  tokens_ = snap.tokens;
  turn_gen_start_ = tokens_.size();
  has_logits_ = snap.has_logits;
  has_prev_h_ = (pos_ > 0);
  has_cached_sampled_ = false;
  draft_prior_dev_ = nullptr;
  last_lm_head_used_screen_ = false;
  gdp_map_.Reset();
  if (!snap.gdp_bytes.empty()) {
    (void)hipMemcpy(gdp_state_[0], snap.gdp_bytes.data(), snap.gdp_bytes.size(), hipMemcpyHostToDevice);
  }
  if (!snap.conv_bytes.empty()) {
    (void)hipMemcpy(gdp_conv_[0], snap.conv_bytes.data(), snap.conv_bytes.size(), hipMemcpyHostToDevice);
  }
  for (size_t i = 0; i < kv_k_.size() && pos_ > 0; ++i) {
    size_t row_kv = static_cast<size_t>(pos_) * cfg_.head_dim * sizeof(uint16_t);
    size_t row_ix = static_cast<size_t>(pos_) * cfg_.indexer_head_dim * sizeof(uint16_t);
    (void)hipMemcpy(kv_k_[i], snap.kv_k_bytes.data() + i * row_kv, row_kv, hipMemcpyHostToDevice);
    (void)hipMemcpy(kv_v_[i], snap.kv_v_bytes.data() + i * row_kv, row_kv, hipMemcpyHostToDevice);
    (void)hipMemcpy(idx_k_[i], snap.idx_k_bytes.data() + i * row_ix, row_ix, hipMemcpyHostToDevice);
  }
  (void)hipMemcpy(d_h_last_, snap.h_last.data(), cfg_.n_embd * sizeof(float), hipMemcpyHostToDevice);
  if (has_logits_ && !snap.logits.empty()) {
    (void)hipMemcpy(d_logits_, snap.logits.data(), cfg_.n_vocab * sizeof(float), hipMemcpyHostToDevice);
  }
  return true;
}

void NemoEngine::DropSnapshot(int slot_id) {
  snapshots_.erase(slot_id);
}

}  // namespace tobu::nemo
