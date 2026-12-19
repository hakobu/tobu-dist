// tobu (TOB-71): siehe dflash.hpp. Copyright (c) 2026 hakobu, Apache-2.0.
// Rechenweg des Entwurfsmodells nach z-lab/dflash (MIT) und llama.cpp dflash.cpp/dflash2.cpp (MIT); eigener Code.
#include "kernels/rocm/dflash.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>

#include "kernels/rocm/dflash_kernels.hpp"
#include "qwen/draft_vocab/draft_vocab.hpp"
#include "kernels/rocm/kernels.hpp"

namespace gufo::models::flash_next_iq::rocm {
namespace {

namespace dk = dflash_kernels;
using core::GgmlType;

constexpr std::uint32_t kBlock = 8;          ///< Anker + 7 Masken
constexpr std::uint32_t kExtraRows = speculative_iq::kDraftVocabExtraRows;  ///< Tabelle der Anfrage (kleiner Kopf)
constexpr std::uint32_t kCommitRows = 256;
constexpr std::uint32_t kHoldRows = 64;      ///< vorgemerkte Zielzeilen je Session (Dflash::Hold)   ///< Zeilen je Übernahme-Stück (begrenzt den Arbeitsspeicher)
constexpr std::size_t kTail = 4096;          ///< wie DeviceModel: der GEMM-Kern liest über das Zeilenende hinaus

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr)
    *error_msg = std::string("DFlash2 ") + what + ": " + hipGetErrorString(err);
  return false;
}

bool EmbedType(GgmlType t, WeightType* out) {
  switch (t) {
    case GgmlType::kBF16: *out = WeightType::kBF16; return true;
    case GgmlType::kF16: *out = WeightType::kF16; return true;
    case GgmlType::kQ8_0: *out = WeightType::kQ8_0; return true;
    case GgmlType::kIQ4_NL: *out = WeightType::kIQ4_NL; return true;
    case GgmlType::kIQ4_XS: *out = WeightType::kIQ4_XS; return true;
    case GgmlType::kQ6_K: *out = WeightType::kQ6_K; return true;
    case GgmlType::kF32: *out = WeightType::kF32; return true;
    default: return false;
  }
}

std::int64_t NowMicros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

void DflashProf::Start() {
  if (on)
    last = NowMicros();
}

void DflashProf::Mark(Phase p, hipStream_t s) {
  if (!on)
    return;
  (void)hipStreamSynchronize(s);
  const std::int64_t now = NowMicros();
  us[p] += static_cast<double>(now - last);
  last = now;
}

void DflashProf::Calib(std::span<const float> confidence, std::uint32_t accepted) {
  if (!on)
    return;
  for (std::size_t i = 0; i < confidence.size(); ++i) {
    const auto b = static_cast<std::size_t>(std::clamp(confidence[i] * 10.0F, 0.0F, 9.0F));
    calib_n[b] += 1;
    calib_ok[b] += i < accepted;
  }
}

void DflashProf::Round(std::uint32_t window_slots, std::size_t tokens) {
  if (!on)
    return;
  slots += window_slots;
  drafted += tokens;
  if (++rounds < kEvery)
    return;
  static constexpr const char* kNames[kCount] = {"embed", "pre", "qkv", "score", "attend", "out", "ffn", "selector",
                                                 "head", "topk", "copy", "host", "commit_fc", "commit_kv", "catchup",
                                                 "verify", "finish"};
  const double n = static_cast<double>(rounds);
  double sum = 0.0;
  std::string line;
  for (int i = 0; i < kCount; ++i) {
    char buf[48];
    std::snprintf(buf, sizeof buf, " %s=%.2f", kNames[i], us[i] / n / 1000.0);
    line += buf;
    sum += us[i];
  }
  line += " calib(ok/n je Zehntel)=";
  for (int i = 0; i < 10; ++i)
    line += std::to_string(calib_ok[i]) + "/" + std::to_string(calib_n[i]) + (i < 9 ? "," : "");
  std::fprintf(stderr, "dflash-prof rounds=%llu slots=%.0f drafted=%.2f ms/round=%.2f:%s\n",
               static_cast<unsigned long long>(rounds), static_cast<double>(slots) / n,
               static_cast<double>(drafted) / n, sum / n / 1000.0, line.c_str());
  *this = DflashProf{.on = true};
}

/// Der Entwerfer nutzt Executor::Dense und damit dessen Zwischenspeicher für quantisierte Eingaben. Nach jedem Lauf
/// steht die Platzwahl wieder wie vorher und kein Zwischenstand zeigt auf überschriebene Puffer: der nächste
/// Trunk-Durchgang (auch ein aufgezeichneter Graph) rechnet, als wäre nichts gelaufen.
struct Dflash::Quiet {
  const Executor& e;
  unsigned slot;
  explicit Quiet(const Executor& exec) : e(exec), slot(exec.q8_slot_) { Drop(); }
  ~Quiet() {
    Drop();
    e.q8_slot_ = slot;
  }
  void Drop() const {
    e.DropReadyQ8();
    e.q8t_src_ = nullptr;
    e.half_src_ = nullptr;
  }
};

DflashContext::~DflashContext() {
  for (auto& g : draft_graph_)
    if (g != nullptr)
      (void)hipGraphExecDestroy(g);
  for (auto* p : k_)
    (void)hipFree(p);
  for (auto* p : v_)
    (void)hipFree(p);
  if (hold_ != nullptr)
    (void)hipFree(hold_);
}

Dflash::~Dflash() {
  if (exec_ != nullptr)
    exec_->SetTaps({}, nullptr, 0);
  for (void* p : allocations_)
    (void)hipFree(p);
  for (void* p : pinned_)
    (void)hipHostFree(p);
}

std::unique_ptr<Dflash> Dflash::Create(Executor& exec, const DeviceModel& model, const core::GgufReader& reader,
                                       std::string* error_msg) {
  const Config& c = model.config();
  auto weights = DflashWeights::Bind(reader, c, error_msg);
  if (!weights)
    return nullptr;
  std::unique_ptr<Dflash> d(new Dflash());
  d->model_ = &model;
  d->w_ = std::move(*weights);
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr)
      *error_msg = "DFlash2: " + m;
    return nullptr;
  };
  WeightType type{};
  if (!EmbedType(model.token_embd().type, &type))
    return fail("Format der Token-Einbettung des Zielmodells wird nicht unterstützt");
  const std::size_t widest =
      std::max<std::size_t>({d->w_.hidden, d->w_.ffn, std::size_t{d->w_.heads} * d->w_.head_dim});
  // Dense legt quantisierte Eingaben in Puffer, die nach dem breitesten Zielgewicht bemessen sind.
  if (d->w_.heads % d->w_.kv_heads != 0 || d->w_.heads / d->w_.kv_heads > dk::kMaxGroup)
    return fail("Kopf-Gruppen des Entwurfsmodells werden nicht unterstützt");
  if (widest > model.max_q8_cols() || exec.max_speculative() < 2 || exec.max_batch() < kBlock)
    return fail("Zwischenspeicher des Zielmodells sind für den Entwurf zu klein");
  // Resolve effective causal mode BEFORE deriving dependent defaults (tap_shift, cut_, tap_mixed).
  if (const char* ce = std::getenv("TOBU_FNX_DFLASH_CAUSAL")) {
    if (std::strcmp(ce, "0") == 0)
      d->w_.causal = false;
    else if (std::strcmp(ce, "1") == 0)
      d->w_.causal = true;
  }
  // GGUF-Wert L:
  // - Non-causal (Flash-Next): Residuum nach Schicht L (0-basiert, MeanStreams), SHIFT=0.
  // - Causal (Qwen4-35B-A3B-Dflash2): normalisierter Block-Eingang `s_.mixed` von Schicht L (= target_layer_ids + 1,
  //   d. h. GGUF target_layers [20,24,28,32,36] -> ReadTap bei il=20,24,28,32,36 -> tap_layers_ = L - 1, SHIFT=-1).
  const char* shift_env = std::getenv("TOBU_FNX_DFLASH_TAP_SHIFT");
  const int tap_shift = shift_env != nullptr ? static_cast<int>(std::strtol(shift_env, nullptr, 10))
                                             : (d->w_.causal ? -1 : 0);
  std::vector<std::uint32_t> layers;
  for (const auto t : d->w_.taps) {
    const int shifted_l = static_cast<int>(t) + tap_shift;
    if (shifted_l < 0 || static_cast<std::uint32_t>(shifted_l + 1) >= c.num_layers)
      return fail("Tap-Schicht nach Verschiebung außerhalb der Zielschichten");
    const std::uint32_t layer = static_cast<std::uint32_t>(shifted_l);
    if (c.IsPleLayer(layer + 1))
      return fail("Tap vor der PLE-Schicht wird nicht unterstützt");
    layers.push_back(layer);
  }
  if (d->w_.causal)
    d->cut_ = 0.40F;
  if (const char* e = std::getenv("TOBU_FNX_DFLASH_CUT")) {
    const float v = std::strtof(e, nullptr);
    if (v >= 0.0F && v <= 1.0F)
      d->cut_ = v;
  }
  if (const char* e = std::getenv("TOBU_FNX_DFLASH_SAMPLED_CUT")) {
    const float v = std::strtof(e, nullptr);
    if (v >= 0.0F && v <= 1.0F)
      d->sampled_cut_ = v;
  } else if (const char* fast = std::getenv("TOBU_Q4_FAST"); fast != nullptr && fast[0] == '1') {
    d->sampled_cut_ = 0.25F;
  }
  const char* vocab = std::getenv("TOBU_FNX_DFLASH_VOCAB");
  const char* mode = std::getenv("TOBU_FNX_DFLASH_MODE");
  d->auto_source_ = !(mode != nullptr && std::strcmp(mode, "always") == 0);
  d->mtp_first_ = mode != nullptr && std::strcmp(mode, "mtp_first") == 0;
  const char* sampled_env = std::getenv("TOBU_FNX_DFLASH_SAMPLED");
  d->sampled_allowed_ = !(sampled_env != nullptr && std::strcmp(sampled_env, "0") == 0);
  const char* skip_mtp = std::getenv("TOBU_FNX_DFLASH_SKIP_MTP");
  d->skip_mtp_catchup_ = !d->auto_source_ && skip_mtp != nullptr && std::strcmp(skip_mtp, "1") == 0;
  const char* adapt_w = std::getenv("TOBU_FNX_DFLASH_ADAPT_WIDTH");
  // Default off on MoE targets (ABBA showed B4 verify latency ~= B8 on 35B-A3B MoE, -0.8% from cap=3); opt-in via =1.
  d->adaptive_width_ = adapt_w != nullptr && std::strcmp(adapt_w, "1") == 0;
  const char* carry_e = std::getenv("TOBU_FNX_DFLASH_PASS_CARRY");
  d->pass_carry_ = !(carry_e != nullptr && std::strcmp(carry_e, "0") == 0);
  const char* plain_e = std::getenv("TOBU_FNX_SPEC_PLAIN_FLOOR");
  d->plain_backoff_ = !(plain_e != nullptr && std::strcmp(plain_e, "0") == 0);
  if (const char* dump = std::getenv("TOBU_FNX_DFLASH_DUMP"); dump != nullptr && dump[0] != '\0') {
    d->dump_path_ = dump;
    if (const char* lim = std::getenv("TOBU_FNX_DFLASH_DUMP_LIMIT")) {
      const long v = std::strtol(lim, nullptr, 10);
      if (v > 0 && v <= 64)
        d->dump_limit_ = static_cast<std::uint32_t>(v);
    }
    std::remove(d->dump_path_.c_str());
  }
  const char* grammar = std::getenv("TOBU_FNX_DFLASH_GRAMMAR");
  // 0 = aus bei Grammatik, 1 = immer an, Standard (leer/phase) = 2 (phasengesteuert: Freitext/Denken/Roh-Parameter)
  d->grammar_mode_ = (grammar == nullptr || std::strcmp(grammar, "phase") == 0) ? 2
                     : (std::strcmp(grammar, "1") == 0 ? 1 : 0);
  const char* prof = std::getenv("TOBU_FNX_DFLASH_PROF");
  d->prof_.on = prof != nullptr && std::strcmp(prof, "1") == 0;
  d->small_head_ = !model.draft_output().empty() && !(vocab != nullptr && std::strcmp(vocab, "full") == 0);
  d->exec_ = &exec;
  if (!d->Upload(reader, error_msg))
    return nullptr;
  const char* tap_src_env = std::getenv("TOBU_FNX_DFLASH_TAP_SRC");
  const bool tap_mixed = tap_src_env != nullptr ? std::strcmp(tap_src_env, "mixed") == 0 : d->w_.causal;
  exec.SetTaps(std::move(layers), d->taps_, d->tap_rows_, tap_mixed);
  return d;
}

bool Dflash::Upload(const core::GgufReader&, std::string* error_msg) {
  bool ok = true;
  const auto device = [&](std::size_t n) -> void* {
    void* p = nullptr;
    if (!ok || !Check(hip::AllocateDevice(&p, n), "Speicher", error_msg)) {
      ok = false;
      return nullptr;
    }
    allocations_.push_back(p);
    bytes_ += n;
    return p;
  };
  const auto pinned = [&](std::size_t n) -> void* {
    void* p = nullptr;
    if (!ok || !Check(hipHostMalloc(&p, n, 0), "Host-Speicher", error_msg)) {
      ok = false;
      return nullptr;
    }
    pinned_.push_back(p);
    return p;
  };
  const auto f32 = [&](std::size_t n) { return static_cast<float*>(device(n * sizeof(float))); };
  const auto put = [&](void* dst, const void* src, std::size_t n) {
    ok = ok && Check(hipMemcpy(dst, src, n, hipMemcpyHostToDevice), "Laden", error_msg);
  };
  const auto vec = [&](const TensorRef& t) {
    const std::size_t n = t.ElementCount(), rows = t.rows * t.experts;
    std::vector<float> host(n);
    for (std::size_t r = 0; r < rows; ++r)
      DflashReadRow(t, r, std::span(host).subspan(r * t.cols, t.cols));
    auto* p = f32(n);
    if (p != nullptr)
      put(p, host.data(), n * sizeof(float));
    return p;
  };
  // `part`/`parts`: zusammenhängender Spaltenteil einer Q8_0-Matrix (fc je Tap), Werte unverändert.
  const auto matrix = [&](const TensorRef& t, std::size_t part = 0, std::size_t parts = 1) {
    DeviceTensor d;
    const std::size_t row = t.RowBytes() / parts, n = row * t.rows;
    auto* p = static_cast<std::uint8_t*>(device(n + kTail));
    if (p == nullptr)
      return d;
    ok = ok && Check(hipMemset(p + n, 0, kTail), "Laden", error_msg);
    const auto* src = static_cast<const std::uint8_t*>(t.data) + part * row;
    if (parts == 1)
      put(p, src, n);
    else
      ok = ok && Check(hipMemcpy2D(p, row, src, t.RowBytes(), row, t.rows, hipMemcpyHostToDevice), "Laden", error_msg);
    d.data = p;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols / parts);
    d.rows = static_cast<std::uint32_t>(t.rows);
    return d;
  };
  const std::size_t h = w_.hidden, qd = std::size_t{w_.heads} * w_.head_dim, kd = std::size_t{w_.kv_heads} * w_.head_dim;
  const std::size_t dyn = 4 * (h / w_.conv_group);
  for (std::size_t i = 0; i < w_.taps.size(); ++i)
    fc_.push_back(matrix(w_.fc, i, w_.taps.size()));
  fc_norm_ = vec(w_.fc_norm);
  output_norm_ = vec(w_.output_norm);
  selector_hidden_ = matrix(w_.selector_hidden);
  for (const auto& l : w_.layers) {
    Layer d{};
    d.attn_norm = vec(l.attn_norm);
    d.q_norm = vec(l.q_norm);
    d.k_norm = vec(l.k_norm);
    d.ffn_norm = vec(l.ffn_norm);
    d.attn_conv_base = vec(l.attn_conv_base);
    d.ffn_conv_base = vec(l.ffn_conv_base);
    d.q = matrix(l.q);
    d.k = matrix(l.k);
    d.v = matrix(l.v);
    d.out = matrix(l.out);
    d.gate = matrix(l.gate);
    d.up = matrix(l.up);
    d.down = matrix(l.down);
    d.attn_conv_proj = matrix(l.attn_conv_proj);
    d.ffn_conv_proj = matrix(l.ffn_conv_proj);
    layers_.push_back(d);
  }
  // Nachbar-Tabellen: je Runde 7 + 7 * 16 Zeilen, vom Host gelesen; eigene Kopie statt kalter Seiten der Abbildung.
  const auto host = [](TensorRef& t, std::vector<std::uint8_t>& out) {
    const auto* p = static_cast<const std::uint8_t*>(t.data);
    out.assign(p, p + t.SizeBytes());
    t.data = out.data();
  };
  host(w_.selector_prev, prev_host_);
  host(w_.selector_next, next_host_);
  std::vector<float> freq(w_.head_dim / 2);
  for (std::size_t i = 0; i < freq.size(); ++i)
    freq[i] = static_cast<float>(std::pow(static_cast<double>(w_.rope_theta), -2.0 * static_cast<double>(i) / w_.head_dim));
  inv_freq_ = f32(freq.size());
  if (inv_freq_ != nullptr)
    put(inv_freq_, freq.data(), freq.size() * sizeof(float));

  const std::size_t B = kBlock, R = std::max(kCommitRows, kBlock);
  tap_rows_ = std::min(w_.window, exec_->max_batch());
  taps_ = f32(w_.taps.size() * tap_rows_ * h);
  part_ = f32(R * h);
  fused_ = f32(R * h);
  k_ = f32(R * kd);
  v_ = f32(R * kd);
  tokens_ = static_cast<std::int32_t*>(device(B * sizeof(std::int32_t)));
  ctrl_ = device(sizeof(dk::DraftControl));
  x_ = f32(B * h);
  n_ = f32(B * h);
  dyn_ = f32(B * dyn);
  c_ = f32(B * h);
  q_ = f32(B * qd);
  bk_ = f32(B * kd);
  bv_ = f32(B * kd);
  score_ = f32(B * w_.heads * (w_.window + B));
  soft_ = f32(dk::AttendPartsFloats(B, w_.heads, w_.head_dim));
  ctx_ = f32(B * qd);
  o_ = f32(B * h);
  ffn_ = f32(B * w_.ffn);
  logits_ = f32(B * model_->config().vocab_size);
  extra_ = f32(B * kExtraRows);
  gate_ = f32(B * w_.rank);
  const std::size_t cands = B * dk::kTopLanes * dk::kTopK * sizeof(dflash::Candidate);
  cand_ = static_cast<dflash::Candidate*>(device(cands));
  cand_part_ = static_cast<dflash::Candidate*>(
      device(B * dk::kTopPartLanes * dk::kTopK * sizeof(dflash::Candidate)));
  tokens_host_ = static_cast<std::int32_t*>(pinned(B * sizeof(std::int32_t)));
  ctrl_host_ = pinned(sizeof(dk::DraftControl));
  gate_host_ = static_cast<float*>(pinned(B * w_.rank * sizeof(float)));
  extra_host_ = static_cast<float*>(pinned(B * kExtraRows * sizeof(float)));
  cand_host_ = static_cast<dflash::Candidate*>(pinned(cands));
  return ok && Check(hipDeviceSynchronize(), "Laden", error_msg);
}

std::size_t Dflash::context_bytes() const noexcept {
  const std::size_t k_elems = std::size_t{dk::KeyRingPitch(w_.window)} * w_.kv_heads * w_.head_dim;
  const std::size_t v_elems = std::size_t{w_.window} * w_.kv_heads * w_.head_dim;
  return w_.layers.size() * (k_elems + v_elems) * sizeof(__half) +
         w_.taps.size() * kHoldRows * w_.hidden * sizeof(float);
}

std::unique_ptr<DflashContext> Dflash::CreateContext(std::string* error_msg) const {
  auto ctx = std::make_unique<DflashContext>();
  const std::size_t k_bytes = std::size_t{dk::KeyRingPitch(w_.window)} * w_.kv_heads * w_.head_dim * sizeof(__half);
  const std::size_t v_bytes = std::size_t{w_.window} * w_.kv_heads * w_.head_dim * sizeof(__half);
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    __half* pk = nullptr;
    if (!Check(hip::AllocateDevice(&pk, k_bytes), "Speicher", error_msg))
      return nullptr;
    ctx->k_.push_back(pk);
    if (!Check(hipMemset(pk, 0, k_bytes), "Speicher", error_msg))
      return nullptr;
    __half* pv = nullptr;
    if (!Check(hip::AllocateDevice(&pv, v_bytes), "Speicher", error_msg))
      return nullptr;
    ctx->v_.push_back(pv);
    if (!Check(hipMemset(pv, 0, v_bytes), "Speicher", error_msg))
      return nullptr;
  }
  if (!Check(hip::AllocateDevice(&ctx->hold_, w_.taps.size() * kHoldRows * w_.hidden * sizeof(float)), "Speicher",
             error_msg))
    return nullptr;
  if (!dump_path_.empty())
    ctx->dump_tap_ring_.assign(std::size_t{w_.window} * w_.taps.size() * w_.hidden, 0.0F);
  return ctx;
}

bool Dflash::Commit(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, std::string* error_msg) const {
  if (rows == 0 || rows > exec_->TapRows()) {
    if (error_msg != nullptr)
      *error_msg = "DFlash2: keine gelesenen Zielzeilen für diese Positionen";
    return false;
  }
  if (ctx.tip() != pos)
    ctx.held_ = 0;  // Lücke: Vorgemerktes gehört nicht mehr zum Verlauf
  return Flush(ctx, error_msg) && Project(ctx, pos, rows, exec_->TapRow(0), tap_rows_, error_msg);
}

bool Dflash::Hold(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, std::string* error_msg) const {
  if (rows == 0 || rows > kHoldRows || rows > exec_->TapRows())
    return Commit(ctx, pos, rows, error_msg);
  if (ctx.tip() != pos)
    ctx.held_ = 0;
  if (ctx.held_ + rows > kHoldRows && !Flush(ctx, error_msg))
    return false;
  if (ctx.held_ == 0)
    ctx.hold_pos_ = pos;
  (void)hipGetLastError();
  dk::HoldTaps(exec_->TapRow(0), ctx.hold_, tap_rows_, kHoldRows, ctx.held_, static_cast<std::uint32_t>(fc_.size()),
               rows, w_.hidden, exec_->stream());
  ctx.held_ += rows;
  return Check(hipGetLastError(), "Vormerken", error_msg);
}

bool Dflash::Flush(DflashContext& ctx, std::string* error_msg) const {
  const std::uint32_t rows = ctx.held_;
  ctx.held_ = 0;
  return rows == 0 || Project(ctx, ctx.hold_pos_, rows, ctx.hold_, kHoldRows, error_msg);
}

bool Dflash::Project(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, const float* taps,
                     std::uint32_t stride, std::string* error_msg) const {
  const Executor& e = *exec_;
  (void)hipGetLastError();  // nur eigene Startfehler zählen
  const Quiet quiet(e);
  const hipStream_t s = e.stream();
  const std::uint32_t h = w_.hidden;
  prof_.Start();
  const std::uint32_t step = std::min(kCommitRows, w_.window);
  for (std::uint32_t r0 = 0; r0 < rows; r0 += step) {
    const std::uint32_t n = std::min(step, rows - r0);
    if (!dump_path_.empty() && !ctx.dump_tap_ring_.empty()) {
      std::vector<float> tmp(std::size_t{n} * h);
      for (std::size_t t = 0; t < fc_.size(); ++t) {
        const float* src = taps + (t * stride + r0) * h;
        if (!Check(hipMemcpyAsync(tmp.data(), src, tmp.size() * sizeof(float), hipMemcpyDeviceToHost, s), "Dump",
                   error_msg) ||
            !Check(hipStreamSynchronize(s), "Dump", error_msg))
          return false;
        for (std::uint32_t r = 0; r < n; ++r) {
          const std::size_t slot = (pos + r0 + r) % w_.window;
          std::memcpy(ctx.dump_tap_ring_.data() + (slot * fc_.size() + t) * h, tmp.data() + std::size_t{r} * h,
                      h * sizeof(float));
        }
      }
    }
    for (std::size_t t = 0; t < fc_.size(); ++t) {
      const float* src = taps + (t * stride + r0) * h;
      quiet.Drop();  // gleiche Zeiger, neue Werte
      if (!e.Dense(fc_[t], src, t == 0 ? fused_ : part_, n, error_msg))
        return false;
      if (t != 0)
        dk::AddInto(fused_, part_, n * h, s);
    }
    RmsNormRows(fused_, fc_norm_, fused_, n, h, 1, w_.rms_eps, s);
    prof_.Mark(DflashProf::kCommitFc, s);
    quiet.Drop();
    Executor::Q8Input in;
    if (!e.Quantize(fused_, n, h, &in, error_msg))
      return false;
    for (std::size_t il = 0; il < layers_.size(); ++il) {
      const Layer& l = layers_[il];
      if (!e.Dense(l.k, in, k_, error_msg) || !e.Dense(l.v, in, v_, error_msg))
        return false;
      RmsNormRows(k_, l.k_norm, k_, n * w_.kv_heads, w_.head_dim, 1, w_.rms_eps, s);
      dk::Rope(k_, inv_freq_, pos + r0, n, w_.kv_heads, w_.head_dim, s);
      dk::StoreKv(k_, v_, ctx.k_[il], ctx.v_[il], pos + r0, n, w_.kv_heads * w_.head_dim, w_.window, s);
    }
    prof_.Mark(DflashProf::kCommitKv, s);
  }
  if (!Check(hipGetLastError(), "Übernahme", error_msg))
    return false;
  if (pos != ctx.end_)
    ctx.lo_ = pos;
  ctx.end_ = pos + rows;
  if (ctx.end_ - ctx.lo_ > w_.window)
    ctx.lo_ = ctx.end_ - w_.window;
  return true;
}

bool Dflash::Body(const DflashContext& ctx, const Session* small, bool use_ctrl, int head_tier, std::string* error_msg) const {
  const Executor& e = *exec_;
  const hipStream_t s = e.stream();
  const std::uint32_t h = w_.hidden, B = kBlock, count = B * h, hd = w_.head_dim;
  const dk::Window win{ctx.lo_, ctx.end_, w_.window};
  const std::uint32_t slots = std::min(ctx.end_, w_.window);
  const auto* ctrl = static_cast<const dk::DraftControl*>(ctrl_);
  WeightType type{};
  (void)EmbedType(model_->token_embd().type, &type);
  using P = DflashProf;
  prof_.Start();
  EmbedTokens(model_->token_embd().data, type, tokens_, x_, B, h, 1, s);
  if (!dump_path_.empty() && dump_count_ < dump_limit_) {
    dump_x_emb_.resize(count);
    if (!Check(hipMemcpyAsync(dump_x_emb_.data(), x_, count * sizeof(float), hipMemcpyDeviceToHost, s), "Dump",
               error_msg))
      return false;
  }
  prof_.Mark(P::kEmbed, s);
  for (std::size_t il = 0; il < layers_.size(); ++il) {
    const Layer& l = layers_[il];
    RmsNormRows(x_, l.attn_norm, n_, B, h, 1, w_.rms_eps, s);
    if (!e.Dense(l.attn_conv_proj, n_, dyn_, B, error_msg))
      return false;
    dk::Conv(n_, dyn_, l.attn_conv_base, c_, 0, B, h, w_.conv_group, s);
    prof_.Mark(P::kPre, s);
    Executor::Q8Input in;
    if (!e.Quantize(c_, B, h, &in, error_msg) || !e.Dense(l.q, in, q_, error_msg) ||
        !e.Dense(l.k, in, bk_, error_msg) || !e.Dense(l.v, in, bv_, error_msg))
      return false;
    RmsNormRows(q_, l.q_norm, q_, B * w_.heads, hd, 1, w_.rms_eps, s);
    RmsNormRows(bk_, l.k_norm, bk_, B * w_.kv_heads, hd, 1, w_.rms_eps, s);
    if (use_ctrl) {
      dk::RopeCtrl(q_, inv_freq_, ctrl, B, w_.heads, hd, s);
      dk::RopeCtrl(bk_, inv_freq_, ctrl, B, w_.kv_heads, hd, s);
    } else {
      dk::Rope(q_, inv_freq_, ctx.end_, B, w_.heads, hd, s);
      dk::Rope(bk_, inv_freq_, ctx.end_, B, w_.kv_heads, hd, s);
    }
    prof_.Mark(P::kQkv, s);
    if (use_ctrl) {
      dk::ScoresCtrl(q_, ctx.k_[il], bk_, score_, ctrl, w_.window, B, w_.heads, w_.kv_heads, hd, s, w_.causal);
    } else {
      dk::Scores(q_, ctx.k_[il], bk_, score_, win, slots, B, w_.heads, w_.kv_heads, hd, s, w_.causal);
    }
    prof_.Mark(P::kScore, s);
    if (use_ctrl) {
      dk::AttendCtrl(score_, soft_, ctx.v_[il], bv_, ctx_, ctrl, B, w_.heads, w_.kv_heads, hd, w_.window, s);
    } else {
      dk::Attend(score_, soft_, ctx.v_[il], bv_, ctx_, slots, B, w_.heads, w_.kv_heads, hd, w_.window, s);
    }
    prof_.Mark(P::kAttend, s);
    if (!e.Dense(l.out, ctx_, o_, B, error_msg))
      return false;
    dk::Conv(o_, dyn_, l.attn_conv_base, c_, 1, B, h, w_.conv_group, s);
    dk::AddInto(x_, c_, count, s);
    prof_.Mark(P::kOut, s);

    RmsNormRows(x_, l.ffn_norm, n_, B, h, 1, w_.rms_eps, s);
    if (!e.Dense(l.ffn_conv_proj, n_, dyn_, B, error_msg))
      return false;
    dk::Conv(n_, dyn_, l.ffn_conv_base, c_, 0, B, h, w_.conv_group, s);
    if (!e.GatedDense(l.up, l.gate, c_, ffn_, B, nullptr, error_msg) || !e.Dense(l.down, ffn_, o_, B, error_msg))
      return false;
    dk::Conv(o_, dyn_, l.ffn_conv_base, c_, 1, B, h, w_.conv_group, s);
    dk::AddInto(x_, c_, count, s);
    prof_.Mark(P::kFfn, s);
  }
  RmsNormRows(x_, output_norm_, n_, B, h, 1, w_.rms_eps, s);
  if (!dump_path_.empty() && dump_count_ < dump_limit_) {
    dump_norm_out_.resize(count);
    if (!Check(hipMemcpyAsync(dump_norm_out_.data(), n_, count * sizeof(float), hipMemcpyDeviceToHost, s), "Dump",
               error_msg))
      return false;
  }
  const float* masks = n_ + h;  // Zeilen 1..7: die Maskenplätze
  // Kleiner Kopf: Tier 1 = Prefix + Tabelle der Anfrage; Tier 2 = kompakter Latin/DE-Kopf; Tier 0 = Vollkopf.
  const DeviceTensor& head = head_tier == 2 ? model_->draft_latin_output()
                             : head_tier == 1 ? model_->draft_output()
                                              : model_->output();
  Executor::Q8Input masks_q;
  if (!e.Quantize(masks, B - 1, h, &masks_q, error_msg))
    return false;
  if (head_tier == 1 && small != nullptr && !e.Dense(e.DraftTable(*small), masks_q, extra_, error_msg))
    return false;
  if (!e.Dense(selector_hidden_, masks_q, gate_, error_msg))
    return false;
  prof_.Mark(P::kSelector, s);
  static const bool draft_q3_env = [] {
    const char* e = std::getenv("TOBU_FNX_DRAFT_Q3_HEAD");
    return !(e != nullptr && e[0] == '0');
  }();
  if (draft_q3_env && model_->has_head_screen() && model_->head_screen().is_q3 &&
      masks_q.data != nullptr && B - 1 <= 8) {
    const int prefix = static_cast<int>(model_->draft_output().rows);
    if (head_tier == 2) {
      fniq_mmq::fniq_head_screen_draft_q3(
          model_->head_screen(), masks_q.data, logits_, static_cast<int>(B - 1),
          static_cast<int>(h / 32), prefix, model_->draft_latin_ids_dev(),
          static_cast<int>(model_->draft_latin_ids().size()), s);
    } else if (head_tier == 1) {
      fniq_mmq::fniq_head_screen_draft_q3(
          model_->head_screen(), masks_q.data, logits_, static_cast<int>(B - 1),
          static_cast<int>(h / 32), prefix, nullptr, 0, s);
    } else {
      fniq_mmq::fniq_head_screen_draft_q3(
          model_->head_screen(), masks_q.data, logits_, static_cast<int>(B - 1),
          static_cast<int>(h / 32), static_cast<int>(head.rows), nullptr, 0, s);
    }
  } else if (!e.Dense(head, masks_q, logits_, error_msg)) {
    return false;
  }
  prof_.Mark(P::kHead, s);
  dk::TopK(logits_, cand_part_, cand_, B - 1, head.rows, s);
  prof_.Mark(P::kTopK, s);
  return true;
}

bool Dflash::Draft(const DflashContext& ctx, std::int32_t anchor, std::uint32_t max_tokens, const SmallHead& small,
                   std::vector<std::int32_t>* out, std::string* error_msg, const SampledOpts* sampled) const {
  out->clear();
  const bool use_sampled = sampled != nullptr && sampled->sampler != nullptr && sampled->rng != nullptr &&
                           sampled->proposals != nullptr;
  if (use_sampled)
    sampled->proposals->clear();
  if (ctx.end_ == 0 || max_tokens == 0 || anchor < 0 ||
      static_cast<std::uint32_t>(anchor) >= model_->config().vocab_size) {
    if (error_msg != nullptr)
      *error_msg = "DFlash2: kein Entwurf möglich";
    return false;
  }
  (void)hipGetLastError();
  const Quiet quiet(*exec_);
  const hipStream_t s = exec_->stream();
  constexpr std::uint32_t kRows = kBlock - 1;
  int head_tier = 0;
  const Session* table = nullptr;
  if (small_head_ && small.latin && !model_->draft_latin_output().empty()) {
    head_tier = 2;
  } else if (small_head_ && small.session != nullptr && exec_->UseDraftSubset(*small.session, true) &&
             small.ids.size() <= kExtraRows) {
    head_tier = 1;
    table = small.session;
  }
  auto& prev = prev_buf_;
  prev.resize(w_.rank);
  auto& picks = picks_buf_;
  picks.clear();
  auto& lists = lists_buf_;
  lists.clear();
  auto& cands = cands_buf_;
  const bool do_dump = !dump_path_.empty() && dump_count_ < dump_limit_;
  std::vector<std::int32_t> dump_top_ids;
  std::vector<float> dump_top_logits;
  if (do_dump) {
    dump_top_ids.assign(std::size_t{kRows} * w_.top_k, -1);
    dump_top_logits.assign(std::size_t{kRows} * w_.top_k, -1e30F);
  }
  tokens_host_[0] = anchor;
  std::fill_n(tokens_host_ + 1, kRows, w_.mask_token);
  const auto slots = std::min(ctx.end_, w_.window);
  *static_cast<dk::DraftControl*>(ctrl_host_) = {ctx.lo_, ctx.end_, slots};
  const auto enqueue_body = [&](bool use_ctrl) -> bool {
    return Check(hipMemcpyAsync(tokens_, tokens_host_, kBlock * sizeof(std::int32_t), hipMemcpyHostToDevice, s),
                 "Tokens", error_msg) &&
           (!use_ctrl ||
            Check(hipMemcpyAsync(ctrl_, ctrl_host_, sizeof(dk::DraftControl), hipMemcpyHostToDevice, s), "Steuerung",
                  error_msg)) &&
           Body(ctx, table, use_ctrl, head_tier, error_msg) &&
           (head_tier != 1 || table == nullptr ||
            Check(hipMemcpyAsync(extra_host_, extra_, kRows * kExtraRows * sizeof(float), hipMemcpyDeviceToHost, s),
                  "Auswahl", error_msg)) &&
           Check(hipMemcpyAsync(gate_host_, gate_, kRows * w_.rank * sizeof(float), hipMemcpyDeviceToHost, s),
                 "Auswahl", error_msg) &&
           Check(hipMemcpyAsync(cand_host_, cand_, kRows * dk::kTopLanes * dk::kTopK * sizeof(dflash::Candidate),
                                hipMemcpyDeviceToHost, s),
                 "Auswahl", error_msg);
  };
  bool queued = false;
  const int slot = head_tier;
  if (!prof_.on && dump_path_.empty() && ctx.draft_warmed_[slot]) {
    const void* extra_ptr = table != nullptr ? exec_->DraftTable(*table).data : nullptr;
    const std::uint32_t extra_rows = table != nullptr ? exec_->DraftTable(*table).rows : 0;
    auto& graph = ctx.draft_graph_[slot];
    const bool match = graph != nullptr &&
                       (slot == 0 || (ctx.draft_extra_ptr_ == extra_ptr && ctx.draft_extra_rows_ == extra_rows));
    if (!match) {
      if (graph != nullptr) {
        (void)hipGraphExecDestroy(graph);
        graph = nullptr;
      }
      hipGraph_t captured = nullptr;
      if (Check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal), "Graph", error_msg)) {
        const bool ok = enqueue_body(true);
        const bool ended = Check(hipStreamEndCapture(s, &captured), "Graph", error_msg);
        if (ok && ended) {
          if (Check(hipGraphInstantiate(&graph, captured, nullptr, nullptr, 0), "Graph", error_msg) && slot == 1) {
            ctx.draft_extra_ptr_ = extra_ptr;
            ctx.draft_extra_rows_ = extra_rows;
          }
        }
        if (captured != nullptr)
          (void)hipGraphDestroy(captured);
      }
    }
    queued = graph != nullptr && Check(hipGraphLaunch(graph, s), "Graph", error_msg);
  } else {
    queued = enqueue_body(false);
    if (queued && !prof_.on && dump_path_.empty())
      ctx.draft_warmed_[slot] = true;
  }
  const bool launched = Check(hipGetLastError(), "Entwurf", error_msg);
  const bool done = launched & Check(hipStreamSynchronize(s), "Entwurf", error_msg);
  if (!queued || !done)
    return false;
  prof_.Mark(DflashProf::kCopy, s);
  std::int32_t last = anchor;
  const std::uint32_t n_steps = std::min(kRows, max_tokens);
  std::vector<MtpProposal> sampled_props;
  // Lokale Arbeitskopie von SamplerState & RNG: bei Fehler/MTP-Rückfall mitten im Block bleiben Originalzustand & RNG unberührt!
  std::optional<sampling::SamplerState> work_sampler;
  std::uint64_t work_rng = 0;
  if (use_sampled) {
    sampled_props.reserve(n_steps);
    work_sampler.emplace(*sampled->sampler);
    work_rng = *sampled->rng;
  }
  for (std::uint32_t i = 0; i < n_steps; ++i) {
    constexpr std::size_t kList = std::size_t{dk::kTopLanes} * dk::kTopK;
    lists.assign(cand_host_ + i * kList, cand_host_ + (i + 1) * kList);
    if (head_tier == 2) {
      const auto prefix = static_cast<std::int32_t>(model_->draft_output().rows);
      const auto latin_ids = model_->draft_latin_ids();
      for (auto& c : lists) {
        if (c.id >= prefix) {
          const auto idx = static_cast<std::size_t>(c.id - prefix);
          c.id = idx < latin_ids.size() ? latin_ids[idx] : -1;
        }
      }
    } else if (head_tier == 1 && table != nullptr) {
      for (std::size_t s_idx = 0; s_idx < small.ids.size(); ++s_idx)
        lists.push_back({extra_host_[i * kExtraRows + s_idx], small.ids[s_idx]});
    }
    dflash::MergeTopKInto(lists, w_.top_k, cands);
    if (cands.empty())
      break;
    if (w_.logit_scale != 1.0F)
      for (auto& c : cands)
        c.logit *= w_.logit_scale;
    std::erase_if(cands, [](const dflash::Candidate& c) { return !std::isfinite(c.logit); });
    if (cands.empty()) {
      if (error_msg != nullptr)
        *error_msg = "DFlash2: nicht-endliche Entwurfs-Logits nach Skalierung";
      return false;
    }
    if (do_dump) {
      for (std::size_t k = 0; k < cands.size(); ++k) {
        dump_top_ids[std::size_t{i} * w_.top_k + k] = cands[k].id;
        dump_top_logits[std::size_t{i} * w_.top_k + k] = cands[k].logit;
      }
    }
    DflashReadRow(w_.selector_prev, static_cast<std::uint64_t>(last), prev);
    const auto read_next = [&](std::int32_t id, std::span<float> row) {
      DflashReadRow(w_.selector_next, static_cast<std::uint64_t>(id), row);
    };
    const std::span<const float> gate_i{gate_host_ + std::size_t{i} * w_.rank, w_.rank};
    if (use_sampled) {
      const auto scores = dflash::SelectScores(cands, prev, gate_i, read_next, select_scratch_);
      MtpCandidateLogits cl;
      cl.size = 0;
      const std::size_t lim = std::min(cands.size(), kMtpCandidates);
      for (std::size_t k = 0; k < lim; ++k) {
        if (!std::isfinite(scores[k]))
          continue;
        cl.ids[cl.size] = static_cast<sampling::TokenId>(cands[k].id);
        cl.logits[cl.size] = scores[k];
        ++cl.size;
      }
      if (cl.size == 0) {
        if (error_msg != nullptr)
          *error_msg = "DFlash2: keine endlichen Auswahl-Scores für Sampling";
        return false;
      }
      const auto prop = SampleMtpProposal(cl, *work_sampler, &work_rng);
      work_sampler->Accept(prop.token);
      // F_{i-1}-messbare Verteilungs-Konfidenz max_k q_i(k) statt gezogener prop.probability:
      // verhindert bedingten Sampling-Bias bei ConfidencePrefix (exakte Verifier-Paritaet).
      float max_prob = 0.0F;
      for (std::size_t k = 0; k < prop.size; ++k)
        max_prob = std::max(max_prob, prop.probabilities[k]);
      picks.push_back({static_cast<std::int32_t>(prop.token), max_prob});
      sampled_props.push_back(prop);
      last = static_cast<std::int32_t>(prop.token);
    } else {
      const auto pick = dflash::SelectStep(cands, prev, gate_i, read_next, select_scratch_);
      picks.push_back(pick);
      last = pick.token;
    }
  }
  const float cut = use_sampled ? sampled_cut_ : cut_;
  const std::size_t n = dflash::ConfidencePrefix(picks, cut);
  chain_confidence_.clear();
  float product = 1.0F;
  for (std::size_t i = 0; i < n; ++i) {
    out->push_back(picks[i].token);
    if (use_sampled)
      sampled->proposals->push_back(sampled_props[i]);
    chain_confidence_.push_back(product *= picks[i].confidence);
  }
  if (use_sampled && n > 0) {
    *sampled->sampler = std::move(*work_sampler);
    *sampled->rng = work_rng;
  }
  if (do_dump) {
    if (FILE* f = std::fopen(dump_path_.c_str(), "ab")) {
      const char magic[4] = {'D', 'F', '2', 'D'};
      const std::uint32_t dump_lo =
          (ctx.end_ > ctx.lo_ && ctx.end_ - ctx.lo_ > w_.window) ? (ctx.end_ - w_.window) : ctx.lo_;
      const std::uint32_t hdr[9] = {
          static_cast<std::uint32_t>(w_.taps.size()), w_.hidden, w_.rank, kBlock, w_.top_k,
          dump_lo, ctx.end_, static_cast<std::uint32_t>(anchor), static_cast<std::uint32_t>(n)};
      std::fwrite(magic, 1, 4, f);
      std::fwrite(hdr, sizeof(std::uint32_t), 9, f);
      const std::size_t row_elems = w_.taps.size() * w_.hidden;
      for (std::uint32_t p = dump_lo; p < ctx.end_; ++p) {
        const std::size_t slot = p % w_.window;
        std::fwrite(ctx.dump_tap_ring_.data() + slot * row_elems, sizeof(float), row_elems, f);
      }
      std::fwrite(dump_x_emb_.data(), sizeof(float), dump_x_emb_.size(), f);
      std::fwrite(dump_norm_out_.data(), sizeof(float), dump_norm_out_.size(), f);
      std::fwrite(gate_host_, sizeof(float), std::size_t{kRows} * w_.rank, f);
      std::fwrite(dump_top_ids.data(), sizeof(std::int32_t), dump_top_ids.size(), f);
      std::fwrite(dump_top_logits.data(), sizeof(float), dump_top_logits.size(), f);
      std::fwrite(out->data(), sizeof(std::int32_t), n, f);
      std::fwrite(chain_confidence_.data(), sizeof(float), n, f);
      std::fclose(f);
      ++dump_count_;
    }
  }
  prof_.Mark(DflashProf::kHost, s);
  prof_.Round(std::min(ctx.end_ - ctx.lo_, w_.window), n);
  return true;
}

}  // namespace gufo::models::flash_next_iq::rocm
