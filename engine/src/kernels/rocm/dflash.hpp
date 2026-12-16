// tobu (TOB-71): DFlash2-Entwerfer auf der GPU (Pilot, greedy, ein Slot). Copyright (c) 2026 hakobu, Apache-2.0.
// Liefert nur Vorschläge; geprüft wird über den vorhandenen MTP-Prüfweg (Executor::Forward kVerify).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "dflash_select.hpp"
#include "dflash_weights.hpp"
#include "kernels/rocm/device_model.hpp"
#include "kernels/rocm/executor.hpp"
#include "mtp_sampling.hpp"

namespace gufo::models::flash_next_iq::rocm {

/// Kontext des Entwerfers je Session: K/V-Ring je Schicht über die festgeschriebenen Zielzeilen [lo, end).
class DflashContext {
public:
  ~DflashContext();
  DflashContext() = default;
  DflashContext(const DflashContext&) = delete;
  DflashContext& operator=(const DflashContext&) = delete;
  void Reset() noexcept { lo_ = end_ = held_ = 0; }
  [[nodiscard]] std::uint32_t lo() const noexcept { return lo_; }
  [[nodiscard]] std::uint32_t end() const noexcept { return end_; }
  /// Position hinter der letzten übernommenen oder vorgemerkten Zielzeile.
  [[nodiscard]] std::uint32_t tip() const noexcept { return held_ != 0 ? hold_pos_ + held_ : end_; }
  /// Zeilen im Fenster, sobald die vorgemerkten eingearbeitet sind (eine Lücke davor verwirft das alte Fenster).
  [[nodiscard]] std::uint32_t rows() const noexcept {
    return held_ != 0 && hold_pos_ != end_ ? held_ : end_ - lo_ + held_;
  }

private:
  friend class Dflash;
  std::vector<__half*> k_, v_;
  std::uint32_t lo_{0}, end_{0};
  float* hold_{nullptr};  ///< vorgemerkte Tap-Zeilen [Tap][kHoldRows][hidden] ab Position hold_pos_
  std::uint32_t held_{0}, hold_pos_{0};
  mutable hipGraphExec_t draft_graph_[3]{nullptr, nullptr, nullptr};
  mutable bool draft_warmed_[3]{false, false, false};
  mutable const void* draft_extra_ptr_{nullptr};
  mutable std::uint32_t draft_extra_rows_{0};
  std::vector<float> dump_tap_ring_;  ///< nur aktiv bei TOBU_FNX_DFLASH_DUMP (Host-Spiegel der Taps)
};

/// Messung je Phase (TOBU_FNX_DFLASH_PROF=1): wartet nach jeder Phase auf die GPU, verfälscht also das Tempo; nur zum
/// Gewichten der Phasen. Ausgabe alle kEvery Entwurfsrunden nach stderr, mit der mittleren Fensterbelegung.
struct DflashProf {
  enum Phase { kEmbed, kPre, kQkv, kScore, kAttend, kOut, kFfn, kSelector, kHead, kTopK, kCopy, kHost, kCommitFc,
               kCommitKv, kCatchUp, kVerify, kFinish, kCount };
  static constexpr std::uint32_t kEvery = 50;
  bool on{false};
  double us[kCount]{};
  std::uint64_t rounds{0}, slots{0}, drafted{0};
  std::uint64_t calib_n[10]{}, calib_ok[10]{};  ///< je Vertrauens-Zehntel: entworfene / angenommene Tokens
  std::int64_t last{0};
  void Start();
  void Mark(Phase p, hipStream_t s);  ///< wartet auf `s`, bucht die Zeit seit Start/letztem Mark
  void Add(Phase p, double micros) { us[p] += micros; }
  void Round(std::uint32_t window_slots, std::size_t tokens);
  /// Vertrauens-Produkte der letzten Kette und wie viele ihrer Tokens das Zielmodell annahm.
  void Calib(std::span<const float> confidence, std::uint32_t accepted);
};

class Dflash {
public:
  ~Dflash();
  Dflash(const Dflash&) = delete;
  Dflash& operator=(const Dflash&) = delete;

  /// Lädt die Gewichte (Q8_0 unverändert; die Nachbar-Tabellen bleiben im Host-Speicher). Setzt die Taps des Executors.
  [[nodiscard]] static std::unique_ptr<Dflash> Create(Executor& exec, const DeviceModel& model,
                                                      const core::GgufReader& reader, std::string* error_msg);
  [[nodiscard]] std::unique_ptr<DflashContext> CreateContext(std::string* error_msg) const;

  [[nodiscard]] std::uint32_t window() const noexcept { return w_.window; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t context_bytes() const noexcept;

  /// Übernimmt die ersten `rows` gelesenen Zielzeilen des letzten Durchgangs ab Position `pos`. Eine Lücke zum bisherigen
  /// Stand verwirft das Fenster davor.
  [[nodiscard]] bool Commit(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, std::string* error_msg) const;
  /// Wie Commit, merkt die Zeilen aber nur vor (eine Kopie); eingearbeitet werden sie gesammelt, wenn der Vorrat voll
  /// ist oder beim nächsten Commit/Flush. Für Runden, auf die kein DFlash2-Entwurf folgt (MTP, Sampling): die
  /// Übernahme kostet dort sonst etwa 1 ms je Runde.
  [[nodiscard]] bool Hold(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, std::string* error_msg) const;
  /// Arbeitet die vorgemerkten Zeilen ein; vor jedem Entwurf.
  [[nodiscard]] bool Flush(DflashContext& ctx, std::string* error_msg) const;
  /// Kleiner Kopf für eine Runde: die Session mit der Tabelle der Anfrage und die Token-Id je Tabellenplatz.
  /// Ohne Session rechnet der Entwurf über das ganze Vokabular.
  struct SmallHead {
    const Session* session{nullptr};
    std::vector<std::int32_t> ids;
    bool latin{false};  ///< Tier-2 compacted Latin/German head (no per-session extra table)
  };
  /// TOBU_FNX_DFLASH_VOCAB=full schaltet den kleinen Kopf ab (Standard: an, wenn das Zielmodell ihn hat).
  [[nodiscard]] bool small_head() const noexcept { return small_head_; }
  /// Optionale Sampling-Parameter für verlustfreies T>0-Entwerfen (exakte Rejection-Sampling-Verifikation).
  struct SampledOpts {
    sampling::SamplerState* sampler{nullptr};
    std::uint64_t* rng{nullptr};
    std::vector<MtpProposal>* proposals{nullptr};
  };
  /// Entwirft höchstens `max_tokens` Tokens nach `anchor` (Position ctx.end()), am Vertrauen abgeschnitten.
  [[nodiscard]] bool Draft(const DflashContext& ctx, std::int32_t anchor, std::uint32_t max_tokens,
                           const SmallHead& small, std::vector<std::int32_t>* out, std::string* error_msg,
                           const SampledOpts* sampled = nullptr) const;

  [[nodiscard]] DflashProf& prof() const noexcept { return prof_; }
  /// Vertrauens-Produkt je Token der zuletzt entworfenen Kette.
  [[nodiscard]] std::span<const float> chain_confidence() const noexcept { return chain_confidence_; }
  /// true: die Session wählt je Anfrage zwischen DFlash2 und MTP (TOBU_FNX_DFLASH_MODE=auto|mtp_first);
  /// false: immer DFlash2, sobald das Fenster steht (=always, für Messungen).
  [[nodiscard]] bool auto_source() const noexcept { return auto_source_; }
  /// true: Modus mtp_first startet mit MTP und nutzt DFlash2 als Fallback/Vergleich.
  [[nodiscard]] bool mtp_first() const noexcept { return mtp_first_; }
  /// true: DFlash2 darf auch bei gesampeltem Dekodieren (T>0) über exakte MtpProposals entwerfen.
  [[nodiscard]] bool sampled_allowed() const noexcept { return sampled_allowed_; }
  /// true: bei reinem DFlash2-Messbetrieb (TOBU_FNX_DFLASH_SKIP_MTP=1) MTP-KV-Nachlauf überspringen.
  [[nodiscard]] bool skip_mtp_catchup() const noexcept { return skip_mtp_catchup_; }
  /// Auch Anfragen mit Grammatik (Werkzeuge, Schema) entwerfen (TOBU_FNX_DFLASH_GRAMMAR=1, nur zum Messen).
  [[nodiscard]] bool grammar_allowed() const noexcept { return grammar_mode_ == 1; }
  /// 0 = off with any grammar, 1 = always on, 2 = phase-gated (allow in free text/reasoning/raw args).
  [[nodiscard]] int grammar_mode() const noexcept { return grammar_mode_; }
  [[nodiscard]] const std::string& weight_format() const noexcept { return w_.weight_format; }
  [[nodiscard]] bool causal() const noexcept { return w_.causal; }
  [[nodiscard]] float cut() const noexcept { return cut_; }
  [[nodiscard]] float sampled_cut() const noexcept { return sampled_cut_; }
  [[nodiscard]] bool adaptive_width() const noexcept { return adaptive_width_; }
  [[nodiscard]] bool pass_carry() const noexcept { return pass_carry_; }
  [[nodiscard]] bool plain_backoff() const noexcept { return plain_backoff_; }

private:
  Dflash() = default;
  mutable DflashProf prof_;
  mutable std::vector<float> chain_confidence_;
  mutable dflash::SelectScratch select_scratch_;
  mutable std::vector<float> prev_buf_;
  mutable std::vector<dflash::Pick> picks_buf_;
  mutable std::vector<dflash::Candidate> lists_buf_, cands_buf_;
  struct Layer {
    float *attn_norm, *q_norm, *k_norm, *ffn_norm, *attn_conv_base, *ffn_conv_base;
    DeviceTensor q, k, v, out, gate, up, down, attn_conv_proj, ffn_conv_proj;
  };
  struct Quiet;  ///< lässt die Eingabe-Zwischenstände des Executors unberührt zurück

  bool Upload(const core::GgufReader& reader, std::string* error_msg);
  /// Rechnet `rows` Tap-Zeilen (`taps`: [Tap][stride][hidden]) in Schlüssel/Werte ab Position `pos` um.
  bool Project(DflashContext& ctx, std::uint32_t pos, std::uint32_t rows, const float* taps, std::uint32_t stride,
               std::string* error_msg) const;
  bool Body(const DflashContext& ctx, const Session* small, bool use_ctrl,
            int head_tier, std::string* error_msg) const;

  Executor* exec_{nullptr};
  const DeviceModel* model_{nullptr};
  DflashWeights w_;
  std::vector<DeviceTensor> fc_;  ///< je Tap [hidden -> hidden] (Spaltenteile von fc)
  float* fc_norm_{nullptr};
  float* output_norm_{nullptr};
  float* inv_freq_{nullptr};
  DeviceTensor selector_hidden_;
  std::vector<std::uint8_t> prev_host_, next_host_;  ///< Nachbar-Tabellen, Q8_0
  std::vector<Layer> layers_;
  float cut_{0.7F};
  float sampled_cut_{0.65F};
  std::uint32_t tap_rows_{0};  ///< Zeilen je Tap im Lesepuffer des Executors
  bool small_head_{false};
  bool auto_source_{true};
  bool mtp_first_{false};
  bool sampled_allowed_{true};
  bool skip_mtp_catchup_{false};
  bool adaptive_width_{true};
  bool pass_carry_{true};
  bool plain_backoff_{true};
  int grammar_mode_{2};
  std::string dump_path_;
  mutable std::uint32_t dump_count_{0};
  std::uint32_t dump_limit_{4};
  mutable std::vector<float> dump_x_emb_;
  mutable std::vector<float> dump_norm_out_;
  // Arbeitsspeicher
  float *taps_{nullptr}, *part_{nullptr}, *fused_{nullptr}, *k_{nullptr}, *v_{nullptr};
  std::int32_t* tokens_{nullptr};
  void* ctrl_{nullptr};
  float *x_{nullptr}, *n_{nullptr}, *dyn_{nullptr}, *c_{nullptr}, *q_{nullptr}, *bk_{nullptr}, *bv_{nullptr},
      *score_{nullptr}, *soft_{nullptr}, *ctx_{nullptr}, *o_{nullptr}, *ffn_{nullptr}, *logits_{nullptr}, *extra_{nullptr},
      *gate_{nullptr};
  dflash::Candidate* cand_{nullptr};
  dflash::Candidate* cand_part_{nullptr};
  // Gepinnt
  std::int32_t* tokens_host_{nullptr};
  void* ctrl_host_{nullptr};
  float* gate_host_{nullptr};
  float* extra_host_{nullptr};  ///< Logits der Tabellenplätze je Maskenzeile (kleiner Kopf)
  dflash::Candidate* cand_host_{nullptr};
  std::vector<void*> allocations_, pinned_;
  std::size_t bytes_{0};
};

}  // namespace gufo::models::flash_next_iq::rocm
