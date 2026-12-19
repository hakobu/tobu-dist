// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/session_mode.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dflash_auto.hpp"
#include "qwen/draft_vocab/draft_vocab.hpp"
#include "qwen/text/tokenizer.hpp"
#include "qwen/vision/encoder.hpp"
#include "qwen/vision/prompt.hpp"
#include "config.hpp"
#include "mtp_policy.hpp"
#include "ngram.hpp"
#include "tobu/corpus.hpp"  // tobu: Fremdkorpus für Copy-Entwürfe (E4)
#include "tobu/teach.hpp"   // tobu: Lehrerdaten für kaizen 1b

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::flash_next_iq {

struct ModelWeights;
struct MtpWeights;
struct MtpCandidateLogits;
class ContinuationAdapter;
class ContinuationHooks;
namespace rocm {
class DeviceModel;
class Executor;
class Session;
class SnapshotState;
struct PrefillCheckpoint;
class Dflash;         // tobu (TOB-71)
class DflashContext;  // tobu (TOB-71)
}  // namespace rocm

struct ModelOptions {
  std::uint32_t max_context = 4096;
  /// Optional MTP draft sidecar (`mtp-...-shared-*.gguf`). Empty leaves
  /// speculative decoding off.
  std::string mtp_model_path;
  /// Maximum proposals per cycle; acceptance history selects the length.
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  std::string vision_model_path;
  /// Fixed serving capacity used by the calibrated MTP cost model. Keeping
  /// it independent of scheduler timing preserves seeded request replay.
  std::uint32_t decode_concurrency = 1;
  /// tobu (TOB-40): N-Gramm-Tabelle (per_layer_token_embd) aus einer eigenen GGUF statt aus den Modellteilen, z. B.
  /// unsloth `engram/…-engram-Q8_0.gguf_file` (wie llama.cpp --ple). Leer = Tabelle des Modells.
  std::string ple_path;
  /// Static YaRN scaling, derived by the caller (serve, bench) from the
  /// requested context via `RopeScalingForContext`. Empty leaves the
  /// artifact's own setting, which is always off: no GGUF metadata key sets
  /// it today.
  std::optional<RopeScaling> rope_scaling{};
  /// tobu (TOB-71): DFlash2-Entwurfsmodell (GGUF, Architektur dflash); braucht mtp_model_path. Leer = aus.
  std::string dflash_model_path;
};

class Session;
class SessionSnapshot;

/// Gufo-owned API over the ROCm runtime: one resident model, any number of
/// sessions with shared projection batches and independent context state.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t PrefillCapacity() const noexcept;
  [[nodiscard]] std::uint32_t PrefillThroughCapacity() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] bool HasMtp() const noexcept;
  /// Trunk tensors the official GGUF keeps in F32 but this artifact stores
  /// as Q8_0 (see `ExpandedQ8_0Tensors`). The official MTP sidecar ships its
  /// inject as Q8_0, so the draft block is not counted.
  [[nodiscard]] std::size_t ExpandedQ8_0Tensors() const noexcept;
  [[nodiscard]] std::uint32_t DecodeConcurrency() const noexcept {
    return options_.decode_concurrency;
  }
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const tokenization_iq::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  [[nodiscard]] bool HasDflash() const noexcept { return dflash_ != nullptr; }
  /// Resolved runtime configuration JSON (startup stderr + /tobu/metrics effective_config).
  [[nodiscard]] std::string EffectiveConfigJson() const;
  /// Worst-case private device state, including the configured rollback cap.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t context) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// tobu (kaizen 1b): Lehrerdaten-Senke für den nächsten Prefill dieses Threads setzen (null = aus).
  static void SetTeach(::tobu::TeachSink* sink) noexcept;
  /// tobu (kaizen 2): Expertennutzung seit dem letzten Zurücksetzen, [3 Phasen][`*layers`][Experten], leer wenn
  /// TOBU_FNX_EXPERT_USAGE nicht 1 ist. Phasen: 0 Prefill, 1 Decode/Prüfzeilen, 2 MTP-Kopf (Schicht `*layers - 1`).
  [[nodiscard]] bool ExpertUsage(std::vector<std::uint32_t>* out, std::uint32_t* layers, bool reset,
                                 std::string* error_msg = nullptr) const;
  /// tobu (TOB-88, Experiment): Looped Layers. {T, first, end, rank, hc_dim}; T = 1 ohne Plan, rank 0 und kein
  /// Adapter -> SetLoopAdapter schlägt fehl.
  [[nodiscard]] std::array<std::uint32_t, 5> LoopInfo() const noexcept;
  [[nodiscard]] bool SetLoopAdapter(std::span<const float> params, std::string* error_msg = nullptr);
  /// Kennung von Plan + Adapterwerten (0 ohne Plan); tobu-fnx mischt sie in die state_id (SSD-Snapshots).
  [[nodiscard]] std::uint64_t LoopTag() const noexcept;
  /// tobu (Looped-Adapter, T je Anfrage): T für die folgenden Forward-Durchgänge und neu angelegten Sitzungen
  /// (1 = Normalweg). Falsch, wenn T nicht geladen ist (TOBU_FNX_LOOP_TMAX).
  bool UseLoopT(std::uint32_t t) const noexcept;
  [[nodiscard]] std::uint32_t LoopMaxT() const noexcept;
  [[nodiscard]] std::uint32_t LoopDefaultT() const noexcept;
  /// Caps wide copy verification (Executor::LimitCopyRows); call before any
  /// session is created.
  void LimitCopyRows(std::uint32_t rows) noexcept;
  [[nodiscard]] const std::shared_ptr<qwen_iq::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::shared_ptr<core::GgufReader> mtp_reader_;
  std::shared_ptr<core::GgufReader> ple_reader_;  ///< tobu (TOB-40): eigene N-Gramm-Tabelle (--ple)
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<MtpWeights> mtp_weights_;
  std::unique_ptr<tokenization_iq::QwenTokenizer> tokenizer_;
  std::unique_ptr<NgramTable> ngram_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  std::shared_ptr<core::GgufReader> dflash_reader_;  ///< tobu (TOB-71)
  std::unique_ptr<rocm::Dflash> dflash_;             ///< nach executor_ erklärt: wird vor ihm freigegeben
  std::shared_ptr<qwen_iq::vision::Encoder> vision_;
  MtpBatchController batch_policy_;
  /// MTP drafts may use the small head (draft_vocab.hpp).
  bool draft_subset_{false};
  /// Tier-2 compacted Latin/German draft head is active.
  bool draft_latin_{false};
  /// Resolved shortlist prefix rows (TOBU_FNX_DRAFT_VOCAB_PREFIX, default 98304).
  std::uint32_t draft_vocab_prefix_{speculative_iq::kDraftVocabPrefix};
  /// Special tokens at the start of every session's draft table.
  std::uint32_t draft_specials_{0};
  /// Per-token membership mask for Tier-2 Latin/German head (size = vocab).
  std::vector<std::uint8_t> draft_latin_mask_;
  bool sidecar_cache_dropped_{false};
  std::string dflash_fallback_reason_;
  /// Prefix and special tokens: always in the small head.
  [[nodiscard]] bool InDraftSubset(std::int32_t token) const;
  /// Prefix, specials, and Latin-1/German tokens: in Tier-2 draft head.
  [[nodiscard]] bool InDraftLatin(std::int32_t token) const noexcept;

  friend class Session;
  friend class ContinuationAdapter;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep
/// runs a draft-verify cycle. The logits of the last token are kept.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: keeps the longest common
  /// prefix with the current tokens, reprocesses the rest. `next` may name
  /// the tokens the following Sync will append, so their n-gram rows can be
  /// read during this one; it never changes the result.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr,
                          std::span<const std::int32_t> next = {});
  /// Prefills through a stable text boundary in the same forward, returning
  /// a checkpoint of that boundary while the live session reaches prompt.
  [[nodiscard]] bool SyncThrough(std::span<const std::int32_t> prompt,
                                 std::uint32_t boundary,
                                 std::unique_ptr<SessionSnapshot>* checkpoint,
                                 std::string* error_msg = nullptr,
                                 double* capture_ms = nullptr);
  /// The same for ascending boundaries anywhere beyond the frontier: each
  /// is captured inside the pass that covers it (at most
  /// rocm::kMaxPassCheckpoints per pass), without splitting it.
  /// `checkpoints` receives one snapshot per boundary.
  [[nodiscard]] bool SyncThrough(
      std::span<const std::int32_t> prompt,
      std::span<const std::uint32_t> boundaries,
      std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
      std::string* error_msg = nullptr, double* capture_ms = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr,
                              bool screen_logits = false);
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    bool stop{false};
    std::vector<sampling::TokenLogprobs> logprobs;
    std::optional<sampling::TokenLogprobs> terminal_logprobs;
  };
  /// Greedy decoding verifies deterministic drafts. Sampled decoding draws
  /// compact MTP proposals and uses target/draft rejection with a residual
  /// correction. Prompt lookup appends copied tokens to the chain as
  /// point-mass proposals. History contains only committed tokens; stochastic
  /// RNG consumption includes proposal and verification draws. A
  /// one-token budget or a model without MTP uses ordinary decoding.
  /// Benchmarks may continue past EOS by setting stop_at_eos to false.
  /// A greedy step prices its drafts as one of `occupancy` decoding requests,
  /// as DecodeBatch does for an unplanned cohort of that width.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true,
                                std::uint32_t occupancy = 1);
  struct BatchOutcome {
    bool completed{false};
    std::string error{};
  };
  struct DecodeRequest {
    Session* session;
    std::size_t max_tokens;
    sampling::SamplerState* sampler;
    DecodeResult* result;
    bool stop_at_eos{true};
    BatchOutcome* outcome{nullptr};
  };
  /// A false return may include completed peers. Inspect each outcome; only
  /// sessions whose persistent state was partly mutated become invalid.
  [[nodiscard]] static bool DecodeBatch(std::span<const DecodeRequest> requests,
                                        std::string* error_msg = nullptr);
  struct AdvanceRequest {
    Session* session;
    std::int32_t token;
    BatchOutcome* outcome{nullptr};
  };
  [[nodiscard]] static bool EvaluateBatch(
      std::span<const AdvanceRequest> requests,
      std::string* error_msg = nullptr);
  [[nodiscard]] std::span<const float> Logits() const noexcept {
    if (!valid_)
      return {};
    if (logits_deferred_) {
      std::string err;
      if (!MaterializeLogits(&err))
        return {};
    }
    return std::span<const float>(logits_);
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  /// Cancellation is checked at model, layer and snapshot-copy boundaries.
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  void ConfigureVision(std::shared_ptr<const qwen_iq::vision::Prompt> prompt);
  /// A new request reusing cached context starts its own acceptance history.
  void ResetDraftPolicy();

  struct SpeculativeStats {
    std::uint64_t cycles{0};
    std::uint64_t drafted{0};
    std::uint64_t accepted{0};
    /// Cycles whose draft scored the small head (draft_vocab.hpp).
    std::uint64_t small_head_cycles{0};
    /// Of drafted/accepted: proposals copied by prompt lookup.
    std::uint64_t lookup{0};
    std::uint64_t lookup_accepted{0};
    std::uint64_t lookup_cycles{0};   // tobu (B): Runden mit Kopie-Entwurf
    /// tobu (B): davon aus dem Fremdkorpus – Arbeitsstand (tobu-link-Dateien) bzw. Speicher früherer Antworten
    /// (Dokument-Id >= tobu::Corpus::kStoreBase).
    std::uint64_t corpus{0};
    std::uint64_t corpus_accepted{0};
    std::uint64_t corpus_cycles{0};
    std::uint64_t store{0};
    std::uint64_t store_accepted{0};
    std::uint64_t store_cycles{0};
    /// tobu (TOB-71): Runden mit DFlash2-Entwurf, davon entworfene/angenommene Tokens.
    std::uint64_t dflash_cycles{0};
    std::uint64_t dflash_drafted{0};
    std::uint64_t dflash_accepted{0};
    std::uint64_t dflash_carry_hits{0};
  };
  [[nodiscard]] const SpeculativeStats& Statistics() const noexcept {
    return stats_;
  }
  /// tobu (E4): Fremdkorpus (Arbeitsstand über tobu-link) als zweite Quelle des Prompt-Lookups; null = aus.
  void SetCorpus(const tobu::Corpus* corpus) noexcept { corpus_ = corpus; }
  void SetSlotId(std::int32_t slot_id) noexcept { slot_id_ = slot_id; }
  void SetStoreScope(std::int32_t scope) noexcept { store_scope_ = scope; }
  /// tobu: Mindestlänge für Korpus-Treffer bei greedy-Anfragen (0 = wie der Verlauf, kMinMatch). Gesampelte Anfragen
  /// behalten kSampledMinMatch. Nur Geschwindigkeit: jede Kopie prüft das Zielmodell.
  void SetCorpusMinMatch(std::size_t n) noexcept { corpus_min_ = n; }
  /// tobu: Seltene Token-Ids (z. B. aus aktiven tobu-link-Dateien/Symbolen) für den kleinen Entwurfskopf vormerken.
  /// Nur Entwürfe: das Zielmodell prüft weiter über das volle Vokabular.
  void SetDraftVocabSeed(std::vector<std::int32_t> seed) { draft_vocab_seed_ = std::move(seed); }
  /// PLE rows gathered by this execution slot since creation; zero without
  /// a PLE table.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept;

  /// Compatibility version; bump on payload or inference arithmetic changes.
  static constexpr std::uint32_t kSnapshotPayloadVersion = 20;
  /// Bytes a snapshot of the current context occupies.
  [[nodiscard]] std::uint64_t SnapshotBytes() const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      std::uint32_t position) const;
  /// Captures the whole context and speculative length controller. Mutable
  /// state is copied immediately; append-only cache rows borrow this session
  /// until a rewind, reset, destruction, fork or byte reader needs them.
  enum class SnapshotMode { kBorrowed, kMaterialized };
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr,
      SnapshotMode mode = SnapshotMode::kBorrowed) const;
  [[nodiscard]] bool OwnsSnapshot(
      const SessionSnapshot& snapshot) const noexcept;
  /// Replaces this session's context with a snapshot of the same model.
  /// Image snapshots require matching consumed images via ConfigureVision;
  /// the attached prompt may append future images. Pixels are not serialized.
  /// Text snapshots clear images; reattach the request after restoring.
  static constexpr std::size_t kMaxSnapshotHeaderSize = 512;
  [[nodiscard]] static std::size_t SnapshotHeaderSize() noexcept;
  [[nodiscard]] static std::size_t SnapshotImageIdOffset() noexcept;
  enum class SnapshotHeaderStatus { kOk, kInvalid, kTooLargeForSlot };
  /// Validates a snapshot file's header and total byte length BEFORE allocating the payload buffer.
  [[nodiscard]] SnapshotHeaderStatus ValidateSnapshotHeaderStatus(
      std::span<const std::uint8_t> header_bytes,
      std::uint64_t total_bytes,
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool ValidateSnapshotHeader(std::span<const std::uint8_t> header_bytes,
                                            std::uint64_t total_bytes,
                                            std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                                     std::string* error_msg = nullptr);

private:
  friend class Model;
  friend class ContinuationAdapter;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);
  void ResetImpl(bool reuse_mtp);

  /// Receives the index of a boundary and its in-pass checkpoint view, or
  /// null when the live session is at the boundary.
  using PrefillCapture =
      std::function<void(std::size_t, const rocm::PrefillCheckpoint*)>;
  /// `next`, as for Sync, names the tokens the following step appends.
  bool SyncThroughComponents(std::span<const std::int32_t>,
                             std::span<const std::uint32_t>,
                             const PrefillCapture&, std::string*,
                             std::span<const std::int32_t> next = {});
  /// True when `boundaries` ascend strictly beyond the frontier, within
  /// `prompt`.
  bool ValidCheckpointBoundaries(std::span<const std::int32_t> prompt,
                                 std::span<const std::uint32_t> boundaries,
                                 std::string* error_msg) const;

  bool Feed(
      std::span<const std::int32_t> tokens, std::string* error_msg,
      bool prefill = false, std::span<const std::uint32_t> boundaries = {},
      std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints = nullptr,
      double* capture_ms = nullptr, std::span<const std::int32_t> after = {},
      const PrefillCapture& capture = {}, bool screen_logits = false);
  bool SyncImpl(std::span<const std::int32_t> prompt, std::string* error_msg,
                std::span<const std::uint32_t> boundaries,
                std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
                double* capture_ms = nullptr,
                std::span<const std::int32_t> next = {},
                const PrefillCapture& capture = {});
  std::unique_ptr<SessionSnapshot> SaveSnapshotImpl(
      const rocm::Session& state, std::span<const std::int32_t> tokens,
      std::span<const float> logits, std::uint32_t hidden_rows,
      std::string* error_msg, SnapshotMode mode) const;
  bool RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                           const rocm::SnapshotState* deferred,
                           std::string* error_msg);
  /// Trunk rows the draft block may still read: [hidden_base_, size).
  [[nodiscard]] std::uint32_t KeptHiddenRows() const noexcept;
  bool DraftCatchUp(std::int32_t next_token, bool propose,
                    std::string* error_msg,
                    MtpCandidateLogits* candidates = nullptr,
                    bool draft_subset = false, bool draft_latin = false);
  bool DraftReplay(std::int32_t next_token, std::vector<std::int32_t>* replay,
                   std::int32_t* hidden_row, std::string* error_msg) const;
  static bool DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose = {});
  template<class Request>
  static bool RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg);
  static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg);
  static bool EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg);
  struct PendingDecode;
  bool PrepareDecode(const DecodeRequest& request, PendingDecode* pending,
                     std::string* error_msg, bool defer_head = false,
                     std::optional<std::uint32_t> batch_drafts = {},
                     std::uint32_t occupancy = 1);
  static void AppendDraft(PendingDecode& pending);
  /// Whether the chain ends after its latest neural proposal.
  static bool GateStops(const PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  bool AppendLookup(PendingDecode& pending, bool stop_at_eos,
                    std::size_t minimum = 1, bool require_resume = false);
  /// MoE-aware frequency-weighted SuffixDecoding + Tool-Hint extension (TOBU_FNX_SUFFIX=1).
  bool AppendSuffix(PendingDecode& pending, bool stop_at_eos, bool pre_mtp,
                    float prefix_survival);
  bool FinishDecode(const DecodeRequest& request, const PendingDecode& pending,
                    std::string* error_msg);

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  std::vector<std::int32_t> tokens_;
  mutable std::vector<float> logits_;
  mutable bool logits_deferred_{false};
  bool MaterializeLogits(std::string* error_msg) const;
  std::int32_t draft_token_{0};
  float draft_confidence_{1.0F};  ///< the head's probability of draft_token_
  std::vector<float> verify_logits_;
  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept
  MtpLengthController draft_length_;
  /// Index of tokens_ for prompt lookup (single-session MTP drafts).
  speculative::PromptLookup<> lookup_;
  /// Verification rows (anchor included) the next copy-only cycle of a
  /// greedy session decoding alone may use; 0 before the first. A copy
  /// accepted whole at this width doubles it up to max_copy_rows(); any
  /// rejected copy returns it to the ordinary verifier width.
  std::uint32_t copy_rows_{0};
  /// Whole copies accepted in a row at copy_rows_ (two widen it).
  std::uint32_t copy_streak_{0};
  std::vector<float> row_logits_;  ///< tobu (TOB-71): eine Prüfzeile für die maskierte Wahl
  SpeculativeStats stats_;
  /// tobu (TOB-71): Kontext des DFlash2-Entwerfers; null = aus. Fehler des Entwerfers schalten ihn für diese Session ab,
  /// die Anfrage läuft über MTP weiter.
  std::unique_ptr<rocm::DflashContext> dflash_;
  bool dflash_init_failed_{false};
  bool dflash_failed_{false};
  dflash::AutoSource dflash_auto_;  ///< Wahl DFlash2/MTP/Plain je Anfrage (nur im Modus auto befragt)
  dflash::AdaptiveWidth dflash_width_;  ///< Adaptive Verify-Breite (B4/B8) fuer DFlash2
  dflash::PassCarryBuffer dflash_carry_;  ///< Verlustfreier Carry unverifizierter DFlash2-Tokens ueber B4-Fenster
  std::uint32_t dflash_run_{0};     ///< gemessene DFlash2-Runden in Folge (auto)
  [[nodiscard]] bool DflashOn() const noexcept { return dflash_ != nullptr && !dflash_failed_; }
  [[nodiscard]] bool DflashReady() const noexcept;
  /// `collect`: Zeilen nur vormerken (Dflash::Hold), wenn nicht gleich ein DFlash2-Entwurf folgt.
  void DflashCommit(std::uint32_t pos, std::uint32_t rows, bool collect = false);
  void DflashFail(const std::string& why);
  const tobu::Corpus* corpus_{nullptr};  // tobu (E4)
  std::int32_t slot_id_{0};              // tobu: aktiver Slot (grenzt kToolBase / kPredBase ein)
  std::int32_t store_scope_{0};          // tobu: Mandanten-/Client-Scope für Response Store (<0 = aus)
  std::size_t corpus_min_{0};            // tobu: Mindestlänge Korpus (greedy), 0 = kMinMatch
  tobu::Corpus::Resume corpus_resume_;   // tobu: Fortsetzungs-Cursor für Fremdkorpus-Kopien (greedy & sampled)
  std::int32_t tool_call_id_{-1};        // <tool_call> Token-Id für SuffixDecoding Tool-Hints
  std::int32_t think_start_id_{-1};      // <think> Token-Id für akkurates in_think Tracking
  std::int32_t think_end_id_{-1};        // </think> Token-Id für think->think Guard
  std::shared_ptr<const qwen_iq::vision::Prompt> image_prompt_;
  [[nodiscard]] std::span<const std::uint8_t> ImageIdentity(
      std::size_t token_count) const;
  bool valid_{true};
  ContinuationHooks* continuation_hooks_{nullptr};
  /// This request's draft vocabulary; the device table follows it.
  speculative_iq::DraftVocab draft_vocab_;
  /// Miss-window tracker for Tier-2 Latin/German head (capacity=0, no device table).
  speculative_iq::DraftVocab draft_latin_vocab_{0};
  bool draft_vocab_stale_{false};
  std::vector<std::int32_t> draft_added_;
  std::vector<std::int32_t> draft_vocab_seed_;
  /// After the token history is replaced: the table restarts from it.
  void ForgetDraftVocab() noexcept { draft_vocab_stale_ = true; }
  /// Brings the draft table up to the committed tokens.
  bool SyncDraftVocab(std::string* error_msg);
  [[nodiscard]] bool MtpEnabled() const noexcept;
};

/// Immutable session checkpoint. Committed cache rows may still reside in
/// the source session. The complete byte form restores in memory and on disk.
class SessionSnapshot final {
public:
  ~SessionSnapshot();
  SessionSnapshot(const SessionSnapshot&) = delete;
  SessionSnapshot& operator=(const SessionSnapshot&) = delete;
  SessionSnapshot(SessionSnapshot&&) = delete;
  SessionSnapshot& operator=(SessionSnapshot&&) = delete;

  /// Complete payload size, including borrowed rows, for cache admission.
  [[nodiscard]] std::uint64_t SizeBytes() const noexcept { return size_; }
  /// Frozen device storage, counting each shared backing block once.
  /// Borrowed live rows and allocator reservations are excluded.
  [[nodiscard]] std::uint64_t DeviceBytes() const;
  /// Materializes borrowed rows; may throw on a failed device transfer.
  [[nodiscard]] std::span<const std::uint8_t> bytes() const;
  [[nodiscard]] bool CopyTo(std::span<std::uint8_t> destination) const noexcept;

private:
  explicit SessionSnapshot(std::uint64_t size);

  std::shared_ptr<std::uint8_t[]> data_;
  std::uint64_t size_{0};
  std::shared_ptr<rocm::SnapshotState> deferred_;

  friend class Session;
};

}  // namespace gufo::models::flash_next_iq

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
