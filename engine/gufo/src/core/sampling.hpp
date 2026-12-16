// Parts from gufo (gufo-org/gufo v0.34.0 2845939b, MIT); see THIRD_PARTY.md. Changes: tobu.
#ifndef GUFO_CORE_SAMPLING_HPP_
#define GUFO_CORE_SAMPLING_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "src/core/json_constraint.hpp"

namespace gufo::sampling {

using TokenId = std::uint32_t;

/// A reasoning token budget, enforced like llama.cpp's reasoning-budget
/// sampler (#266). Tokens are counted after the reasoning start, including
/// reasoning text already in the prompt. Once the budget is spent, and the
/// last token completed its UTF-8 character, `forced` is emitted token by
/// token. Any token in `ends` closes reasoning early, as does the request's
/// constraint grammar leaving its reasoning phase. Later tokens are answer
/// content, including literal reasoning tags, as in Gufo's response framing.
struct ReasoningBudget {
  std::size_t tokens{0};
  std::vector<TokenId> forced;
  std::vector<TokenId> ends;
  std::vector<TokenId> prompt;
  /// Set when the output opens reasoning itself: the budget starts after this
  /// token, and never if anything but `blank` tokens precedes it.
  std::optional<TokenId> opener;
  /// Indexed by token: its text ends inside a UTF-8 character.
  std::shared_ptr<const std::vector<bool>> partial_utf8;
  /// Indexed by token: its text is only whitespace.
  std::shared_ptr<const std::vector<bool>> blank;
};

/// Model-independent controls for selecting a token from a logit row.
///
/// Filters run in this order: penalties, temperature, top-k, top-p, min-p.
/// The defaults preserve Gufo's existing greedy decoding behavior.
struct SamplingConfig {
  /// Observational raw target log probabilities; null disables collection.
  std::optional<std::uint32_t> logprobs;
  float temperature{0.0F};
  std::int32_t top_k{0};
  float top_p{1.0F};
  float min_p{0.0F};
  std::size_t min_keep{0};
  std::int64_t seed{-1};
  float repeat_penalty{1.0F};
  std::size_t repeat_last_n{64};
  float frequency_penalty{0.0F};
  float presence_penalty{0.0F};
  std::shared_ptr<const TokenConstraint> constraint;
  /// Set only for requests whose output starts in, or may open, reasoning.
  std::shared_ptr<const ReasoningBudget> reasoning_budget;
  // tobu: Schriften-Sperre (no-CJK, tobu-fnx CONFIG "ban_scripts"). Indexiert nach Token, != 0 = gesperrt; null =
  // keine Sperre, jeder Pfad bleibt bytegleich. Hart (−inf): ein gesperrtes Token ist nicht im Kandidatenkreis, also
  // vor Temperatur, top-k, top-p und min-p (die Masse verteilt sich auf die erlaubten Tokens); zu den Strafen ist die
  // Reihenfolge gleichgültig, weil −inf −inf bleibt. Erzwungene Tokens gehen vor: das Denk-Budget-Ende
  // (ForcedToken) immer, und ließe die Sperre in einer Zeile kein Token übrig, das die Grammatik erlaubt (z. B. ein
  // Grammatik-Literal aus gesperrten Zeichen), gilt die Zeile ohne Sperre. Bleibt nach WithoutConstraint() erhalten.
  std::shared_ptr<const std::vector<std::uint8_t>> banned;

  void Validate() const;

  [[nodiscard]] bool penalties_enabled() const noexcept;
  [[nodiscard]] bool uses_random_sampling() const noexcept;
  [[nodiscard]] bool can_use_unmodified_argmax() const noexcept;
  // tobu: Schriften-Sperre; false ohne Sperre und für Tokens außerhalb der Maske.
  [[nodiscard]] bool is_banned(TokenId token) const noexcept {
    return banned && token < banned->size() && (*banned)[token] != 0;
  }
};

/// Unique token counts: repetition window and full generated response.
struct TokenPenalty {
  TokenId token{0};
  std::uint32_t generated_count{0};
  std::uint32_t repeated{0};
};

struct Probability {
  TokenId token{0};
  double value{0.0};
};

struct LogitCandidate {
  TokenId token;
  float value;
};

struct TokenLogprob {
  TokenId token{0};
  double logprob{0};
};

struct TokenLogprobs {
  TokenLogprob selected;
  std::vector<TokenLogprob> top;
};

/// Full-vocabulary log-softmax before any sampling transformations.
[[nodiscard]] std::optional<TokenLogprobs> CollectLogprobs(
    std::span<const float> logits, TokenId selected,
    std::optional<std::uint32_t> count);

/// A normalized, post-filter sampling distribution.
class SamplingDistribution {
public:
  SamplingDistribution() = default;
  explicit SamplingDistribution(std::vector<Probability> entries);

  [[nodiscard]] std::span<const Probability> entries() const noexcept;
  [[nodiscard]] TokenId best_token() const;
  [[nodiscard]] double probability(TokenId token) const noexcept;
  [[nodiscard]] TokenId Sample(std::uint64_t* rng_state) const;
  [[nodiscard]] TokenId SampleResidual(
      std::span<const TokenId> candidate_ids,
      std::span<const float> candidate_probabilities,
      std::uint64_t* rng_state) const;

private:
  friend class SamplerState;
  // Entries generated internally have unique IDs; retain their stable order.
  SamplingDistribution(std::vector<Probability> entries, double total);
  std::vector<Probability> entries_;
};

/// Builds the exact distribution from prompt and request-generated tokens.
[[nodiscard]] SamplingDistribution BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens = {},
    std::span<const TokenId> generated_tokens = {});

/// Buffers the full-row sampler reuses across tokens; not part of the API.
struct LogitRowScratch {
  std::vector<std::uint32_t> histogram;
  std::vector<double> block_maxima;
};

/// Request-owned controls, repetition window, full generated counts and RNG.
///
/// Call Accept only for committed tokens. The type is copyable so speculative
/// decode can work on a tentative state and discard it on rollback.
class SamplerState {
public:
  explicit SamplerState(SamplingConfig config = {},
                        std::span<const TokenId> initial_history = {});
  ~SamplerState() = default;
  SamplerState(const SamplerState& other);
  SamplerState& operator=(const SamplerState& other);
  SamplerState(SamplerState&&) noexcept = default;
  SamplerState& operator=(SamplerState&&) noexcept = default;

  [[nodiscard]] const SamplingConfig& config() const noexcept;
  /// Draft q may remain unconstrained; target p always uses this request's
  /// grammar.
  [[nodiscard]] SamplerState WithoutConstraint() const;
  // tobu: dieselbe Kopie ohne Schriften-Sperre (Entwurf, wenn die Sperre alle Kandidaten verböte).
  [[nodiscard]] SamplerState WithoutBan() const;
  /// A finite argmax can bypass downloading logits if it satisfies the grammar.
  /// Set penalties_applied only for a winner computed with this state's exact
  /// penalty arithmetic and history; raw model argmaxes leave it false.
  /// tobu: false for a banned token, exactly like a grammar-forbidden argmax.
  [[nodiscard]] bool CanSelectArgmax(TokenId token,
                                     bool penalties_applied = false) const;
  /// A lazy tool grammar can admit the entire vocabulary before a call.
  /// Retain ordinary CPU/GPU sampling while its mask makes no restriction.
  /// Also true while ForcedToken() is set, so GPU samplers defer to the host.
  /// tobu: unaffected by the script ban, which the host paths apply themselves;
  /// GPU shortcuts consult CanSelectArgmax and CompactCandidatesCover instead.
  [[nodiscard]] bool NeedsConstraintMask() const;
  /// tobu: True when no constraint restricts ordinary free text (no grammar, inside <think>,
  /// free prose, Qwen raw string parameters, or JSON string bodies) and no token is forced.
  /// Used to phase-gate DFlash2 on tool-enabled requests without changing target output.
  [[nodiscard]] bool ConstraintPermissive() const;
  // tobu: Reichen kompakte Ziel-Kandidaten (DistributionFromCandidates: GPU-Top-64 der ungestraften Tokens plus alle
  // gestraften) trotz Schriften-Sperre für die genaue Top-k? Ja, wenn mindestens max(top_k, min_keep, 1) erlaubte,
  // ungestrafte, endliche Kandidaten dabei sind: jedes ausgelassene Token ist ungestraft und nicht besser als jeder
  // von ihnen. Sonst lädt der Aufrufer die ganze Zeile (wie bei einer einschränkenden Grammatik). Ohne Sperre: true.
  [[nodiscard]] bool CompactCandidatesCover(
      std::span<const LogitCandidate> candidates) const;
  [[nodiscard]] std::span<const TokenId> history() const noexcept;
  /// The token every sampling path returns next, if any: an exhausted
  /// reasoning budget forces its end sequence.
  [[nodiscard]] std::optional<TokenId> ForcedToken() const noexcept;
  [[nodiscard]] std::span<const TokenPenalty> penalties() const noexcept {
    return penalty_counts_;
  }
  [[nodiscard]] std::uint64_t rng_state() const noexcept;
  [[nodiscard]] std::uint64_t* mutable_rng_state() noexcept;
  void SetRngState(std::uint64_t state) noexcept;
  /// Publish RNG and any deferred draw without accepting tentative history.
  void CopyDrawStateFrom(const SamplerState& other) noexcept;
  struct DrawState {
    std::uint64_t rng;
    std::optional<TokenId> pending;
  };
  [[nodiscard]] DrawState SaveDrawState() const noexcept {
    return {rng_state_, pending_sample_};
  }
  void RestoreDrawState(DrawState state) noexcept {
    rng_state_ = state.rng;
    pending_sample_ = state.pending;
  }

  /// Starts a request: tokens initialize repetition only; generated counts
  /// reset.
  void ResetHistory(std::span<const TokenId> tokens);
  void Accept(TokenId token);
  void Accept(std::span<const TokenId> tokens);

  [[nodiscard]] SamplingDistribution Distribution(
      std::span<const float> logits) const;
  /// Compact logits use token_ids for penalties; returned IDs index logits.
  [[nodiscard]] SamplingDistribution Distribution(
      std::span<const float> logits, std::span<const TokenId> token_ids) const;
  /// Exact target top-k from a complete candidate union. The caller proves
  /// that omitted tokens cannot enter the post-penalty top-k. Candidates
  /// have unique vocabulary IDs; returned IDs are those vocabulary IDs.
  /// Requires bounded top-k, positive temperature and no active constraint.
  /// Retains the full-row sampler's FP64 filtering and normalization.
  /// tobu: drops banned candidates; requires CompactCandidatesCover.
  [[nodiscard]] SamplingDistribution DistributionFromCandidates(
      std::span<const LogitCandidate> logits) const;
  /// Retain a speculative residual draw for the next Sample call. Copies
  /// preserve this draw along with the RNG; resetting history discards it.
  void DeferSample(TokenId token);
  [[nodiscard]] bool HasDeferredSample() const noexcept {
    return pending_sample_.has_value();
  }
  [[nodiscard]] TokenId Sample(std::span<const float> logits);
  [[nodiscard]] TokenId SampleResidual(
      std::span<const float> target_logits,
      std::span<const TokenId> candidate_ids,
      std::span<const float> candidate_probabilities);
  [[nodiscard]] double Uniform();

private:
  [[nodiscard]] std::vector<float> ConstrainedLogits(
      std::span<const float> logits, std::span<const TokenId> ids = {}) const;
  // tobu: Zeile mit gesperrten Tokens auf −inf; leer, wenn kein erlaubtes, endliches (und von der Grammatik
  // zugelassenes) Token bliebe – dann gilt die Zeile ohne Sperre.
  [[nodiscard]] std::vector<float> BannedLogits(
      std::span<const float> logits, std::span<const TokenId> ids = {}) const;
  // tobu: SampleGreedy/SampleConstrainedGreedy mit Sperre; ohne Sperre oder bei erlaubtem Sieger dasselbe Token.
  [[nodiscard]] TokenId Greedy(std::span<const float> logits) const;
  [[nodiscard]] TokenId ConstrainedGreedy(std::span<const float> logits) const;
  void TrimHistory();
  void RebuildPenaltyCounts();
  [[nodiscard]] double AdjustedLogit(TokenId token, float logit) const noexcept;
  [[nodiscard]] TokenId SampleGreedy(std::span<const float> logits) const;
  [[nodiscard]] TokenId SampleConstrainedGreedy(
      std::span<const float> logits) const;
  [[nodiscard]] SamplingDistribution LinearDistribution(
      std::span<const float> logits) const;
  void PrepareSelected(std::span<const float> logits);
  void FilterSelected(std::optional<std::size_t> top_p_keep = std::nullopt);
  [[nodiscard]] SamplingDistribution SelectedDistribution();
  void StartReasoning();
  void OpenReasoning();
  void AdvanceReasoning(TokenId token);

  SamplingConfig config_;
  JsonConstraint::State constraint_state_;
  mutable std::shared_ptr<const std::vector<std::uint8_t>> constraint_mask_;
  mutable bool constraint_restricts_{false};
  std::vector<TokenId> history_;
  std::vector<TokenPenalty> penalty_counts_;
  std::vector<Probability> candidate_scratch_;
  LogitRowScratch row_scratch_;
  std::uint64_t rng_state_{0};
  std::optional<TokenId> pending_sample_;
  enum class ReasoningPhase : std::uint8_t {
    kOff,
    kWaitingOpen,
    kCounting,
    kWaitingUtf8,
    kForcing,
  };
  ReasoningPhase reasoning_phase_{ReasoningPhase::kOff};
  std::size_t reasoning_remaining_{0};
  std::size_t reasoning_forced_{0};
};

[[nodiscard]] std::uint64_t NextRandom(std::uint64_t* state);
[[nodiscard]] double Uniform(std::uint64_t* state);

// Compatibility helpers for callers that have not yet adopted SamplerState.
[[nodiscard]] TokenId SampleLogits(std::span<const float> logits,
                                   float temperature, std::uint64_t* rng_state);
[[nodiscard]] double TokenProbability(std::span<const float> logits,
                                      float temperature, TokenId token);
[[nodiscard]] TokenId SampleResidual(
    std::span<const float> target_logits, float temperature,
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities, std::uint64_t* rng_state);

}  // namespace gufo::sampling

#endif  // GUFO_CORE_SAMPLING_HPP_
