// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#ifndef GUFO_FAMILIES_QWEN_DRAFT_VOCAB_DRAFT_VOCAB_HPP_
#define GUFO_FAMILIES_QWEN_DRAFT_VOCAB_DRAFT_VOCAB_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <vector>

namespace gufo::speculative_iq {

/// Output rows a Qwen3.8 speculative draft head scores: the Flash-Next MTP
/// head and the 27B DFlash2 block head. Over all 248,320 rows each draft row
/// reads the whole output head (675 MB on Flash-Next, about 3 ms on gfx1151
/// and 12-18% of decode time; 0.97 GiB per 27B DFlash2 block). Byte-level BPE
/// numbers tokens in merge order, and in this vocabulary the early merges are
/// the frequent tokens: the first 98,304 cover ~99.8% of the tokens in English
/// code and prose (measured, not guaranteed; other text falls back to the full
/// head). The draft scores those rows in place, plus a small per-request
/// table: the special tokens (chat, thinking and tool-call markers at the end
/// of the vocabulary) and every other token the request has already used.
///
/// Only proposals change. The target verifies every drafted token over the
/// full vocabulary, so greedy output is unchanged. Sampled proposals are
/// corrected against the distribution they were drawn from.
inline constexpr std::uint32_t kDraftVocabPrefix = 98304;

/// Rows of the per-request table: the special tokens, then the request's own
/// tokens above kDraftVocabPrefix in first-use order.
inline constexpr std::uint32_t kDraftVocabExtraRows = 1024;

/// Runtime-configurable shortlist prefix (TOBU_FNX_DRAFT_VOCAB_PREFIX, default
/// 98304; e.g. 32768 / 49152 / 65536 / 98304; 0 disables the small head).
/// Rounded down to a multiple of 256 so quantized output rows stay block-aligned.
[[nodiscard]] inline std::uint32_t ResolvedDraftVocabPrefix(
    std::uint32_t vocab_size) noexcept {
  if (vocab_size <= kDraftVocabExtraRows + 4096)
    return 0;
  std::uint32_t prefix = kDraftVocabPrefix;
  if (const char* e = std::getenv("TOBU_FNX_DRAFT_VOCAB_PREFIX");
      e != nullptr && e[0] != '\0') {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(e, &end, 10);
    if (end != e) {
      if (parsed == 0)
        return 0;
      prefix = static_cast<std::uint32_t>(parsed);
    }
  }
  const std::uint32_t max_prefix = vocab_size - kDraftVocabExtraRows;
  if (prefix > max_prefix)
    prefix = max_prefix;
  if (prefix < 4096)
    prefix = 4096;
  prefix = (prefix / 256U) * 256U;
  return prefix;
}

/// Committed tokens the head choice looks back over.
inline constexpr std::size_t kDraftVocabWindow = 32;

/// Whether a request's cycle may draft through the small head; the table then
/// decides per cycle (DraftVocab::Fits). Penalties and constraints never
/// matter: drafts ignore both, and verification applies them over the full
/// target vocabulary. Sampled requests may at any session count: verification
/// corrects their proposals against the full target distribution, and the
/// choice reads only the request's own tokens, so seeded output does not
/// depend on overlapping requests. Greedy requests use the small head on one
/// session, when they decode alone (`occupancy`, the requests in this decode
/// step, is 1, so no peer shares the step), or in a jointly planned batch;
/// greedy requests in an unplanned multi-session batch keep the full head.
[[nodiscard]] constexpr bool DraftSubsetAllowed(bool sampled,
                                                std::uint32_t sessions,
                                                std::uint32_t occupancy,
                                                bool planned_batch) noexcept {
  return sampled || sessions == 1 || occupancy == 1 || planned_batch;
}

/// The request's draft vocabulary and when to use it. A token is a miss when
/// it is outside the prefix, not special and not yet in the request's table
/// (or the table is full). A draft cycle uses the small head when its anchor
/// is not a miss and at most one of the last kDraftVocabWindow committed
/// tokens was, so text that keeps bringing new tokens (a short reply in
/// another script) drafts over the full vocabulary as before, a lone new
/// word does not leave the small head, and a request that repeats its own
/// vocabulary (code and comments in the user's language) gets the small
/// head. Everything is a function of the request's own token history, so
/// batched, isolated and restored sessions draft the same way.
class DraftVocab {
public:
  /// `rare_rows`: table rows left after the special tokens.
  explicit DraftVocab(std::uint32_t rare_rows = 0) : capacity_(rare_rows) {}

  void Reset() {
    rare_.clear();
    known_.clear();
    scanned_ = 0;
    last_miss_.reset();
    prior_miss_.reset();
  }

  /// Takes in `committed[scanned()..]`. Appends the newly tabled tokens to
  /// `added` in table order. `common(id)` is true for prefix and special IDs.
  template<typename Common>
  void CatchUp(std::span<const std::int32_t> committed, Common common,
               std::vector<std::int32_t>* added) {
    for (; scanned_ < committed.size(); ++scanned_) {
      const std::int32_t id = committed[scanned_];
      if (common(id) || Known(id))
        continue;
      prior_miss_ = last_miss_;
      last_miss_ = scanned_;
      if (id < 0 || rare_.size() >= capacity_)
        continue;
      if (known_.size() <= static_cast<std::size_t>(id))
        known_.resize(static_cast<std::size_t>(id) + 1, false);
      known_[static_cast<std::size_t>(id)] = true;
      rare_.push_back(id);
      if (added != nullptr)
        added->push_back(id);
    }
  }

  /// tobu: Pre-seeds rare tokens (e.g. from active tobu-link files/symbols) into the
  /// request's small-head table without affecting `scanned_` or miss recency.
  template<typename Common>
  void Seed(std::span<const std::int32_t> tokens, Common common,
            std::vector<std::int32_t>* added) {
    for (const std::int32_t id : tokens) {
      if (id < 0 || common(id) || Known(id))
        continue;
      if (rare_.size() >= capacity_)
        break;
      if (known_.size() <= static_cast<std::size_t>(id))
        known_.resize(static_cast<std::size_t>(id) + 1, false);
      known_[static_cast<std::size_t>(id)] = true;
      rare_.push_back(id);
      if (added != nullptr)
        added->push_back(id);
    }
  }

  /// Whether a cycle anchored on `anchor`, after the scanned tokens, drafts
  /// through the small head.
  template<typename Common>
  [[nodiscard]] bool Fits(std::int32_t anchor, Common common) const {
    return (common(anchor) || Known(anchor)) && Quiet();
  }

  /// Whether the window allows the small head; Fits also needs the anchor.
  [[nodiscard]] bool Quiet() const noexcept {
    // tobu: Fenster per TOBU_FNX_DRAFT_VOCAB_WINDOW (Standard 32 wie Gufo; 0 = kleiner Kopf, sobald der Anker passt).
    // Ändert nur Entwürfe, nie die Ausgabe (Prüfung über das volle Vokabular).
    static const std::size_t window = [] {
      const char* e = std::getenv("TOBU_FNX_DRAFT_VOCAB_WINDOW");
      return e != nullptr ? static_cast<std::size_t>(std::strtoul(e, nullptr, 10)) : kDraftVocabWindow;
    }();
    return window == 0 || !prior_miss_ || *prior_miss_ + window < scanned_;
  }

  [[nodiscard]] std::size_t scanned() const noexcept { return scanned_; }
  [[nodiscard]] std::optional<std::size_t> last_miss() const noexcept { return last_miss_; }
  /// Tabled rare tokens, in table order.
  [[nodiscard]] std::span<const std::int32_t> rare() const noexcept {
    return rare_;
  }

private:
  [[nodiscard]] bool Known(std::int32_t id) const {
    return id >= 0 && static_cast<std::size_t>(id) < known_.size() &&
           known_[static_cast<std::size_t>(id)];
  }

  std::uint32_t capacity_;
  std::vector<std::int32_t> rare_;
  std::vector<bool> known_;
  std::size_t scanned_{0};
  std::optional<std::size_t> last_miss_;
  std::optional<std::size_t> prior_miss_;  ///< the miss before last_miss_
};

}  // namespace gufo::speculative_iq

#endif
