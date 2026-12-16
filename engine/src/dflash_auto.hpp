// tobu (TOB-71): Wahl der Entwurfsquelle je Anfrage (`auto`): DFlash2 oder MTP, nach gemessenem Tempo.
// Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code, keine GPU, kein Modell. Die Wahl ändert nie die Ausgabe: beide
// Quellen liefern nur Vorschläge, jedes Token prüft das Zielmodell auf demselben Weg.
//
// Gemessen auf gfx1151 (24.11.2026): ein DFlash2-Entwurf kostet fest etwa 6 ms je Runde, ein MTP-Entwurf etwa 5 ms je
// Token. DFlash2 lohnt deshalb nur bei langen Ketten (Code, JSON); bei Prosa und Zusammenfassungen ist MTP schneller.
//
// Ablauf je Anfrage:
//  1. kTrial Runden DFlash2. Bringt es unter kMinTokens Tokens je Runde, läuft MTP (ohne Vergleich); das zeigt sich
//     meist schon nach kEarly Runden, dann endet das Stück dort.
//  2. Sonst kTrial Runden MTP, dann die schnellere Quelle (Tokens je Millisekunde); DFlash2 muss um kMargin vorn liegen.
//  3. Die unterlegene Quelle wird nach einer Haltezeit wieder für ein Stück nachgemessen. Bestätigt sich die Wahl,
//     verdoppelt sich die Haltezeit (bis kHoldMax); nach kurzen Ketten beginnt sie bei kHoldShort.
// Die Messwerte je Quelle sammeln sich über die Anfrage (mit Vergessen über etwa 64 Runden; jedes neue Stück halbiert
// das Gewicht der alten Werte seiner Quelle): Stichproben schärfen die Schätzung und folgen dem Text, wenn er wechselt.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace gufo::models::flash_next_iq::dflash {

/// Darf diese Anfrage überhaupt mit DFlash2 entwerfen? Nur greedy, allein laufend und ohne Grammatik (Werkzeuge,
/// Schema): dort prüft der Host jede Zeile gegen die Maske, DFlash2 war langsamer als MTP (x-tool −4 %).
/// `grammar_allowed` (TOBU_FNX_DFLASH_GRAMMAR=1) hebt nur die Grammatik-Regel auf, zum Messen.
constexpr bool RequestEligible(bool batched, bool greedy, bool grammar, bool grammar_allowed) noexcept {
  return !batched && greedy && (!grammar || grammar_allowed);
}

/// Adaptive verify width controller (B4/B8 gear) for DFlash2.
/// Starts at B8 (up to 7 drafted tokens). On low-acceptance stretches (EMA < 1.8
/// and 2 consecutive rounds <= 2 accepted after warmup), shrinks verify width to
/// B4 (3 drafted tokens) to cut MoE verify work; upshifts immediately back to B8
/// when a B4 window accepts all 3 drafts or EMA recovers >= 2.6.
class AdaptiveWidth {
public:
  static constexpr std::uint32_t kNarrowDrafts = 3;  // B4 = 1 anchor + 3 drafts
  static constexpr std::uint32_t kWideDrafts = 7;    // B8 = 1 anchor + 7 drafts
  static constexpr std::uint32_t kWarmupRounds = 4;
  static constexpr std::uint32_t kDownshiftStreak = 2;
  static constexpr double kDownshiftEma = 1.8;
  static constexpr double kUpshiftEma = 2.6;
  static constexpr double kAlpha = 0.25;

  void Reset(bool enabled = true) noexcept {
    enabled_ = enabled;
    narrow_ = false;
    rounds_ = 0;
    low_streak_ = 0;
    ema_accepted_ = 4.0;
  }

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }
  [[nodiscard]] bool narrow() const noexcept { return enabled_ && narrow_; }
  [[nodiscard]] double ema_accepted() const noexcept { return ema_accepted_; }

  [[nodiscard]] std::uint32_t MaxVerifyDrafts(std::uint32_t cap_drafts) const noexcept {
    if (!enabled_ || !narrow_)
      return cap_drafts;
    return std::min(cap_drafts, kNarrowDrafts);
  }

  void Observe(std::uint32_t drafted, std::uint32_t accepted) noexcept {
    if (!enabled_ || drafted == 0)
      return;
    ++rounds_;
    ema_accepted_ = (1.0 - kAlpha) * ema_accepted_ + kAlpha * static_cast<double>(accepted);
    if (!narrow_) {
      if (accepted <= 2)
        ++low_streak_;
      else
        low_streak_ = 0;
      if (rounds_ >= kWarmupRounds && low_streak_ >= kDownshiftStreak &&
          ema_accepted_ < kDownshiftEma) {
        narrow_ = true;
        low_streak_ = 0;
      }
    } else {
      if (accepted >= kNarrowDrafts || ema_accepted_ >= kUpshiftEma) {
        narrow_ = false;
        low_streak_ = 0;
      }
    }
  }

private:
  bool enabled_{true};
  bool narrow_{false};
  std::uint32_t rounds_{0};
  std::uint32_t low_streak_{0};
  double ema_accepted_{4.0};
};

/// Lossless draft carry across narrowed verify windows (e.g. DFlash2 drafted 7
/// tokens in one B8 block pass, adaptive width verified 3). If all verified
/// drafts accept and the next cycle's target bonus anchor equals leftover[0],
/// the remaining pre-drafted tokens [1..] are verified directly without running
/// another DFlash2 forward pass.
class PassCarryBuffer {
public:
  void Clear() noexcept {
    tokens_.clear();
    expected_pos_ = 0;
    active_ = false;
  }

  [[nodiscard]] bool active() const noexcept { return active_ && tokens_.size() >= 2; }
  [[nodiscard]] std::uint32_t expected_pos() const noexcept { return expected_pos_; }

  void Arm(std::uint32_t next_pos, std::span<const std::int32_t> leftover) {
    Clear();
    if (leftover.size() < 2)
      return;
    tokens_.assign(leftover.begin(), leftover.end());
    expected_pos_ = next_pos;
    active_ = true;
  }

  /// Consume carried draft tokens at `pos` when `anchor == tokens_[0]`.
  /// Always clears internal state; any unconsumed tail (if max_drafts < available)
  /// is written into `next_leftover` so FinishDecode only re-arms if this cycle accepts all.
  [[nodiscard]] std::vector<std::int32_t> TryConsume(
      std::uint32_t pos, std::int32_t anchor, std::uint32_t max_drafts,
      std::vector<std::int32_t>* next_leftover = nullptr) {
    std::vector<std::int32_t> out;
    if (next_leftover != nullptr)
      next_leftover->clear();
    if (!active_ || pos != expected_pos_ || tokens_.size() < 2 || tokens_[0] != anchor || max_drafts == 0) {
      Clear();
      return out;
    }
    const std::size_t avail = tokens_.size() - 1;
    const std::size_t take = std::min<std::size_t>(avail, max_drafts);
    out.assign(tokens_.begin() + 1, tokens_.begin() + 1 + take);
    // tokens_[0] is anchor at pos; out covers pos+1..pos+take. If all `take` drafts
    // accept, FinishDecode commits `1 + take` tokens and samples the next cycle's
    // target bonus anchor at pos + 1 + take, which aligns with tokens_[1 + take]
    // (NOT tokens_[take], which is already committed at pos + take).
    if (next_leftover != nullptr && avail > take + 1)
      next_leftover->assign(tokens_.begin() + 1 + take, tokens_.end());
    Clear();
    return out;
  }

private:
  std::vector<std::int32_t> tokens_;
  std::uint32_t expected_pos_{0};
  bool active_{false};
};

class AutoSource {
public:
  enum class Source : std::uint8_t { kDflash, kMtp, kPlain };
  static constexpr std::uint32_t kTrial = 8, kEarly = 4, kPlainTrial = 4,
                                 kHoldClose = 16, kHoldClear = 48, kHoldShort = 128,
                                 kHoldPlain = 16, kHoldMax = 256;
  static constexpr double kMargin = 1.03, kClear = 1.10, kMinTokens = 3.0,
                          kPlainTriggerTokens = 1.35, kPlainMargin = 1.03,
                          kDecay = 63.0 / 64.0;

  void Reset(bool mtp_first = false, bool plain_floor = false) noexcept {
    *this = AutoSource{};
    plain_floor_ = plain_floor;
    if (mtp_first) {
      source_ = Source::kMtp;
      winner_ = Source::kMtp;
      spec_winner_ = Source::kMtp;
    }
  }
  [[nodiscard]] Source source() const noexcept { return source_; }
  [[nodiscard]] bool plain_floor() const noexcept { return plain_floor_; }

  /// Eine fertige Runde der Quelle `s`: `tokens` übernommene Tokens in `ms` Millisekunden.
  void Observe(Source s, std::uint32_t tokens, double ms) noexcept {
    if (s != source_)
      return;
    Stat& st = stat_[Index(s)];
    st.tokens = st.tokens * kDecay + tokens;
    st.ms = st.ms * kDecay + ms;
    st.rounds = st.rounds * kDecay + 1.0;
    ++rounds_;
    tokens_ += tokens;
    if (!probing_) {
      if (plain_floor_ && source_ != Source::kPlain &&
          stat_[Index(Source::kPlain)].rounds == 0.0 &&
          rounds_ >= kTrial && Tokens(source_) < kPlainTriggerTokens) {
        spec_winner_ = source_;
        Enter(Source::kPlain, true);  // Erstmessung Plain-AR, wenn aktiver Entwerfer im Keller ist
        return;
      }
      if (rounds_ >= hold_) {
        if (source_ == Source::kPlain) {
          Enter(spec_winner_, true);  // Plain-Haltezeit um: besten Entwerfer nachmessen
        } else if (plain_floor_ && Tokens(source_) < kPlainTriggerTokens) {
          spec_winner_ = source_;
          Enter(Source::kPlain, true);  // Akzeptanz im Keller: Plain-AR gegenmessen
        } else {
          Enter(OtherSpec(source_), true);  // Haltezeit um: die andere Quelle nachmessen
        }
      }
      return;
    }
    if (source_ == Source::kPlain) {
      if (rounds_ >= kPlainTrial)
        Decide();
      return;
    }
    const std::uint32_t early = EarlyRounds();
    const double min_tok = MinTokens();
    const bool short_chains = source_ == Source::kDflash && early > 0 && rounds_ == early && tokens_ < min_tok * early;
    if (rounds_ < kTrial && !short_chains)
      return;
    if (source_ == Source::kDflash && stat_[Index(Source::kMtp)].rounds == 0.0 && Tokens(Source::kDflash) >= min_tok)
      Enter(Source::kMtp, true);  // erstes Stück sieht gut aus: jetzt MTP zum Vergleich
    else if (source_ == Source::kMtp && stat_[Index(Source::kDflash)].rounds == 0.0)
      Enter(Source::kDflash, true);  // MTP-first: nach dem ersten Stück DFlash2 zum Vergleich messen
    else
      Decide();
  }

private:
  static double MinTokens() noexcept {
    static const double v = [] {
      const char* e = std::getenv("TOBU_FNX_DFLASH_MIN_TOKENS");
      if (e == nullptr || *e == '\0')
        return kMinTokens;
      char* end = nullptr;
      const double x = std::strtod(e, &end);
      return (end != e && x >= 0.0 && x <= 8.0) ? x : kMinTokens;
    }();
    return v;
  }
  static std::uint32_t EarlyRounds() noexcept {
    static const std::uint32_t v = [] {
      const char* e = std::getenv("TOBU_FNX_DFLASH_EARLY");
      if (e == nullptr || *e == '\0')
        return kEarly;
      char* end = nullptr;
      const unsigned long x = std::strtoul(e, &end, 10);
      return (end != e && x <= kTrial) ? static_cast<std::uint32_t>(x) : kEarly;
    }();
    return v;
  }
  static std::uint32_t HoldShort() noexcept {
    static const std::uint32_t v = [] {
      const char* e = std::getenv("TOBU_FNX_DFLASH_HOLD_SHORT");
      if (e == nullptr || *e == '\0')
        return kHoldShort;
      char* end = nullptr;
      const unsigned long x = std::strtoul(e, &end, 10);
      return (end != e && x >= 1 && x <= kHoldMax) ? static_cast<std::uint32_t>(x) : kHoldShort;
    }();
    return v;
  }
  struct Stat {
    double tokens{0.0}, ms{0.0}, rounds{0.0};
  };
  static constexpr std::size_t Index(Source s) noexcept {
    return s == Source::kDflash ? 0 : (s == Source::kMtp ? 1 : 2);
  }
  static constexpr Source OtherSpec(Source s) noexcept {
    return s == Source::kDflash ? Source::kMtp : Source::kDflash;
  }
  [[nodiscard]] double Tokens(Source s) const noexcept {
    const Stat& st = stat_[Index(s)];
    return st.rounds > 0.0 ? st.tokens / st.rounds : 0.0;
  }
  [[nodiscard]] double Rate(Source s) const noexcept {
    const Stat& st = stat_[Index(s)];
    return st.ms > 0.0 ? st.tokens / st.ms : 0.0;
  }
  void Enter(Source to, bool probe) noexcept {
    if (probe) {  // neues Stück: die alten Werte dieser Quelle zählen nur noch halb
      Stat& st = stat_[Index(to)];
      st = {st.tokens * 0.5, st.ms * 0.5, st.rounds * 0.5};
    }
    source_ = to;
    probing_ = probe;
    rounds_ = 0;
    tokens_ = 0.0;
  }
  void Decide() noexcept {
    const double d = Rate(Source::kDflash), m = Rate(Source::kMtp);
    const bool long_chains = Tokens(Source::kDflash) >= MinTokens();
    // Ohne MTP-Messung (DFlash2 fiel schon an der Kettenlänge durch) gewinnt MTP.
    const Source spec_best = long_chains && m > 0.0 && d > m * kMargin ? Source::kDflash : Source::kMtp;
    spec_winner_ = spec_best;

    if (plain_floor_ && stat_[Index(spec_best)].rounds > 0.0 && Tokens(spec_best) < kPlainTriggerTokens) {
      if (stat_[Index(Source::kPlain)].rounds == 0.0) {
        Enter(Source::kPlain, true);  // Plain-Basis einmalig auf diesem Kontext messen
        return;
      }
      const double p = Rate(Source::kPlain);
      const double sb = Rate(spec_best);
      if (p > 0.0 && sb > 0.0 && p > sb * kPlainMargin) {
        hold_ = (decided_ && winner_ == Source::kPlain) ? std::min(hold_ * 2, kHoldMax) : kHoldPlain;
        winner_ = Source::kPlain;
        decided_ = true;
        Enter(Source::kPlain, false);
        return;
      }
    }

    const bool clear = m <= 0.0 || std::max(d, m) >= std::min(d, m) * kClear;
    // Kurze Ketten: selten nachmessen (jedes DFlash2-Stück kostet dort Tempo und stört den MTP-Längenregler).
    hold_ = !long_chains ? std::max(HoldShort(), std::min(hold_ * 2, kHoldMax))
            : decided_ && winner_ == spec_best ? std::min(hold_ * 2, kHoldMax)
            : clear ? kHoldClear : kHoldClose;
    winner_ = spec_best;
    decided_ = true;
    Enter(spec_best, false);
  }

  Source source_{Source::kDflash}, winner_{Source::kDflash}, spec_winner_{Source::kMtp};
  bool probing_{true}, decided_{false}, plain_floor_{false};
  std::uint32_t rounds_{0}, hold_{kHoldClose};
  double tokens_{0.0};
  Stat stat_[3];
};

}  // namespace gufo::models::flash_next_iq::dflash
