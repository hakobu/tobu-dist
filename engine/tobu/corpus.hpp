// tobu-fnx: Fremdkorpus für Copy-Entwürfe (E4, tobu-link). Copyright (c) 2026 hakobu, Apache-2.0 (tobu).
//
// Gufos Prompt-Lookup kopiert nur aus dem eigenen Verlauf der Session. tobu kennt zusätzlich die Dateien des
// Arbeitsstands (tobu-link bzw. --workspace, server/agent/drafts.py WorkspaceCache). Dieser Index liefert, wenn der
// Verlauf keinen Treffer hat, eine Fortsetzung aus diesen Dateien: dieselbe Regel wie Gufo (mindestens `minimum`
// gleiche Kontext-Tokens, Schlüssel aus den letzten drei Tokens), geprüft wird wie jeder Entwurf vom Zielmodell –
// die Ausgabe hängt also nie vom Korpus ab, nur die Geschwindigkeit.
#ifndef TOBU_FNX_CORPUS_HPP_
#define TOBU_FNX_CORPUS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <new>
#include <span>
#include <unordered_map>
#include <vector>

namespace tobu {

class Corpus {
public:
  static constexpr std::size_t kKey = 3;           // wie speculative::PromptLookup::kKeyTokens
  static constexpr std::size_t kMaxCandidates = 64;  // je Schlüssel die jüngsten lebenden Fundstellen
  static constexpr std::size_t kMaxMatch = 64;        // wie speculative::PromptLookup::kMaxMatch
  static constexpr std::size_t kResumeMinMatch = 5;   // wie speculative::PromptLookup::kResumeMinMatch
  static constexpr std::size_t kResumeWindow = 512;   // wie speculative::PromptLookup::kResumeWindow
  static constexpr std::size_t kResumeBack = 8;       // wie speculative::PromptLookup::kResumeBack
  static constexpr std::int32_t kMaxSlots = 128;
  static constexpr std::int32_t kStoreBase = 1 << 24;  // Ids ab hier: Antwort-Speicher (Server: XSTORE_BASE)
  static constexpr std::int32_t kStoreBucketStride = 1 << 16;  // 65.536 Docs je Mandant/Scope (16.384 Buckets)
  static constexpr std::int32_t kPredBase = kStoreBase - 512;  // [kPredBase, kStoreBase): 2 Predictions je Slot (Basis c85987f-ABI-kompatibel, Slots 0..127)
  static constexpr std::int32_t kToolBase = kPredBase - 256;   // [kToolBase, kPredBase): 1 Qwen-XML Tool-Hint je Slot (Basis c85987f-ABI-kompatibel, Slots 0..127)
  static constexpr std::int32_t kUnfiltered = -2;
  /// Verdichtung in Scheiben (TOB-57): je Set/Drop höchstens so viele Kandidatenlisten (mindestens), dazu je
  /// gesetztem/entferntem Token kSweepPerToken weitere – die Verdichtung ist damit fertig, bevor wieder tot > lebend
  /// gilt, und kein einzelner Aufruf trägt den ganzen Index.
  static constexpr std::size_t kSweepSlice = 8192;
  static constexpr std::size_t kSweepPerToken = 4;

  struct Resume {
    std::int32_t id{-1};
    std::uint32_t gen{0};
    std::size_t pos{0};
    [[nodiscard]] bool active() const noexcept { return id >= 0; }
    void Clear() noexcept {
      id = -1;
      gen = 0;
      pos = 0;
    }
  };

  struct Match {
    const std::vector<std::int32_t>* doc{nullptr};
    std::size_t pos{0};     // Index des ersten zu kopierenden Tokens im Dokument
    std::size_t length{0};  // gleiche Kontext-Tokens vor pos
    std::int32_t id{-1};    // Dokument-Id (>= kStoreBase: Speicher früherer Antworten, sonst Datei)
    std::uint32_t gen{0};   // Generation des Dokuments beim Indizieren (für Resume-Prüfung)
  };

  struct SuffixMatch {
    std::array<std::int32_t, 64> tokens{};
    std::array<float, 64> q{};
    std::uint32_t count{0};
    std::size_t pos{0};
    std::size_t length{0};
    std::size_t support{0};
    std::int32_t id{-1};
    std::uint32_t gen{0};
  };

  /// Dokument setzen oder ersetzen. Ersetzen = Drop + neu indizieren, ohne Neuaufbau: die alten Fundstellen bleiben
  /// im Index, gehören aber zu einer alten Generation und werden von Find übersprungen.
  void Set(std::int32_t id, std::vector<std::int32_t> tokens) {
    const std::size_t n = tokens.size();
    const std::size_t old = Drop(id, false);
    auto& d = docs_[id];
    d.tokens = std::move(tokens);
    d.gen = ++gen_;
    total_ += n;
    Reserve(used_ + n);  // höchstens ein neuer Schlüssel je Token: kein Wachsen mitten im Indizieren
    Migrate(kMigrateSlice + kMigratePerToken * n);
    Index(id, d);
    Sweep(n + old);
  }

  /// Dokument entfernen (lazy): seine Fundstellen zählen als tot und werden von Find übersprungen. Verdichtet wird,
  /// sobald mehr tote als lebende Tokens im Index stehen, und zwar in Scheiben über die folgenden Set/Drop
  /// (amortisiert O(1) je Token, kein einzelner Aufruf O(Index)).
  void Drop(std::int32_t id) { (void)Drop(id, true); }

  /// Alle Dokumente im halboffenen Id-Bereich [lo, hi) entfernen (z. B. kompletter Mandanten-Bucket vor
  /// Wiederverwendung einer Scope-Id -> schließt Mandanten-Lecks auch nach früheren Einzelfehlern).
  std::size_t DropRange(std::int32_t lo, std::int32_t hi) {
    std::vector<std::int32_t> ids;
    for (const auto& kv : docs_) {
      if (kv.first >= lo && kv.first < hi) ids.push_back(kv.first);
    }
    std::size_t removed_tok = 0;
    for (const std::int32_t id : ids) removed_tok += Drop(id, false);
    if (!ids.empty()) Sweep(removed_tok);
    return ids.size();
  }

  void Clear() {
    docs_.clear();
    ClearIndex();
    total_ = 0;
  }

  /// Platz für `keys` Schlüssel vorhalten. Wächst die Tabelle, zieht sie schrittweise um (je Set/Drop eine Scheibe,
  /// Find sucht solange in beiden Tabellen) – kein Aufruf hasht den ganzen Index auf einmal um.
  void Reserve(std::size_t keys) {
    if (cur_.cap != 0 && (keys + tombs_) * 2 <= cur_.cap) return;  // Last <= 1/2 inkl. Grabsteinen
    Migrate(SIZE_MAX);  // noch ein Umzug offen (nur bei sehr großen Dokumenten): erst abschließen
    if ((keys + tombs_) * 2 <= cur_.cap) return;
    std::size_t cap = cur_.cap == 0 ? kMinSlots : cur_.cap;
    while (keys * 2 > cap) cap *= 2;
    old_ = std::move(cur_);  // wachsen oder (gleich groß) Grabsteine räumen
    cur_ = Table(cap);
    tombs_ = 0;
    moved_ = 0;
    if (old_.cap <= kMigrateSlice) Migrate(SIZE_MAX);
  }

  [[nodiscard]] bool empty() const noexcept { return docs_.empty(); }
  [[nodiscard]] std::size_t tokens() const noexcept { return total_; }
  [[nodiscard]] std::size_t documents() const noexcept { return docs_.size(); }
  /// Tokens entfernter/ersetzter Dokumente, deren Fundstellen noch im Index stehen können (bis die Verdichtung durch ist).
  [[nodiscard]] std::size_t dead_tokens() const noexcept { return dead_; }
  /// Läuft gerade eine Verdichtung (in Scheiben)?
  [[nodiscard]] bool compacting() const noexcept { return sweeping_; }
  /// Schlüssel im Index (Kandidatenlisten mit mindestens einer Fundstelle oder noch nicht verdichtet).
  [[nodiscard]] std::size_t keys() const noexcept { return used_; }

  /// Längster Treffer für den Kontext `history` + `tail` (Ende = jüngstes Token), mindestens `minimum` Tokens.
  /// Mit `resume`: im Anschlussfenster [pos - kResumeBack, pos + kResumeWindow] desselben Dokuments derselben
  /// Generation reichen `kResumeMinMatch` Tokens (wie PromptLookup::Find); mit `require_resume` nur dort (>= minimum).
  [[nodiscard]] Match Find(std::span<const std::int32_t> history, std::span<const std::int32_t> tail,
                           std::size_t minimum, const Resume* resume = nullptr,
                           bool require_resume = false,
                           std::int32_t slot_id = kUnfiltered,
                           std::int32_t store_scope = kUnfiltered) const {
    Match best;
    const bool has_resume = resume != nullptr && resume->active();
    if (require_resume && !has_resume) return best;
    const std::size_t n = history.size() + tail.size();
    const std::size_t eff_min = require_resume ? minimum : std::min(minimum, kResumeMinMatch);
    if (n < std::max(eff_min, kKey) || used_ == 0) return best;
    const auto at = [&](std::size_t i) {  // Kontext-Token i (0 = ältestes)
      return i < history.size() ? history[i] : tail[i - history.size()];
    };
    const std::uint32_t l = Lookup(Key(at(n - 3), at(n - 2), at(n - 1)));
    if (l == kNone) return best;
    bool best_priority = false;
    for (const auto& [id, gen, pos] : lists_[l].v) {
      // Mandanten-/Slot-Trennung: Tool-Hints & Predictions strikt je Slot (< kMaxSlots), Response-Store strikt je Scope
      if (id >= kToolBase && id < kPredBase) {
        if (slot_id != kUnfiltered && (slot_id < 0 || slot_id >= kMaxSlots || id != kToolBase + slot_id)) continue;
      } else if (id >= kPredBase && id < kStoreBase) {
        if (slot_id != kUnfiltered && (slot_id < 0 || slot_id >= kMaxSlots || (id - kPredBase) / 2 != slot_id)) continue;
      } else if (id >= kStoreBase) {
        if (store_scope != kUnfiltered) {
          if (store_scope < 0) continue;
          const std::int32_t slo = kStoreBase + store_scope * kStoreBucketStride;
          if (id < slo || id >= slo + kStoreBucketStride) continue;
        }
      }
      const auto d = docs_.find(id);
      // tote Fundstelle: Dokument entfernt oder seither ersetzt (andere Generation)
      if (d == docs_.end() || d->second.gen != gen || pos >= d->second.tokens.size()) continue;
      const auto& doc = d->second.tokens;
      std::size_t len = 0;
      // höchstens kMaxMatch rückwärts (wie Gufos PromptLookup): lange gleiche Läufe kosten sonst je Schritt O(Länge)
      while (len < kMaxMatch && len < n && len < pos && doc[pos - 1 - len] == at(n - 1 - len)) ++len;
      const bool is_pred = id >= kPredBase && id < kStoreBase;
      const bool resumes = has_resume && id == resume->id && gen == resume->gen &&
                           pos + kResumeBack >= resume->pos && pos <= resume->pos + kResumeWindow;
      const bool allowed = require_resume ? (resumes && len >= minimum)
                                          : (len >= minimum || ((resumes || is_pred) && len >= kResumeMinMatch));
      const bool prio = resumes || is_pred;
      // Gleichstand: Fortsetzung/Prediction bevorzugen, sonst jüngere (zuletzt/priorisiert indizierte) Stelle.
      if (allowed && (len > best.length || (len == best.length && (prio || !best_priority)))) {
        best = {&doc, pos, len, id, gen};
        best_priority = prio;
      }
    }
    return best;
  }

  /// Frequenzgewichteter Suffix-Rollout über Dokument-Id-Bereich [id_lo, id_hi).
  [[nodiscard]] SuffixMatch FindSuffix(std::span<const std::int32_t> history, std::span<const std::int32_t> tail,
                                       std::size_t minimum, std::size_t max_steps, float min_q0, float min_path_p,
                                       std::int32_t id_lo, std::int32_t id_hi,
                                       const Resume* resume = nullptr) const {
    SuffixMatch out{};
    const std::size_t n = history.size() + tail.size();
    if (n < std::max(minimum, kKey) || used_ == 0 || max_steps == 0) return out;
    const auto at = [&](std::size_t i) {
      return i < history.size() ? history[i] : tail[i - history.size()];
    };
    const std::uint32_t l = Lookup(Key(at(n - 3), at(n - 2), at(n - 1)));
    if (l == kNone) return out;
    const bool has_resume = resume != nullptr && resume->active();
    struct Cand {
      const std::vector<std::int32_t>* doc;
      std::size_t pos;
      std::int32_t id;
      std::uint32_t gen;
    };
    std::array<Cand, kMaxCandidates> best_c{};
    std::size_t n_best = 0, best_len = 0;
    const auto& vec = lists_[l].v;
    // rückwärts (jüngste zuerst) für deterministische Gleichstands-Reihenfolge
    for (std::size_t idx = vec.size(); idx-- > 0;) {
      const auto& [id, gen, pos] = vec[idx];
      if (id < id_lo || id >= id_hi) continue;
      const auto d = docs_.find(id);
      if (d == docs_.end() || d->second.gen != gen || pos >= d->second.tokens.size()) continue;
      const auto& doc = d->second.tokens;
      std::size_t len = 0;
      while (len < kMaxMatch && len < n && len < pos && doc[pos - 1 - len] == at(n - 1 - len)) ++len;
      const bool resumes = has_resume && id == resume->id && gen == resume->gen &&
                           pos + kResumeBack >= resume->pos && pos <= resume->pos + kResumeWindow;
      const std::size_t req = resumes ? std::min(minimum, kResumeMinMatch) : minimum;
      if (len < req) continue;
      if (len > best_len) {
        best_len = len;
        n_best = 0;
        best_c[n_best++] = {&doc, pos, id, gen};
      } else if (len == best_len && n_best < kMaxCandidates) {
        best_c[n_best++] = {&doc, pos, id, gen};
      }
    }
    if (n_best == 0) return out;
    out.pos = best_c[0].pos;
    out.id = best_c[0].id;
    out.gen = best_c[0].gen;
    out.length = best_len;
    out.support = n_best;
    std::array<Cand, kMaxCandidates> active = best_c;
    std::size_t n_act = n_best;
    const std::size_t lim = std::min<std::size_t>(max_steps, 64);
    float path_p = 1.0F;
    for (std::size_t s = 0; s < lim && n_act > 0; ++s) {
      std::array<std::int32_t, kMaxCandidates> uniq_tok{};
      std::array<std::uint32_t, kMaxCandidates> uniq_cnt{};
      std::size_t n_uniq = 0, valid = 0;
      for (std::size_t i = 0; i < n_act; ++i) {
        const std::size_t p = active[i].pos + s;
        if (p >= active[i].doc->size()) continue;
        const std::int32_t tok = (*active[i].doc)[p];
        ++valid;
        std::size_t u = 0;
        for (; u < n_uniq; ++u)
          if (uniq_tok[u] == tok) { ++uniq_cnt[u]; break; }
        if (u == n_uniq && n_uniq < kMaxCandidates) {
          uniq_tok[n_uniq] = tok;
          uniq_cnt[n_uniq] = 1;
          ++n_uniq;
        }
      }
      if (valid == 0) break;
      std::size_t best_u = 0;
      for (std::size_t u = 1; u < n_uniq; ++u)
        if (uniq_cnt[u] > uniq_cnt[best_u]) best_u = u;
      const float q = static_cast<float>(uniq_cnt[best_u]) / static_cast<float>(valid);
      if (s == 0 && q < min_q0) break;
      path_p *= q;
      if (s > 0 && path_p < min_path_p) break;
      const std::int32_t pick = uniq_tok[best_u];
      out.tokens[s] = pick;
      out.q[s] = q;
      out.count = static_cast<std::uint32_t>(s + 1);
      std::size_t next_act = 0;
      for (std::size_t i = 0; i < n_act; ++i) {
        const std::size_t p = active[i].pos + s;
        if (p < active[i].doc->size() && (*active[i].doc)[p] == pick)
          active[next_act++] = active[i];
      }
      n_act = next_act;
    }
    return out;
  }

private:
  struct Doc {
    std::vector<std::int32_t> tokens;
    std::uint32_t gen{0};  // Generation beim Set; Fundstellen älterer Generationen sind tot
  };
  struct Pos {
    std::int32_t id;    // Dokument
    std::uint32_t gen;  // Generation des Dokuments beim Indizieren
    std::uint32_t pos;  // Index des Tokens nach dem Schlüssel
  };
  struct List {
    std::uint64_t key{0};
    std::uint32_t seen{0};  // drops_ beim letzten Entfernen toter Fundstellen: seither keine neuen toten, wenn gleich
    bool live{false};       // in der Tabelle (sonst frei, Index in free_)
    std::vector<Pos> v;     // älteste zuerst
  };
  struct Slot {
    std::uint64_t key;
    std::uint32_t tag;  // 0 leer, 1 Grabstein, sonst Index in lists_ + 2 (leer = 0: Tabelle per calloc, ohne Nullen)
  };
  struct Table {
    struct Free {
      void operator()(Slot* p) const noexcept { std::free(p); }
    };
    std::unique_ptr<Slot[], Free> s;
    std::size_t cap{0};  // Zweierpotenz oder 0
    Table() = default;
    explicit Table(std::size_t n) : s(static_cast<Slot*>(std::calloc(n, sizeof(Slot)))), cap(n) {
      if (!s) throw std::bad_alloc();
    }
  };
  static constexpr std::uint32_t kEmpty = 0;
  static constexpr std::uint32_t kTomb = 1;
  static constexpr std::uint32_t kNone = 0xffffffffU;
  static constexpr std::size_t kMinSlots = 1024;
  static constexpr std::size_t kMigrateSlice = 16384;  // Slots der alten Tabelle je Set/Drop, dazu 4 je Token
  static constexpr std::size_t kMigratePerToken = 4;

  static std::uint64_t Key(std::int32_t a, std::int32_t b, std::int32_t c) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) * 0x9E3779B97F4A7C15ULL) ^
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) << 21) ^ static_cast<std::uint32_t>(c);
  }
  static std::size_t Home(const Table& t, std::uint64_t key) noexcept {
    return static_cast<std::size_t>((key * 0xD6E8FEB86659FD93ULL) >> 32) & (t.cap - 1);
  }

  // Slot des Schlüssels in t oder SIZE_MAX
  static std::size_t Probe(const Table& t, std::uint64_t key) noexcept {
    if (t.cap == 0) return SIZE_MAX;
    const std::size_t mask = t.cap - 1;
    for (std::size_t i = Home(t, key);; i = (i + 1) & mask) {
      const Slot& s = t.s[i];
      if (s.tag == kEmpty) return SIZE_MAX;
      if (s.tag != kTomb && s.key == key) return i;
    }
  }

  std::uint32_t Lookup(std::uint64_t key) const noexcept {
    std::size_t i = Probe(cur_, key);
    if (i != SIZE_MAX) return cur_.s[i].tag - 2;
    i = Probe(old_, key);  // Umzug läuft: noch nicht umgezogene Schlüssel
    return i != SIZE_MAX ? old_.s[i].tag - 2 : kNone;
  }

  // Liste zum Schlüssel, neu angelegt falls nötig (in der aktuellen Tabelle). Platz ist per Reserve vorgehalten.
  List& Upsert(std::uint64_t key) {
    const std::size_t mask = cur_.cap - 1;
    std::size_t tomb = SIZE_MAX, i = Home(cur_, key);
    for (;; i = (i + 1) & mask) {
      const Slot& s = cur_.s[i];
      if (s.tag == kEmpty) break;
      if (s.tag == kTomb) {
        if (tomb == SIZE_MAX) tomb = i;
      } else if (s.key == key) {
        return lists_[s.tag - 2];
      }
    }
    if (const std::size_t o = Probe(old_, key); o != SIZE_MAX) return lists_[old_.s[o].tag - 2];
    if (tomb != SIZE_MAX) {
      i = tomb;
      --tombs_;
    }
    std::uint32_t l;
    if (!free_.empty()) {
      l = free_.back();
      free_.pop_back();
    } else {
      l = static_cast<std::uint32_t>(lists_.size());
      lists_.emplace_back();  // deque: wachsen verschiebt keine bestehenden Listen
    }
    cur_.s[i] = {key, l + 2};
    ++used_;
    List& L = lists_[l];
    L.key = key;
    L.seen = drops_;
    L.live = true;
    return L;
  }

  void Erase(std::uint32_t l) {
    List& L = lists_[l];
    if (const std::size_t i = Probe(cur_, L.key); i != SIZE_MAX) {
      cur_.s[i].tag = kTomb;
      ++tombs_;
    } else if (const std::size_t o = Probe(old_, L.key); o != SIZE_MAX) {
      old_.s[o].tag = kTomb;  // wird beim Umzug übersprungen
    }
    --used_;
    L.live = false;
    std::vector<Pos>().swap(L.v);
    free_.push_back(l);
  }

  // Bis zu `budget` Slots der alten Tabelle in die aktuelle umziehen; fertig: alte Tabelle freigeben.
  void Migrate(std::size_t budget) {
    if (old_.cap == 0) return;
    const std::size_t mask = cur_.cap - 1;
    for (; moved_ < old_.cap && budget > 0; ++moved_, --budget) {
      const Slot& s = old_.s[moved_];
      if (s.tag <= kTomb) continue;
      std::size_t i = Home(cur_, s.key);
      while (cur_.s[i].tag != kEmpty) i = (i + 1) & mask;
      cur_.s[i] = s;
    }
    if (moved_ == old_.cap) old_ = Table();
  }

  bool Dead(const Pos& p) const {
    const auto d = docs_.find(p.id);
    return d == docs_.end() || d->second.gen != p.gen;
  }

  void Index(std::int32_t id, const Doc& d) {
    const auto& t = d.tokens;
    for (std::size_t i = kKey; i < t.size(); ++i) {
      List& L = Upsert(Key(t[i - 3], t[i - 2], t[i - 1]));
      auto& v = L.v;
      if (v.size() >= kMaxCandidates && L.seen != drops_) {
        // volle Liste: zuerst tote Fundstellen verdrängen, nicht lebende (TOB-57: sonst sinkt die Trefferquote nach
        // wiederholtem Ersetzen). Einmal je Drop-Epoche, danach kommen bis zum nächsten Drop keine toten hinzu.
        std::erase_if(v, [&](const Pos& p) { return Dead(p); });
        L.seen = drops_;
      }
      if (v.size() >= kMaxCandidates) v.erase(v.begin());
      v.push_back({id, d.gen, static_cast<std::uint32_t>(i)});
    }
  }

  // -> Tokens des entfernten Dokuments (0: gab es nicht)
  std::size_t Drop(std::int32_t id, bool sweep) {
    auto it = docs_.find(id);
    if (it == docs_.end()) return 0;
    const std::size_t n = it->second.tokens.size();
    total_ -= n;
    dead_ += n;
    ++drops_;
    docs_.erase(it);
    if (docs_.empty()) {
      ClearIndex();
      return n;
    }
    if (!sweeping_ && dead_ > total_) {
      sweeping_ = true;
      cursor_ = 0;
      sweep_dead_ = dead_;
    }
    if (sweep) {
      Migrate(kMigrateSlice + kMigratePerToken * n);
      Sweep(n);
    }
    return n;
  }

  // Eine Scheibe Verdichtung: tote Fundstellen an Ort und Stelle entfernen, leere Listen freigeben (Grabstein in der
  // Tabelle). Lebende Fundstellen behalten ihre Reihenfolge (jüngste zuletzt). Was während der Verdichtung stirbt,
  // bleibt für die nächste gezählt.
  void Sweep(std::size_t tokens) {
    if (!sweeping_) return;
    std::size_t budget = kSweepSlice + kSweepPerToken * tokens;
    const std::size_t end = lists_.size();
    for (; cursor_ < end && budget > 0; ++cursor_, --budget) {
      List& L = lists_[cursor_];
      if (!L.live) continue;
      std::erase_if(L.v, [&](const Pos& p) { return Dead(p); });
      if (L.v.empty()) Erase(static_cast<std::uint32_t>(cursor_));
    }
    if (cursor_ < end) return;
    sweeping_ = false;
    dead_ -= sweep_dead_;
  }

  void ClearIndex() {
    cur_ = Table();
    old_ = Table();
    moved_ = 0;
    lists_.clear();
    free_.clear();
    used_ = tombs_ = 0;
    dead_ = 0;
    sweeping_ = false;
    cursor_ = sweep_dead_ = 0;
  }

  std::unordered_map<std::int32_t, Doc> docs_;
  // Index (TOB-57): flache Tabelle mit linearer Sondierung (Schlüssel -> Liste), Listen in einer deque. Wachsen zieht
  // nur die 16-Byte-Slots schrittweise um, Listen bleiben an ihrem Platz; vorgehalten wird je Set für alle Tokens.
  Table cur_;
  Table old_;                        // beim Wachsen: noch nicht umgezogene Slots ab moved_
  std::size_t moved_{0};
  std::deque<List> lists_;
  std::vector<std::uint32_t> free_;  // freigegebene Listen (Verdichtung)
  std::size_t used_{0};              // Schlüssel (beide Tabellen)
  std::size_t tombs_{0};             // Grabsteine der aktuellen Tabelle
  std::size_t total_{0};
  std::size_t dead_{0};      // Tokens toter Dokumente, die noch im Index stehen können
  std::uint32_t gen_{0};     // fortlaufende Generation je Set (Überlauf erst nach 2^32 Set, praktisch ausgeschlossen)
  std::uint32_t drops_{0};   // Drop-Epoche (je entferntem/ersetztem Dokument)
  bool sweeping_{false};
  std::size_t cursor_{0};      // nächste Liste der laufenden Verdichtung
  std::size_t sweep_dead_{0};  // dead_ beim Start der Verdichtung
};

}  // namespace tobu

#endif  // TOBU_FNX_CORPUS_HPP_
