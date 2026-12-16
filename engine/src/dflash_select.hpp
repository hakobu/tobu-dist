// tobu (TOB-71): Auswahl der DFlash2-Entwürfe auf dem Host (keine GPU, kein Modell): Kandidaten je Zeile
// zusammenführen, Pfad über die Nachbar-Tabellen gehen, am Vertrauens-Produkt abschneiden.
// Copyright (c) 2026 hakobu, Apache-2.0. Verfahren nach DFlash2 (z-lab/dflash, MIT) und llama.cpp dflash2.cpp (MIT);
// eigener Code, siehe THIRD_PARTY.md. Entwürfe ändern nie die Ausgabe: jedes Token prüft das Zielmodell.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::flash_next_iq::dflash {

struct Candidate {
  float logit;
  std::int32_t id;
};

/// Beste `k` aus den Teil-Listen einer Zeile in einen wiederverwendbaren Puffer `out`; bei gleichem Logit die
/// kleinere Id (feste Reihenfolge). Leere Plätze: id < 0.
inline void MergeTopKInto(std::span<const Candidate> parts, std::size_t k, std::vector<Candidate>& out) {
  out.clear();
  if (out.capacity() < parts.size())
    out.reserve(parts.size());
  for (const auto& x : parts)
    if (x.id >= 0 && std::isfinite(x.logit))
      out.push_back(x);
  k = std::min(k, out.size());
  std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                    [](const Candidate& a, const Candidate& b) {
                      return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
                    });
  out.resize(k);
}

/// Beste `k` aus den Teil-Listen einer Zeile; bei gleichem Logit die kleinere Id (feste Reihenfolge). Leere Plätze: id < 0.
inline std::vector<Candidate> MergeTopK(std::span<const Candidate> parts, std::size_t k) {
  std::vector<Candidate> c;
  MergeTopKInto(parts, k, c);
  return c;
}

struct Pick {
  std::int32_t token;
  float confidence;  ///< softmax der Pfad-Bewertungen über die Kandidaten
};

/// Wiederverwendbare Puffer für SelectScores / SelectStep (keine Heap-Allokationen im heißen Entwurfspfad).
struct SelectScratch {
  std::vector<float> row;
  std::vector<float> score;
};

/// Pfad-Bewertungen je Kandidat (allokationsfrei über `scratch`): Logit + sum_r prev[r] * gate[r] * next(id)[r].
template <class Next>
std::span<const float> SelectScores(std::span<const Candidate> cands, std::span<const float> prev,
                                    std::span<const float> gate, Next&& next, SelectScratch& scratch) {
  const std::size_t rank = gate.size();
  if (scratch.row.size() != rank)
    scratch.row.resize(rank);
  scratch.score.resize(cands.size());
  for (std::size_t k = 0; k < cands.size(); ++k) {
    next(cands[k].id, std::span<float>(scratch.row));
    float s = 0.0F;
    for (std::size_t r = 0; r < rank; ++r)
      s += prev[r] * gate[r] * scratch.row[r];
    scratch.score[k] = cands[k].logit + s;
  }
  return std::span<const float>(scratch.score);
}

/// Pfad-Bewertungen je Kandidat: Logit + sum_r prev[r] * gate[r] * next(id)[r]. `next` schreibt die Zeile eines Tokens.
template <class Next>
std::vector<float> SelectScores(std::span<const Candidate> cands, std::span<const float> prev,
                                std::span<const float> gate, Next&& next) {
  SelectScratch scratch;
  (void)SelectScores(cands, prev, gate, std::forward<Next>(next), scratch);
  return std::move(scratch.score);
}

/// Ein Pfadschritt (allokationsfrei über `scratch`): Bewertung = Logit + sum_r prev[r] * gate[r] * next(id)[r].
template <class Next>
Pick SelectStep(std::span<const Candidate> cands, std::span<const float> prev, std::span<const float> gate, Next&& next,
                SelectScratch& scratch) {
  if (cands.empty())
    return {-1, 0.0F};
  const auto score = SelectScores(cands, prev, gate, std::forward<Next>(next), scratch);
  std::size_t best = 0;
  for (std::size_t k = 1; k < score.size(); ++k)
    if (score[k] > score[best])
      best = k;
  float sum = 0.0F;
  for (const float s : score)
    sum += std::exp(s - score[best]);
  return {cands[best].id, 1.0F / sum};
}

/// Ein Pfadschritt: Bewertung = Logit + sum_r prev[r] * gate[r] * next(id)[r]. `next` schreibt die Zeile eines Tokens.
template <class Next>
Pick SelectStep(std::span<const Candidate> cands, std::span<const float> prev, std::span<const float> gate, Next&& next) {
  SelectScratch scratch;
  return SelectStep(cands, prev, gate, std::forward<Next>(next), scratch);
}

/// Längster Anfang, dessen Vertrauens-Produkt >= `cut` bleibt; mindestens ein Token.
inline std::size_t ConfidencePrefix(std::span<const Pick> picks, float cut) {
  float p = 1.0F;
  std::size_t n = 0;
  for (const auto& x : picks) {
    p *= x.confidence;
    if (n > 0 && !(p >= cut))
      break;
    ++n;
  }
  return n;
}

}  // namespace gufo::models::flash_next_iq::dflash
