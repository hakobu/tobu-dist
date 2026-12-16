// tobu (kaizen 1b, TOB-38): Lehrerdaten-Senke für den Befehl TEACH. Copyright (c) 2026 hakobu, Apache-2.0.
#ifndef TOBU_TEACH_HPP_
#define TOBU_TEACH_HPP_

#include <cstdint>
#include <utility>
#include <vector>

namespace tobu {

/// Gesetzt nur während TEACH: der Prefill rechnet den MTP-Block mit vollem Körper über alle Zeilen und legt für
/// MTP-Positionen in `spans` ([Anfang, Ende) absolut; Position i liest Token i+1 und Rumpfzeile i, sagt Token i+2
/// voraus) das Residuum vor `hc_head` (r, 4 × 2560) und dessen Ausgabe (y, 2560) als fp16 ab.
struct TeachSink {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> spans;
  std::vector<std::uint32_t> pos;
  std::vector<std::uint16_t> r;
  std::vector<std::uint16_t> y;
  /// Stufe B: zusätzlich je Zeile das Residuum nach der Attention (a, vor hc_ffn), die MoE-Eingabe (m, hidden) und
  /// die MoE-Ausgabe (o, hidden, routed + shared, vor dem Residuum-Update).
  bool stage_b{false};
  std::vector<std::uint16_t> a;
  std::vector<std::uint16_t> m;
  std::vector<std::uint16_t> o;
  /// Runde 2 (TEACH_KL, cmd 28): Rumpf-Kopfausgabe hc_head(s_.res[j+1]) als fp16 [rows, hidden]
  /// für exakte Full-Vocab-KL-Destillation + Greedy-Argmax auf Colab.
  bool want_ty{false};
  std::vector<std::uint16_t> ty;
};

}  // namespace tobu

#endif
