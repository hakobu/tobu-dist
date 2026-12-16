// tobu (TOB-88, Experiment, intern): Looped Layers – ein Schichtbereich [first, end) des Rumpfs läuft T-mal je Token.
// Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code, ohne GPU testbar (tests/loop_cpu_test.cpp).
//
// Ablauf eines Forward-Fensters [lo, hi) mit aktivem Plan (T = iterations):
//   lo … first-1, (first … end-1) × T, end … hi-1
// Jede Wiederholung t ≥ 1 hat eigenen Zustand (GatedDeltaNet-Zustand + Faltungsrest bzw. K/V-Cache der Attention):
// ein Token durchläuft dieselbe Schicht T-mal, jede Wiederholung ist für die Sequenz eine eigene „virtuelle Schicht“.
// Index im Sitzungszustand: num_layers + (t-1)·(end-first) + (layer-first).
// T = 1 (Standard) ist kein Plan: Steps/At liefern genau die Schichten lo … hi-1, die Engine rechnet wie heute.
//
// Adapter (optional, Datei TOBU_FNX_LOOP_ADAPTER, Format unten): vor Wiederholung t ≥ 1 wird das Residuum x
// (hc_count × hidden je Zeile) mit dem Eingang des Bereichs h0 gemischt und um ein rank-r-LoRA ergänzt:
//   x ← x + d_t ⊙ (h0 − x) + B_t · (A_t · x)
// d_t = 0, A_t = B_t = 0 ist exakt das reine Looping (x + 0 = x). Ohne Datei läuft das reine Looping ohne Kernel.
#ifndef TOBU_FNX_LOOP_PLAN_HPP_
#define TOBU_FNX_LOOP_PLAN_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace gufo::models::flash_next_iq::loop {

inline constexpr std::uint32_t kMaxIterations = 8;
inline constexpr std::uint32_t kMaxRank = 64;

struct Step {
  std::uint32_t layer;
  std::uint32_t iteration;  ///< 0 … iterations-1; außerhalb des Bereichs immer 0
};

struct Plan {
  std::uint32_t first{0};
  std::uint32_t end{0};
  std::uint32_t iterations{1};

  [[nodiscard]] bool Active() const noexcept { return iterations > 1 && end > first; }
  [[nodiscard]] std::uint32_t Width() const noexcept { return end > first ? end - first : 0; }
  /// Zusätzliche Zustände (virtuelle Schichten) je Sitzung.
  [[nodiscard]] std::uint32_t ExtraStates() const noexcept { return Active() ? (iterations - 1) * Width() : 0; }
  /// Der Bereich liegt ganz im Fenster [lo, hi) (nur dann wird darin wiederholt).
  [[nodiscard]] bool Inside(std::uint32_t lo, std::uint32_t hi) const noexcept {
    return Active() && first >= lo && end <= hi;
  }
  /// Schritte eines Forward-Fensters [lo, hi).
  [[nodiscard]] std::uint32_t Steps(std::uint32_t lo, std::uint32_t hi) const noexcept {
    const std::uint32_t n = hi > lo ? hi - lo : 0;
    return Inside(lo, hi) ? n + (iterations - 1) * Width() : n;
  }
  /// Schritt `step` (0 … Steps-1) im Fenster [lo, hi).
  [[nodiscard]] Step At(std::uint32_t lo, std::uint32_t hi, std::uint32_t step) const noexcept {
    if (!Inside(lo, hi) || lo + step < first)
      return {lo + step, 0};
    const std::uint32_t in = lo + step - first;  // Schritte ab dem Bereichsanfang
    const std::uint32_t looped = iterations * Width();
    if (in < looped)
      return {first + in % Width(), in / Width()};
    return {end + (in - looped), 0};
  }
  /// Schicht des nächsten Schritts; nach dem letzten Schritt `hi` (wie il + 1 ohne Plan).
  [[nodiscard]] std::uint32_t NextLayer(std::uint32_t lo, std::uint32_t hi, std::uint32_t step) const noexcept {
    return step + 1 < Steps(lo, hi) ? At(lo, hi, step + 1).layer : hi;
  }
  /// Index des Sitzungszustands (linear_/attention_) für eine Schicht in Wiederholung `iteration`.
  [[nodiscard]] std::uint32_t StateIndex(std::uint32_t num_layers, std::uint32_t layer,
                                         std::uint32_t iteration) const noexcept {
    return iteration == 0 ? layer : num_layers + (iteration - 1) * Width() + (layer - first);
  }
  /// Umkehrung von StateIndex: zu welcher Schicht ein Zustand gehört (für Typ und Größe beim Anlegen).
  [[nodiscard]] std::uint32_t LayerOfState(std::uint32_t num_layers, std::uint32_t index) const noexcept {
    return index < num_layers ? index : first + (index - num_layers) % Width();
  }
  /// Zustände je Sitzung (Rumpf + Wiederholungen); Snapshots und Checkpoints laufen über alle.
  [[nodiscard]] std::uint32_t StateCount(std::uint32_t num_layers) const noexcept {
    return num_layers + ExtraStates();
  }
  /// Letzter Durchlauf dieser Schicht für das Token (Taps, Lehrerdaten lesen nur hier).
  [[nodiscard]] bool FinalVisit(std::uint32_t layer, std::uint32_t iteration) const noexcept {
    return !Active() || layer < first || layer >= end || iteration + 1 == iterations;
  }
};

inline void SetError(std::string* e, const std::string& m) {
  if (e != nullptr)
    *e = m;
}

/// „first:end:T“ (end exklusiv), z. B. „16:24:2“. Leer oder T = 1 ergibt den inaktiven Plan.
inline std::optional<Plan> Parse(const char* spec, std::string* error) {
  Plan p;
  if (spec == nullptr || *spec == '\0')
    return p;
  unsigned a = 0, b = 0, t = 0;
  char tail = 0;
  if (std::sscanf(spec, "%u:%u:%u%c", &a, &b, &t, &tail) != 3) {
    SetError(error, std::string("TOBU_FNX_LOOP: erwartet first:end:T, bekommen \"") + spec + "\"");
    return std::nullopt;
  }
  if (t < 1 || t > kMaxIterations) {
    SetError(error, "TOBU_FNX_LOOP: T muss 1 bis " + std::to_string(kMaxIterations) + " sein");
    return std::nullopt;
  }
  if (b <= a) {
    SetError(error, "TOBU_FNX_LOOP: end muss größer als first sein");
    return std::nullopt;
  }
  p.first = a;
  p.end = b;
  p.iterations = t;
  return p;
}

/// Prüft den Plan gegen das Modell. Die PLE-Schicht liest je Token einmal die Hash-Zeilen von der Platte und teilt
/// den Forward in zwei Fenster ([0, ple), [ple, n)): der Bereich darf sie nicht enthalten und nicht über die Grenze
/// reichen.
inline bool Validate(const Plan& p, std::uint32_t num_layers, std::int32_t ple_layer, std::string* error) {
  if (!p.Active())
    return true;
  if (p.end > num_layers || p.end > 255) {  // 255: Bereich steht byteweise in der Snapshot-Kennung
    SetError(error, "TOBU_FNX_LOOP: end " + std::to_string(p.end) + " > Rumpfschichten " +
                        std::to_string(num_layers));
    return false;
  }
  if (ple_layer >= 0) {
    const auto ple = static_cast<std::uint32_t>(ple_layer);
    if (p.first <= ple && ple < p.end) {
      SetError(error, "TOBU_FNX_LOOP: der Bereich enthält die PLE-Schicht " + std::to_string(ple));
      return false;
    }
  }
  return true;
}

/// Snapshot-Kennung (8 Bytes, Kopf der Sitzungs-Snapshots): ohne Plan genau `base` (Format wie bisher), mit Plan
/// "QFNL", first, end, T, base[7]. Snapshots mit anderem (oder ohne) Plan passen dann nicht (andere Zustandszahl).
inline std::array<char, 8> SnapshotMagic(const Plan& p, const std::array<char, 8>& base) noexcept {
  if (!p.Active())
    return base;
  return {'Q', 'F', 'N', 'L', static_cast<char>(p.first), static_cast<char>(p.end),
          static_cast<char>(p.iterations), base[7]};
}

/// Umkehrung von SnapshotMagic: Plan aus der Kennung (ohne "QFNL" der inaktive Plan).
inline Plan PlanFromSnapshotMagic(const std::array<char, 8>& m) noexcept {
  Plan p;
  if (m[0] != 'Q' || m[1] != 'F' || m[2] != 'N' || m[3] != 'L')
    return p;
  p.first = static_cast<unsigned char>(m[4]);
  p.end = static_cast<unsigned char>(m[5]);
  p.iterations = static_cast<unsigned char>(m[6]);
  return p;
}

/// FNV-1a (64 Bit) für die Zustandskennung (Plan + Adapterwerte): andere Werte -> andere SSD-Snapshots.
inline std::uint64_t Fnv1a(const void* data, std::size_t bytes,
                           std::uint64_t h = 1469598103934665603ULL) noexcept {
  const auto* b = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i)
    h = (h ^ b[i]) * 1099511628211ULL;
  return h;
}

/// Adapter auf dem Host. Datei (little endian):
///   char[4] "TBLP", u32 version = 1, u32 hc_dim, u32 rank, u32 iterations (T_max), u32 first, u32 end, u32 0
///   je Wiederholung t = 1 … iterations-1: f32 decay[hc_dim], f32 a[rank][hc_dim], f32 b[hc_dim][rank]
struct Adapter {
  std::uint32_t hc_dim{0};
  std::uint32_t rank{0};
  std::uint32_t iterations{1};
  std::uint32_t first{0};
  std::uint32_t end{0};
  /// je Wiederholung t ≥ 1 (Index t-1): decay, a, b hintereinander
  std::vector<std::vector<float>> per_iteration;

  [[nodiscard]] std::size_t FloatsPerIteration() const noexcept {
    return std::size_t{hc_dim} + 2 * std::size_t{rank} * hc_dim;
  }
};

inline std::optional<Adapter> ParseAdapter(const std::vector<unsigned char>& bytes, std::string* error) {
  constexpr std::size_t kHeader = 32;
  if (bytes.size() < kHeader || std::memcmp(bytes.data(), "TBLP", 4) != 0) {
    SetError(error, "Loop-Adapter: keine TBLP-Datei");
    return std::nullopt;
  }
  std::uint32_t h[8];
  std::memcpy(h, bytes.data(), sizeof(h));
  Adapter a;
  if (h[1] != 1) {
    SetError(error, "Loop-Adapter: Version " + std::to_string(h[1]) + " unbekannt");
    return std::nullopt;
  }
  a.hc_dim = h[2];
  a.rank = h[3];
  a.iterations = h[4];
  a.first = h[5];
  a.end = h[6];
  if (a.hc_dim == 0 || a.rank > kMaxRank || a.iterations < 2 || a.iterations > kMaxIterations ||
      a.end <= a.first) {
    SetError(error, "Loop-Adapter: Kopf ungültig");
    return std::nullopt;
  }
  const std::size_t per = a.FloatsPerIteration();
  if (bytes.size() != kHeader + (a.iterations - 1) * per * sizeof(float)) {
    SetError(error, "Loop-Adapter: Größe passt nicht zum Kopf");
    return std::nullopt;
  }
  const unsigned char* at = bytes.data() + kHeader;
  for (std::uint32_t t = 1; t < a.iterations; ++t) {
    std::vector<float> v(per);
    std::memcpy(v.data(), at, per * sizeof(float));
    at += per * sizeof(float);
    a.per_iteration.push_back(std::move(v));
  }
  return a;
}

inline std::optional<Adapter> LoadAdapter(const char* path, std::string* error) {
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr) {
    SetError(error, std::string("Loop-Adapter: ") + path + " nicht lesbar");
    return std::nullopt;
  }
  std::vector<unsigned char> bytes;
  unsigned char buf[1 << 16];
  std::size_t got = 0;
  while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0)
    bytes.insert(bytes.end(), buf, buf + got);
  std::fclose(f);
  return ParseAdapter(bytes, error);
}

/// Adapter passt zu Plan und Modell (gleicher Bereich, genug Wiederholungen, gleiche Breite).
inline bool AdapterMatches(const Adapter& a, const Plan& p, std::uint32_t hc_dim, std::string* error) {
  if (a.hc_dim != hc_dim || a.first != p.first || a.end != p.end || a.iterations < p.iterations) {
    SetError(error, "Loop-Adapter passt nicht zu TOBU_FNX_LOOP (Bereich " + std::to_string(a.first) + ":" +
                        std::to_string(a.end) + ", T bis " + std::to_string(a.iterations) + ", Breite " +
                        std::to_string(a.hc_dim) + ")");
    return false;
  }
  return true;
}

}  // namespace gufo::models::flash_next_iq::loop

#endif  // TOBU_FNX_LOOP_PLAN_HPP_
