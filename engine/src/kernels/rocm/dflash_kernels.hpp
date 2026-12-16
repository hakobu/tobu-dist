// tobu (TOB-71): Kernel des DFlash2-Entwurfsmodells. Copyright (c) 2026 hakobu, Apache-2.0.
// Nur Entwürfe und reines Lesen des Trunk-Residuums; kein Trunk-Kernel ist betroffen.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "dflash_select.hpp"

namespace gufo::models::flash_next_iq::rocm::dflash_kernels {

/// Teil-Listen je Zeile der Kandidaten-Auswahl (Lanes) und Einträge je Liste.
inline constexpr std::uint32_t kTopLanes = 128;
inline constexpr std::uint32_t kTopPartLanes = 2048;
inline constexpr std::uint32_t kTopK = 16;
/// Höchstens so viele Abfrage-Köpfe teilen sich einen KV-Kopf (Scores/Attend bewerten sie in einem Thread; Flash-Next nutzt 24/2 = 12).
inline constexpr std::uint32_t kMaxGroup = 16;
/// Spuren je Zeile beim softmax (Maximum und Summe in Teilstücken, siehe dflash.hip.cpp).
inline constexpr std::uint32_t kSoftLanes = 64;
/// Split-K-Teile je (Zeile, KV-Kopf, d) in AttendPart -> AttendReduce (vermeidet L0V-Thrashing bei window=2048).
inline constexpr std::uint32_t kAttendSplits = 16;

/// Zeilen-Pitch für k_ring: bei Vielfachen von 2048 (4096 B) um 32 Halbs (64 B) polstern,
/// damit d=0..127 in ScoreRingKernel auf RDNA 3.5 nicht auf dasselbe L0V-Cache-Set fallen.
[[nodiscard]] constexpr std::uint32_t KeyRingPitch(std::uint32_t window) noexcept {
  return (window != 0 && (window % 2048u) == 0) ? (window + 32u) : window;
}

[[nodiscard]] constexpr std::size_t AttendPartsFloats(std::uint32_t rows, std::uint32_t heads,
                                                      std::uint32_t dim) noexcept {
  return std::size_t{rows} * heads * (2 * kSoftLanes + std::size_t{kAttendSplits} * dim);
}

/// Sichtbares Fenster im Ring: Positionen [lo, end), Ring mit `window` Plätzen.
struct Window {
  std::uint32_t lo, end, window;
};

/// Geräte-Steuerblock für Graphen-Aufzeichnung in Dflash::Draft.
struct DraftControl {
  std::uint32_t lo, end, slots;
};

/// out[t][i] = Mittel der `streams` Residuen res[t][s][i].
void MeanStreams(const float* res, float* out, std::uint32_t rows, std::uint32_t streams, std::uint32_t hidden,
                 hipStream_t stream);
/// Kopiert je Tap die ersten `rows` Zeilen aus taps[Tap][tap_stride][hidden] nach hold[Tap][hold_stride][hidden]
/// ab Zeile `at`.
void HoldTaps(const float* taps, float* hold, std::uint32_t tap_stride, std::uint32_t hold_stride, std::uint32_t at,
              std::uint32_t count, std::uint32_t rows, std::uint32_t hidden, hipStream_t stream);
/// acc += x
void AddInto(float* acc, const float* x, std::uint32_t count, hipStream_t stream);
/// Gruppierte, vom Token gesteuerte Faltung (Kern 2, kausal im Block); side 0 = Eingang, 1 = Ausgang.
/// dyn[t][2][2][gruppen], base[2][2][hidden].
void Conv(const float* x, const float* dyn, const float* base, float* out, std::uint32_t side, std::uint32_t rows,
          std::uint32_t hidden, std::uint32_t group, hipStream_t stream);
/// Drehung am Platz, NeoX-Paare (i, i + dim/2), Zeile t an Position pos0 + t.
void Rope(float* x, const float* inv_freq, std::uint32_t pos0, std::uint32_t rows, std::uint32_t heads,
          std::uint32_t dim, hipStream_t stream);
void RopeCtrl(float* x, const float* inv_freq, const DraftControl* ctrl, std::uint32_t rows, std::uint32_t heads,
              std::uint32_t dim, hipStream_t stream);
/// Schlüssel/Werte der Zeilen (Position pos0 + t) in den Ring schreiben; `dim` = KV-Köpfe * Kopfbreite.
/// k_ring-Lage [kv * Kopfbreite + d][Platz], v_ring-Lage [Platz][kv * Kopfbreite + d], Platz = Position % window.
void StoreKv(const float* k, const float* v, __half* k_ring, __half* v_ring, std::uint32_t pos0, std::uint32_t rows,
             std::uint32_t dim, std::uint32_t window, hipStream_t stream);
/// score[row][head][key]: key < slots im Ring (ungültig: -1e30), danach die `rows` Schlüssel des Blocks
/// (bei `causal`: Block-Schlüssel key > row sind -1e30).
void Scores(const float* q, const __half* k_ring, const float* k_block, float* score, Window w, std::uint32_t slots,
            std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim, hipStream_t stream,
            bool causal = false);
void ScoresCtrl(const float* q, const __half* k_ring, const float* k_block, float* score, const DraftControl* ctrl,
                std::uint32_t window, std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t dim, hipStream_t stream, bool causal = false);
/// out[row][head][dim] = softmax(score) * v. `score` wird dabei überschrieben (ein softmax je Zeile und Kopf);
/// `parts`: Arbeitsspeicher, AttendPartsFloats(rows, heads, dim) Werte.
void Attend(float* score, float* parts, const __half* v_ring, const float* v_block, float* out, std::uint32_t slots,
            std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t dim, std::uint32_t window,
            hipStream_t stream);
void AttendCtrl(float* score, float* parts, const __half* v_ring, const float* v_block, float* out,
                const DraftControl* ctrl, std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t dim, std::uint32_t window, hipStream_t stream);
/// Je Zeile kTopLanes Listen mit den kTopK größten Logits (`scratch`: rows * kTopPartLanes * kTopK Einträge).
void TopK(const float* logits, dflash::Candidate* scratch, dflash::Candidate* out, std::uint32_t rows,
          std::uint32_t vocab, hipStream_t stream);

}  // namespace gufo::models::flash_next_iq::rocm::dflash_kernels
