// tobu-fnx: Schriften-Sperre „no-CJK“ – Codepunkt-Klassifikator und Prüfung einzelner Token-Texte.
// Copyright (c) 2026 hakobu, Apache-2.0 (tobu). Nur Standardbibliothek: tobu/test_scripts.cpp prüft das auf dem Mac.
//
// Gesperrt wird ein Token, wenn sein Text (Model::TokenText: die rohen Bytes des Tokens, Byte-BPE schon aufgelöst)
// ein CJK-Zeichen enthält – oder eines beginnen kann:
//
//  * Vollständige Zeichen im Token: gesperrt, wenn der Codepunkt in IsCjk liegt.
//  * Unvollständige Folge am Token-Ende (Leitbyte, ggf. mit Folgebytes, Rest steht im nächsten Token): gesperrt, wenn
//    IRGENDEINE Ergänzung ein CJK-Zeichen ergibt (Bereich der möglichen Codepunkte schneidet einen CJK-Bereich).
//    Damit kann ein CJK-Zeichen auch nicht aus Byte-Stücken entstehen: jedes über Tokens verteilte Zeichen beginnt
//    mit einem Token, das auf ein Präfix dieses Zeichens endet – und das ist gesperrt. Folge: die einzelnen Leitbytes
//    E1 (Hangul-Jamo), E2 (CJK-Radikale ab U+2E80), E3–ED, EF (Vollbreite, Kompatibilitätsideogramme) und F0 (Ebenen
//    2/3) sind gesperrt; längere Präfixe ohne CJK-Ergänzung (z. B. E2 80 = U+2000–203F, F0 9F = Emoji) bleiben frei.
//    Zeichen dieser Blöcke erreicht das Modell weiter über ganze Tokens oder Zwei-Byte-Stücke (Byte-BPE hat für die
//    häufigen Leit-/Folgebyte-Paare eigene Tokens); verloren gehen höchstens seltene Zeichen, die es nur über das
//    einzelne Leitbyte gäbe – bewusst in Kauf genommen (lieber dicht als ein durchrutschendes CJK-Zeichen).
//  * Folgebytes am Token-Anfang (Rest eines Zeichens aus dem vorigen Token): ohne Bedeutung, übersprungen – das
//    Zeichen hat ein früheres Token begonnen, und dessen Präfix wurde schon geprüft (Prompts enden auf Zeichengrenzen).
//  * Ungültige Bytes (verirrte Folgebytes mitten im Token, F5–FF, abgebrochene Folge mitten im Token): kein Zeichen.
//    Überlange Kodierungen werden wie ihr Wert behandelt (kommen im Vokabular nicht vor; im Zweifel gesperrt).
#ifndef TOBU_FNX_SCRIPTS_HPP_
#define TOBU_FNX_SCRIPTS_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace tobu::scripts {

struct Range {
  char32_t lo, hi;  // einschließlich
};

// CJK-Blöcke (Unicode 15/16), aufsteigend. Nicht dabei: Yi (A000–A4CF), Yijing-Hexagramme (4DC0–4DFF), umschlossene
// Ideogramm-Ergänzung U+1F200 (Emoji-artig).
inline constexpr Range kCjk[] = {
    {0x1100, 0x11FF},    // Hangul Jamo
    {0x2E80, 0x2EFF},    // CJK-Radikale, Ergänzung
    {0x2F00, 0x2FDF},    // Kangxi-Radikale
    {0x2FF0, 0x2FFF},    // Ideographische Beschreibungszeichen
    {0x3000, 0x303F},    // CJK-Symbole und -Satzzeichen (inkl. U+3000 ideographisches Leerzeichen, 。「」)
    {0x3040, 0x309F},    // Hiragana
    {0x30A0, 0x30FF},    // Katakana
    {0x3100, 0x312F},    // Bopomofo
    {0x3130, 0x318F},    // Hangul-Kompatibilitäts-Jamo
    {0x3190, 0x319F},    // Kanbun
    {0x31A0, 0x31BF},    // Bopomofo, erweitert
    {0x31C0, 0x31EF},    // CJK-Striche
    {0x31F0, 0x31FF},    // Katakana, phonetische Erweiterungen
    {0x3200, 0x32FF},    // Umschlossene CJK-Zeichen und Monate
    {0x3300, 0x33FF},    // CJK-Kompatibilität
    {0x3400, 0x4DBF},    // CJK-Ideogramme, Erweiterung A
    {0x4E00, 0x9FFF},    // CJK-Ideogramme
    {0xA960, 0xA97F},    // Hangul Jamo, erweitert A
    {0xAC00, 0xD7AF},    // Hangul-Silben
    {0xD7B0, 0xD7FF},    // Hangul Jamo, erweitert B
    {0xF900, 0xFAFF},    // CJK-Kompatibilitätsideogramme
    {0xFE10, 0xFE1F},    // Vertikale Formen
    {0xFE30, 0xFE4F},    // CJK-Kompatibilitätsformen
    {0xFF00, 0xFFEF},    // Halbbreite und vollbreite Formen (，：（）！ Ａ ｱ …)
    {0x1AFF0, 0x1B16F},  // Kana: Erweiterung B, Ergänzung, Erweiterung A, kleine Kana
    {0x20000, 0x3FFFF},  // Ebenen 2 und 3: CJK-Erweiterungen B–I, Kompatibilitätsergänzung
};

/// Liegt der Codepunkt in einem CJK-Block (Han, Kana, Hangul, Bopomofo, CJK-Satzzeichen, Vollbreite)?
[[nodiscard]] constexpr bool IsCjk(char32_t cp) noexcept {
  for (const auto& r : kCjk)
    if (cp >= r.lo && cp <= r.hi) return true;
  return false;
}

/// Schneidet [lo, hi] einen CJK-Block?
[[nodiscard]] constexpr bool CjkIn(char32_t lo, char32_t hi) noexcept {
  for (const auto& r : kCjk)
    if (lo <= r.hi && r.lo <= hi) return true;
  return false;
}

/// Länge der UTF-8-Folge nach ihrem Leitbyte; 0 für Folgebytes (80–BF) und ungültige Leitbytes (C0, C1, F5–FF).
[[nodiscard]] constexpr int SequenceLength(std::uint8_t lead) noexcept {
  if (lead < 0x80) return 1;
  if (lead < 0xC2) return 0;
  if (lead < 0xE0) return 2;
  if (lead < 0xF0) return 3;
  if (lead < 0xF5) return 4;
  return 0;
}

[[nodiscard]] constexpr bool IsContinuation(std::uint8_t b) noexcept { return (b & 0xC0) == 0x80; }

/// Ein Präfix (Leitbyte + 0..len-2 Folgebytes) einer len-Byte-Folge: kann es zu einem CJK-Zeichen ergänzt werden?
/// Die fehlenden Folgebytes laufen über 80..BF; der Bereich der möglichen Codepunkte wird gegen kCjk geprüft.
[[nodiscard]] constexpr bool CjkCompletionPossible(const std::uint8_t* p, int have, int len) noexcept {
  const char32_t lead_bits = len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07;
  char32_t v = p[0] & lead_bits;
  for (int i = 1; i < have; ++i) v = (v << 6) | (p[i] & 0x3F);
  const int missing = len - have;
  const char32_t lo = v << (6 * missing);
  const char32_t hi = lo | ((char32_t{1} << (6 * missing)) - 1);
  return CjkIn(lo, hi);
}

/// Enthält der Token-Text ein CJK-Zeichen oder endet er auf ein Präfix, das eines beginnen kann? (Regeln: Kopf.)
[[nodiscard]] inline bool TokenHasCjk(std::string_view text) noexcept {
  const auto* b = reinterpret_cast<const std::uint8_t*>(text.data());
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n && IsContinuation(b[i])) ++i;  // Rest eines Zeichens aus dem vorigen Token
  while (i < n) {
    const int len = SequenceLength(b[i]);
    if (len <= 1) {  // ASCII oder ungültiges Byte
      ++i;
      continue;
    }
    int have = 1;
    while (have < len && i + have < n && IsContinuation(b[i + have])) ++have;
    if (have == len) {
      char32_t cp = b[i] & (len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07);
      for (int k = 1; k < len; ++k) cp = (cp << 6) | (b[i + k] & 0x3F);
      if (IsCjk(cp)) return true;
      i += static_cast<std::size_t>(len);
      continue;
    }
    if (i + have == n) return CjkCompletionPossible(b + i, have, len);  // am Token-Ende abgeschnitten
    ++i;  // abgebrochene Folge mitten im Token: kein Zeichen
  }
  return false;
}

/// Sperrmaske über das Vokabular: mask[id] = 1, wenn TokenHasCjk(text(id)). `count` = Zahl der gesperrten Tokens.
template<class TextOf>
[[nodiscard]] std::vector<std::uint8_t> CjkMask(std::size_t vocab, TextOf&& text_of, std::size_t* count = nullptr) {
  std::vector<std::uint8_t> mask(vocab, 0);
  std::size_t c = 0;
  for (std::size_t id = 0; id < vocab; ++id) {
    if (TokenHasCjk(text_of(id))) {
      mask[id] = 1;
      ++c;
    }
  }
  if (count != nullptr) *count = c;
  return mask;
}

}  // namespace tobu::scripts

#endif  // TOBU_FNX_SCRIPTS_HPP_
