// tobu (TOB-71): Test der DFlash2-Auswahl und der Entwurfs-Kernel ohne GPU und ohne Modell. Die Kernel haben keine
// Barrieren und laufen hier über tests/cpu_shim Thread für Thread; verglichen wird mit einfachem, eigenem Code.
//
//   cd editions/qwen38-flash-next-gfx1151/engine && clang++ -std=c++20 -O1 -Wall -Itests/cpu_shim -Isrc -Igufo/include \
//     -Igufo -I. tests/dflash_cpu_test.cpp -o /tmp/dflash_cpu_test && /tmp/dflash_cpu_test
#include <cstdio>
#include <random>
#include <vector>

#include "dflash_auto.hpp"
#include "qwen/draft_vocab/draft_vocab.hpp"
#include "kernels/rocm/dflash.hip.cpp"

namespace dk = gufo::models::flash_next_iq::rocm::dflash_kernels;
namespace ds = gufo::models::flash_next_iq::dflash;

namespace {
int fails = 0;
void check(bool ok, const char* name) {
  std::printf("%s %s\n", ok ? "ok    " : "FEHLER", name);
  fails += !ok;
}
std::mt19937 rng(71);
std::vector<float> rnd(std::size_t n) {
  std::normal_distribution<float> d(0.0F, 1.0F);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}
bool near(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(std::fabs(a[i] - b[i]) <= 1e-4F * (1.0F + std::fabs(b[i])))) return false;
  return true;
}
using Fn = std::vector<float>;

/// Aufmerksamkeit über Ring + Block gegen die einfache Rechnung über alle Positionen (bidirektional oder kausal).
void attention(std::uint32_t lo, std::uint32_t end, const char* name, std::uint32_t W = 16, bool causal = false,
               bool ctrl_path = false, std::uint32_t H = 4, std::uint32_t KV = 2, std::uint32_t D = 6) {
  constexpr std::uint32_t B = 8;
  const auto keys = rnd(std::size_t{end} * KV * D), vals = rnd(std::size_t{end} * KV * D);
  std::vector<__half> kr(dk::KeyRingPitch(W) * KV * D, {99.0F}), vr(W * KV * D, {99.0F});
  for (std::uint32_t p = lo; p < end; p += 5)   // in Stücken, wie Commit
    dk::StoreKv(&keys[p * KV * D], &vals[p * KV * D], kr.data(), vr.data(), p, std::min(5U, end - p), KV * D, W, nullptr);
  const auto q = rnd(B * H * D), kb = rnd(B * KV * D), vb = rnd(B * KV * D);
  const std::uint32_t slots = std::min(end, W);
  Fn score(B * H * (slots + B)), out(B * H * D), want(B * H * D);
  Fn parts(dk::AttendPartsFloats(B, H, D));
  if (ctrl_path) {
    const dk::DraftControl ctrl{lo, end, slots};
    dk::ScoresCtrl(q.data(), kr.data(), kb.data(), score.data(), &ctrl, W, B, H, KV, D, nullptr, causal);
    dk::AttendCtrl(score.data(), parts.data(), vr.data(), vb.data(), out.data(), &ctrl, B, H, KV, D, W, nullptr);
  } else {
    dk::Scores(q.data(), kr.data(), kb.data(), score.data(), {lo, end, W}, slots, B, H, KV, D, nullptr, causal);
    dk::Attend(score.data(), parts.data(), vr.data(), vb.data(), out.data(), slots, B, H, KV, D, W, nullptr);
  }
  for (std::uint32_t r = 0; r < B; ++r)
    for (std::uint32_t h = 0; h < H; ++h) {
      const std::uint32_t kv = h / (H / KV);
      std::vector<double> sc;
      std::vector<const float*> v;
      const auto add = [&](const float* k, const float* val) {
        double s = 0;
        for (std::uint32_t d = 0; d < D; ++d) s += double(q[(r * H + h) * D + d]) * k[d];
        sc.push_back(s / std::sqrt(double(D)));
        v.push_back(val);
      };
      for (std::uint32_t p = lo; p < end; ++p)
        if (end + r - p < W) add(&keys[(p * KV + kv) * D], &vals[(p * KV + kv) * D]);
      for (std::uint32_t p = 0; p < B; ++p)
        if (!causal || p <= r) add(&kb[(p * KV + kv) * D], &vb[(p * KV + kv) * D]);
      double sum = 0;
      for (const double s : sc) sum += std::exp(s);
      for (std::uint32_t d = 0; d < D; ++d) {
        double acc = 0;
        for (std::size_t i = 0; i < sc.size(); ++i) acc += std::exp(sc[i]) / sum * v[i][d];
        want[(r * H + h) * D + d] = static_cast<float>(acc);
      }
    }
  check(near(out, want), name);
}
}  // namespace

int main() {
  // Auswahl: Teil-Listen, Pfad, Abschnitt
  const std::vector<ds::Candidate> parts{{1, 9}, {3, 4}, {NAN, 5}, {3, 2}, {-1e30F, -1}, {2, 7}};
  const auto top = ds::MergeTopK(parts, 3);
  check(top.size() == 3 && top[0].id == 2 && top[1].id == 4 && top[2].id == 7, "Kandidaten: Reihenfolge, Gleichstand, NaN, leer");
  const std::vector<float> prev{1, 0}, gate{2, 5};
  const auto pick = ds::SelectStep(top, prev, gate, [](std::int32_t id, std::span<float> row) {
    row[0] = id == 7 ? 1.0F : 0.0F;
    row[1] = 100.0F;
  });  // 7: 2 + 1*2*1 = 4 schlägt 3 und 3
  check(pick.token == 7 && std::fabs(pick.confidence - 1.0F / (1.0F + 2.0F * std::exp(-1.0F))) < 1e-6F,
        "Pfadschritt: Nachbar-Bewertung und Vertrauen");
  {  // G6: SelectScratch wiederverwendete Puffer (keine Reallokation bei wiederholten Aufrufen)
    ds::SelectScratch sc;
    const auto read_row = [](std::int32_t id, std::span<float> row) {
      row[0] = id == 7 ? 1.0F : 0.0F;
      row[1] = 100.0F;
    };
    const auto p1 = ds::SelectStep(top, prev, gate, read_row, sc);
    const float* row_ptr = sc.row.data();
    const float* score_ptr = sc.score.data();
    const auto p2 = ds::SelectStep(top, prev, gate, read_row, sc);
    check(p1.token == pick.token && std::fabs(p1.confidence - pick.confidence) < 1e-6F &&
              p2.token == pick.token && sc.row.data() == row_ptr && sc.score.data() == score_ptr,
          "SelectScratch: gleiche Bewertung ohne Reallokation");
  }
  check(ds::SelectStep({}, prev, gate, [](std::int32_t, std::span<float>) {}).token == -1, "Pfadschritt ohne Kandidaten");
  const auto cut = [](std::vector<float> c) {
    std::vector<ds::Pick> p;
    for (const float x : c) p.push_back({1, x});
    return ds::ConfidencePrefix(p, 0.7F);
  };
  check(cut({0.9F, 0.9F, 0.8F, 1.0F}) == 2 && cut({0.1F, 1.0F}) == 1 && cut({1, 1, 1}) == 3 && cut({}) == 0,
        "Vertrauens-Abschnitt (mindestens eins)");
  {  // DraftVocab::Seed: seltene Tokens vorab aufnehmen ohne Miss-Fenster zu stören
    gufo::speculative_iq::DraftVocab dv(4);
    const auto common = [](std::int32_t id) { return id < 100; };
    std::vector<std::int32_t> added;
    const std::vector<std::int32_t> prompt{1, 2, 3, 4};
    dv.CatchUp(prompt, common, &added);
    const std::vector<std::int32_t> seed{50, 200, 201, 200, 202};
    dv.Seed(seed, common, &added);
    check(added.size() == 3 && dv.rare().size() == 3 && dv.scanned() == 4 && dv.Fits(201, common),
          "DraftVocab::Seed: nimmt seltene Tokens ohne Miss/Duplicate auf");
  }

  // Kandidaten-Kernel gegen volle Sortierung (inkl. Gleichstände, NaN, -Inf, kleines Vokabular)
  {
    constexpr std::uint32_t V = 5003, R = 2;
    auto logits = rnd(V * R);
    logits[17] = 50.0F; logits[3000] = 50.0F; logits[100] = NAN; logits[200] = -INFINITY;
    std::vector<ds::Candidate> scratch(R * dk::kTopPartLanes * dk::kTopK);
    std::vector<ds::Candidate> out(R * dk::kTopLanes * dk::kTopK);
    dk::TopK(logits.data(), scratch.data(), out.data(), R, V, nullptr);
    bool ok = true;
    for (std::uint32_t r = 0; r < R; ++r) {
      std::vector<ds::Candidate> all;
      for (std::uint32_t t = 0; t < V; ++t) all.push_back({logits[r * V + t], static_cast<std::int32_t>(t)});
      const auto want = ds::MergeTopK(all, 16);
      const std::size_t n = dk::kTopLanes * dk::kTopK;
      const auto got = ds::MergeTopK({out.data() + r * n, n}, 16);
      for (std::size_t i = 0; i < 16; ++i) ok = ok && got[i].id == want[i].id;
    }
    check(ok, "TopK-Kernel = volle Sortierung (inkl. Gleichstände & NaN)");
    // Kleines Vokabular (< kTopK)
    std::vector<float> small_l{1.0F, 3.0F, 3.0F, 2.0F, -1.0F, 0.5F, NAN, 4.0F, 2.0F, -INFINITY};
    std::vector<ds::Candidate> s_scr(dk::kTopPartLanes * dk::kTopK), s_out(dk::kTopLanes * dk::kTopK);
    dk::TopK(small_l.data(), s_scr.data(), s_out.data(), 1, static_cast<std::uint32_t>(small_l.size()), nullptr);
    const auto s_got = ds::MergeTopK(s_out, 16);
    check(s_got.size() == 8 && s_got[0].id == 7 && s_got[1].id == 1 && s_got[2].id == 2 && s_got[3].id == 3 && s_got[4].id == 8,
          "TopK-Kernel: kleines Vokabular + Gleichstände + NaN/-Inf");
  }
  {  // Mittel der HC-Ströme
    const auto res = rnd(3 * 4 * 10);
    Fn out(30), want(30);
    dk::MeanStreams(res.data(), out.data(), 3, 4, 10, nullptr);
    for (int t = 0; t < 3; ++t)
      for (int i = 0; i < 10; ++i)
        want[t * 10 + i] = (res[t * 40 + i] + res[t * 40 + 10 + i] + res[t * 40 + 20 + i] + res[t * 40 + 30 + i]) / 4;
    check(near(out, want), "Mittel der Ströme");
  }
  {  // Vormerken: je Tap die ersten Zeilen an die richtige Stelle, der Rest bleibt
    constexpr std::uint32_t TAPS = 3, TS = 7, HS = 5, HID = 4;
    const auto taps = rnd(TAPS * TS * HID);
    Fn hold(TAPS * HS * HID, 9.0F), want(TAPS * HS * HID, 9.0F);
    dk::HoldTaps(taps.data(), hold.data(), TS, HS, 2, TAPS, 3, HID, nullptr);
    for (std::uint32_t t = 0; t < TAPS; ++t)
      for (std::uint32_t r = 0; r < 3; ++r)
        for (std::uint32_t i = 0; i < HID; ++i)
          want[(t * HS + 2 + r) * HID + i] = taps[(t * TS + r) * HID + i];
    check(near(hold, want), "Tap-Zeilen vormerken");
  }
  {  // gruppierte Faltung, beide Seiten; erste Zeile ohne Vorgänger
    constexpr std::uint32_t T = 8, HID = 12, G = 4, N = HID / G;
    const auto x = rnd(T * HID), dyn = rnd(T * 4 * N), base = rnd(2 * 2 * HID);
    bool ok = true;
    for (std::uint32_t side = 0; side < 2; ++side) {
      Fn out(T * HID), want(T * HID);
      dk::Conv(x.data(), dyn.data(), base.data(), out.data(), side, T, HID, G, nullptr);
      for (std::uint32_t t = 0; t < T; ++t)
        for (std::uint32_t tap = 0; tap < 2 && tap <= t; ++tap)
          for (std::uint32_t i = 0; i < HID; ++i)
            want[t * HID + i] += x[(t - tap) * HID + i] *
                                 (base[(side * 2 + tap) * HID + i] + dyn[(t * 4 + side * 2 + tap) * N + i / G]);
      ok = ok && near(out, want);
    }
    check(ok, "gruppierte Faltung");
  }
  {  // Drehung: NeoX-Paare, Länge bleibt, Position zählt je Zeile
    constexpr std::uint32_t T = 3, H = 2, D = 4;
    const auto in = rnd(T * H * D);
    auto x = in;
    const std::vector<float> f{1.0F, 0.01F};
    Fn want(in.size());
    dk::Rope(x.data(), f.data(), 41, T, H, D, nullptr);
    for (std::uint32_t t = 0; t < T; ++t)
      for (std::uint32_t h = 0; h < H; ++h)
        for (std::uint32_t i = 0; i < 2; ++i) {
          const float a = (41.0F + t) * f[i], p = in[(t * H + h) * D + i], q = in[(t * H + h) * D + 2 + i];
          want[(t * H + h) * D + i] = p * std::cos(a) - q * std::sin(a);
          want[(t * H + h) * D + 2 + i] = q * std::cos(a) + p * std::sin(a);
        }
    check(near(x, want), "Drehung");
  }
  {  // Wahl der Quelle: DFlash2 zuerst, bei kurzen Ketten sofort MTP, sonst Vergleich; die andere seltener nachmessen
    using A = ds::AutoSource;
    using S = A::Source;
    // Läuft `rounds` Runden mit festen Werten (Tokens je Runde, ms je Runde) und zählt die MTP-Runden.
    const auto run = [](double d_tok, double d_ms, double m_tok, double m_ms, int rounds, S* last) {
      A a;
      int mtp = 0;
      for (int i = 0; i < rounds; ++i) {
        const S s = a.source();
        mtp += s == S::kMtp;
        // Tokens je Runde wechseln um den Mittelwert, wie echte Ketten
        const double tok = (s == S::kDflash ? d_tok : m_tok) + (i % 2 == 0 ? 0.5 : -0.5);
        a.Observe(s == S::kDflash ? S::kMtp : S::kDflash, 99, 1.0);  // fremde Runden zählen nicht
        a.Observe(s, static_cast<std::uint32_t>(tok + 0.5), s == S::kDflash ? d_ms : m_ms);
      }
      *last = a.source();
      return mtp;
    };
    S last{};
    const int total = 600;
    const int code = run(5.5, 65, 4.8, 63, total, &last);  // Code: DFlash2 +11 %
    check(last == S::kDflash && code <= 5 * static_cast<int>(A::kTrial), "Quelle: lange Ketten -> DFlash2, MTP nur Stichproben");
    const int prose = run(1.8, 47, 2.1, 48, total, &last);  // Prosa: kurze Ketten
    check(last == S::kMtp && total - prose <= 4 * static_cast<int>(A::kEarly), "Quelle: kurze Ketten -> MTP nach 4 Runden, seltene Stichproben");
    const int tie = run(5.0, 70, 5.4, 69, total, &last);  // lange Ketten, MTP trotzdem schneller
    check(last == S::kMtp && total - tie <= 6 * static_cast<int>(A::kTrial), "Quelle: MTP schneller -> MTP");
    A a;
    check(a.source() == S::kDflash, "Quelle: jede Anfrage beginnt mit DFlash2");
    for (std::uint32_t i = 0; i < A::kTrial; ++i) a.Observe(S::kDflash, 6, 65.0);
    check(a.source() == S::kMtp, "Quelle: nach einem guten ersten Stück wird MTP gemessen");
    a.Reset();
    check(a.source() == S::kDflash, "Quelle: Reset");
    a.Reset(true);
    check(a.source() == S::kMtp, "Quelle: Reset(mtp_first) beginnt mit MTP");
    for (std::uint32_t i = 0; i < A::kTrial; ++i) a.Observe(S::kMtp, 2, 40.0);
    check(a.source() == S::kDflash, "Quelle: mtp_first misst danach DFlash2 zum Vergleich");
  }
  {  // AdaptiveWidth (B4/B8): downshift on sustained low acceptance, upshift on full B4 accept or EMA recovery
    ds::AdaptiveWidth aw;
    aw.Reset(true);
    check(!aw.narrow() && aw.MaxVerifyDrafts(7) == 7, "AdaptiveWidth: startet in B8 (7 Entwuerfe)");
    // 3 low rounds (< warmup 4) stay in B8
    for (int i = 0; i < 3; ++i) aw.Observe(7, 1);
    check(!aw.narrow(), "AdaptiveWidth: bleibt vor Warmup in B8");
    // Sustained low acceptance (EMA < 1.8 and streak >= 2 after warmup) -> downshift to B4
    for (int i = 0; i < 4; ++i) aw.Observe(7, 0);
    check(aw.narrow() && aw.MaxVerifyDrafts(7) == 3 && aw.MaxVerifyDrafts(2) == 2,
          "AdaptiveWidth: schaltet bei niedriger Akzeptanz auf B4 (3 Entwuerfe)");
    // Full B4 accept (3/3) -> immediate upshift back to B8
    aw.Observe(3, 3);
    check(!aw.narrow() && aw.MaxVerifyDrafts(7) == 7, "AdaptiveWidth: schaltet bei vollem B4-Treffer zurueck auf B8");
    aw.Reset(false);
    for (int i = 0; i < 10; ++i) aw.Observe(7, 0);
    check(!aw.narrow() && aw.MaxVerifyDrafts(7) == 7, "AdaptiveWidth: deaktiviert bleibt immer B8");
  }
  {  // PassCarryBuffer: Arm + hit + chained leftover + invalidation on mismatch/pos change
    ds::PassCarryBuffer cb;
    const std::vector<std::int32_t> leftover{100, 101, 102, 103};
    cb.Arm(42, leftover);
    std::vector<std::int32_t> rem;
    auto hit = cb.TryConsume(42, 100, 3, &rem);
    check(hit == std::vector<std::int32_t>({101, 102, 103}) && rem.empty() && !cb.active(),
          "PassCarry: Treffer liefert Rest-Entwuerfe und leert Puffer");
    // Partial consume (max_drafts=1) emits remaining tail [102, 103] for FinishDecode re-arm
    cb.Arm(42, leftover);
    hit = cb.TryConsume(42, 100, 1, &rem);
    check(hit == std::vector<std::int32_t>({101}) && rem == std::vector<std::int32_t>({102, 103}) && !cb.active(),
          "PassCarry: Teilverbrauch liefert restliches Tail nur fuer FinishDecode");
    // Anchor mismatch clears buffer and returns empty
    cb.Arm(42, leftover);
    hit = cb.TryConsume(42, 999, 3, &rem);
    check(hit.empty() && !cb.active(), "PassCarry: Anker-Mismatch verwirft Puffer");
    // Position mismatch clears buffer and returns empty
    cb.Arm(42, leftover);
    hit = cb.TryConsume(43, 100, 3, &rem);
    check(hit.empty() && !cb.active(), "PassCarry: Positions-Mismatch verwirft Puffer");

    // End-to-end anchor-position trace matching StartDecode/FinishDecode:
    // base=100, anchor=A (pos 100), Draft(7) -> chain=[d0..d6] at pos 101..107.
    // Cycle 1 narrows to take=3 -> verifies [A, d0, d1, d2] (pos 100..103, keep=4).
    // Next bonus anchor is sampled at pos 104 (= base + 1 + take), so leftover must start at chain[take]=d3 (NOT chain[take-1]=d2).
    const std::vector<std::int32_t> draft_chain{201, 202, 203, 204, 205, 206, 207};
    constexpr std::size_t take1 = 3;
    const std::uint32_t next_pos1 = 100 + 1 + static_cast<std::uint32_t>(take1);  // 104
    const std::vector<std::int32_t> leftover1(draft_chain.begin() + take1, draft_chain.end());  // [204, 205, 206, 207]
    // Wrong anchor (chain[take1-1] == 203, already committed at pos 103) must NOT match at pos 104
    cb.Arm(next_pos1, leftover1);
    hit = cb.TryConsume(next_pos1, draft_chain[take1 - 1], 2, &rem);
    check(hit.empty() && rem.empty() && !cb.active(),
          "PassCarry-Anker: chain[take-1] (bereits committet) wird an pos+1+take abgewiesen");
    // Exact bonus anchor (chain[take1] == 204 at pos 104) matches, yields [205] (take2=1 -> pos 105),
    // and emits rem=[206, 207] for next_pos2 = 104 + 1 + 1 = 106 (anchor=206 at pos 106, NOT 205 at pos 105).
    cb.Arm(next_pos1, leftover1);
    hit = cb.TryConsume(next_pos1, draft_chain[take1], 1, &rem);
    check(hit == std::vector<std::int32_t>({205}) && rem == std::vector<std::int32_t>({206, 207}),
          "PassCarry-Anker: chain[take] trifft pos+1+take und reicht tokens_[1+take..] weiter");
    const std::uint32_t next_pos2 = next_pos1 + 1 + 1;  // 106
    cb.Arm(next_pos2, rem);
    // Passing last accepted draft (205 at pos 105) must NOT match at pos 106
    hit = cb.TryConsume(next_pos2, 205, 2, &rem);
    check(hit.empty() && !cb.active(),
          "PassCarry-Anker: letzter akzeptierter Draft (tokens_[take]) wird im Folgezyklus abgewiesen");
    // Passing bonus anchor (206 at pos 106) matches and yields final draft [207] (pos 107)
    cb.Arm(next_pos2, std::vector<std::int32_t>({206, 207}));
    hit = cb.TryConsume(next_pos2, 206, 2, &rem);
    check(hit == std::vector<std::int32_t>({207}) && rem.empty() && !cb.active(),
          "PassCarry-Anker: verketteter Bonus-Anker (tokens_[1+take]) liefert Folge-Drafts exakt");
  }
  {  // AutoSource Plain-Floor Back-Off: pathologisch geringe Akzeptanz -> Plain-AR wenn schneller; gesunde Prosa nie
    using A = ds::AutoSource;
    using S = A::Source;
    A a;
    a.Reset(false, true);
    // Healthy prose (2.1 tok/round): plain_floor active, must NEVER switch to kPlain
    int plain_healthy = 0;
    for (int i = 0; i < 200; ++i) {
      const S s = a.source();
      if (s == S::kPlain) ++plain_healthy;
      a.Observe(s, s == S::kDflash ? 2 : 2, s == S::kDflash ? 48.0 : 45.0);
    }
    check(plain_healthy == 0 && a.source() == S::kMtp, "Plain-Floor: gesunde Prosa (2 tok/Runde) wechselt nie auf Plain");
    // Pathological entropy (1.05 tok/round in 52ms vs plain 1.0 tok in 32ms -> plain is +54% faster!)
    a.Reset(false, true);
    int plain_rounds = 0;
    for (int i = 0; i < 300; ++i) {
      const S s = a.source();
      if (s == S::kPlain) {
        ++plain_rounds;
        a.Observe(S::kPlain, 1, 32.0);
      } else {
        a.Observe(s, (i % 10 == 0) ? 2 : 1, 52.0);
      }
    }
    check(plain_rounds >= 200 && a.source() == S::kPlain,
          "Plain-Floor: pathologisch geringe Akzeptanz wechselt auf schnelleres Plain-AR");
  }
  {  // ResolvedDraftVocabPrefix: Standard 98304, konfigurierbar (32768/49152/0=aus), 256-ausgerichtet
    unsetenv("TOBU_FNX_DRAFT_VOCAB_PREFIX");
    check(gufo::speculative_iq::ResolvedDraftVocabPrefix(248320) == 98304, "DraftVocabPrefix: Standard 98304");
    setenv("TOBU_FNX_DRAFT_VOCAB_PREFIX", "32768", 1);
    check(gufo::speculative_iq::ResolvedDraftVocabPrefix(248320) == 32768, "DraftVocabPrefix: 32768");
    setenv("TOBU_FNX_DRAFT_VOCAB_PREFIX", "49200", 1);
    check(gufo::speculative_iq::ResolvedDraftVocabPrefix(248320) == 49152, "DraftVocabPrefix: auf 256 abgerundet");
    setenv("TOBU_FNX_DRAFT_VOCAB_PREFIX", "0", 1);
    check(gufo::speculative_iq::ResolvedDraftVocabPrefix(248320) == 0, "DraftVocabPrefix: 0 schaltet ab");
    unsetenv("TOBU_FNX_DRAFT_VOCAB_PREFIX");
  }
  {  // Wer darf entwerfen: alle 16 Fälle; mit Grammatik nie, außer zum Messen freigegeben
    bool ok = true;
    for (int i = 0; i < 16; ++i) {
      const bool batched = i & 1, greedy = i & 2, grammar = i & 4, allowed = i & 8;
      const bool want = batched || !greedy ? false : !grammar ? true : allowed;
      ok = ok && ds::RequestEligible(batched, greedy, grammar, allowed) == want;
    }
    check(ok, "Anfrage: nur greedy, allein und ohne Grammatik");
    static_assert(!ds::RequestEligible(false, true, true, false));
    static_assert(ds::RequestEligible(false, true, false, false));
  }
  attention(0, 5, "Aufmerksamkeit: Fenster nicht voll");
  attention(0, 16, "Aufmerksamkeit: Fenster genau voll");
  attention(21, 37, "Aufmerksamkeit: Ring umgelaufen");
  attention(30, 37, "Aufmerksamkeit: Lücke vor lo, alte Plätze unsichtbar");
  attention(100, 450, "Aufmerksamkeit: mehr Schlüssel als softmax-Spuren, Ring umgelaufen", 300);
  attention(0, 5, "Aufmerksamkeit kausal: Fenster nicht voll", 16, true);
  attention(0, 16, "Aufmerksamkeit kausal: Fenster genau voll", 16, true);
  attention(21, 37, "Aufmerksamkeit kausal: Ring umgelaufen", 16, true);
  attention(30, 37, "Aufmerksamkeit kausal: Lücke vor lo", 16, true);
  attention(100, 450, "Aufmerksamkeit kausal: >softmax-Spuren, Ring umgelaufen", 300, true);
  attention(0, 0, "Aufmerksamkeit Ctrl: slots=0 (nur Block)", 16, true, true, 16, 2, 8);
  attention(0, 5, "Aufmerksamkeit Ctrl: slots=5 < kAttendSplits, G=8", 16, true, true, 16, 2, 8);
  attention(0, 17, "Aufmerksamkeit Ctrl: slots=17 > kAttendSplits, G=8", 32, true, true, 16, 2, 8);
  attention(100, 450, "Aufmerksamkeit Ctrl: Ring umgelaufen, G=8, kausal", 300, true, true, 16, 2, 8);
  attention(2040, 2060, "Aufmerksamkeit Ctrl: W=2048 gepaddeter KeyRingPitch=2080", 2048, true, true, 16, 2, 8);
  std::printf(fails ? "%d Fehler\n" : "alles gut\n", fails);
  return fails != 0;
}
