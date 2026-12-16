// tobu (TOB-88): Test des Loop-Plans (Schichtfolge, Zustandsindizes, T = 1 = heute), des Adapter-Formats und der
// Adapter-Kernel ohne GPU und ohne Modell. Die Kernel laufen über tests/cpu_shim Thread für Thread.
//
//   cd editions/qwen38-flash-next-gfx1151/engine && clang++ -std=c++20 -O1 -Wall -Itests/cpu_shim -Isrc \
//     tests/loop_cpu_test.cpp -o /tmp/loop_cpu_test && /tmp/loop_cpu_test
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "kernels/rocm/loop.hip.cpp"
#include "loop_plan.hpp"

namespace lp = gufo::models::flash_next_iq::loop;
namespace lk = gufo::models::flash_next_iq::rocm::loop_kernels;

namespace {
int fails = 0;
void check(bool ok, const char* name) {
  std::printf("%s %s\n", ok ? "ok    " : "FEHLER", name);
  fails += !ok;
}

// Erwartete Folge, geschrieben ohne Plan-Logik.
std::vector<lp::Step> Expected(const lp::Plan& p, std::uint32_t lo, std::uint32_t hi) {
  std::vector<lp::Step> v;
  for (std::uint32_t il = lo; il < hi; ++il) {
    if (p.Active() && p.first >= lo && p.end <= hi && il == p.first) {
      for (std::uint32_t t = 0; t < p.iterations; ++t)
        for (std::uint32_t k = p.first; k < p.end; ++k)
          v.push_back({k, t});
      il = p.end - 1;
      continue;
    }
    v.push_back({il, 0});
  }
  return v;
}

bool SameSchedule(const lp::Plan& p, std::uint32_t lo, std::uint32_t hi) {
  const auto e = Expected(p, lo, hi);
  if (p.Steps(lo, hi) != e.size())
    return false;
  for (std::uint32_t s = 0; s < e.size(); ++s) {
    const auto a = p.At(lo, hi, s);
    if (a.layer != e[s].layer || a.iteration != e[s].iteration)
      return false;
    const std::uint32_t next = s + 1 < e.size() ? e[s + 1].layer : hi;
    if (p.NextLayer(lo, hi, s) != next)
      return false;
  }
  return true;
}
}  // namespace

int main() {
  constexpr std::uint32_t L = 48;
  // T = 1: genau die Schichtfolge von heute (il, il + 1), in jedem Fenster (auch den PLE-Teilfenstern).
  {
    bool ok = true;
    for (const lp::Plan p : {lp::Plan{}, lp::Plan{16, 24, 1}}) {
      for (std::uint32_t lo : {0u, 3u, 7u})
        for (std::uint32_t hi : {7u, 20u, L}) {
          if (hi <= lo)
            continue;
          ok &= p.Steps(lo, hi) == hi - lo;
          for (std::uint32_t s = 0; s < hi - lo; ++s) {
            const auto a = p.At(lo, hi, s);
            ok &= a.layer == lo + s && a.iteration == 0 && p.NextLayer(lo, hi, s) == lo + s + 1 &&
                  p.StateIndex(L, a.layer, 0) == a.layer && p.FinalVisit(a.layer, 0);
          }
        }
      ok &= p.ExtraStates() == 0;
    }
    check(ok, "T=1: Schichtfolge, nächste Schicht und Zustände wie heute");
  }
  // T > 1: Wiederholung im Fenster, unverändert in Fenstern ohne den ganzen Bereich.
  {
    bool ok = true;
    for (const lp::Plan p : {lp::Plan{16, 24, 2}, lp::Plan{0, 4, 3}, lp::Plan{40, 48, 4}, lp::Plan{10, 11, 2}})
      for (std::uint32_t lo : {0u, 8u, 12u})
        for (std::uint32_t hi : {12u, 30u, L})
          if (hi > lo)
            ok &= SameSchedule(p, lo, hi);
    check(ok, "T>1: Folge first..end-1 T-mal, Rest wie heute");
    const lp::Plan p{16, 24, 3};
    ok = p.ExtraStates() == 16;
    std::vector<int> seen(L + p.ExtraStates(), 0);
    for (std::uint32_t s = 0; s < p.Steps(0, L); ++s) {
      const auto a = p.At(0, L, s);
      const auto idx = p.StateIndex(L, a.layer, a.iteration);
      ok &= idx < seen.size() && p.LayerOfState(L, idx) == a.layer;
      if (idx < seen.size())
        ++seen[idx];
      ok &= p.FinalVisit(a.layer, a.iteration) == (a.layer < 16 || a.layer >= 24 || a.iteration == 2);
    }
    for (int v : seen)
      ok &= v == 1;  // jede (Schicht, Wiederholung) hat genau einen eigenen Zustand
    check(ok, "T=3: eigene Zustände je Wiederholung, Rückabbildung auf die Schicht");
    // Letzter Schritt einer Wiederholung springt zurück an den Anfang.
    ok = p.NextLayer(0, L, 23) == 16 && p.At(0, L, 24).iteration == 1 && p.NextLayer(0, L, 16 + 3 * 8 - 1) == 24;
    check(ok, "T=3: Rücksprung end-1 -> first, nach der letzten Wiederholung weiter bei end");
  }
  // Parse / Validate
  {
    std::string e;
    auto p = lp::Parse("16:24:2", &e);
    bool ok = p && p->first == 16 && p->end == 24 && p->iterations == 2 && p->Active();
    ok &= lp::Parse("", &e) && !lp::Parse("", &e)->Active();
    ok &= !lp::Parse("16:24", &e) && !lp::Parse("16:24:2x", &e) && !lp::Parse("24:16:2", &e) &&
          !lp::Parse("1:2:9", &e) && !lp::Parse("1:2:0", &e);
    ok &= lp::Validate(*p, L, 3, &e) && !lp::Validate(*p, 20, 3, &e) && !lp::Validate(*p, L, 20, &e) &&
          lp::Validate(*p, L, 24, &e) && lp::Validate(*p, L, 15, &e) && lp::Validate(*p, L, -1, &e);
    check(ok, "Parse/Validate (Format, T-Grenzen, Bereich, PLE-Schicht)");
  }
  // Adapter-Datei
  {
    const std::uint32_t dim = 12, rank = 3, T = 3;
    std::vector<unsigned char> bytes(32);
    const std::uint32_t h[8] = {0, 1, dim, rank, T, 4, 8, 0};
    std::memcpy(bytes.data(), h, sizeof(h));
    std::memcpy(bytes.data(), "TBLP", 4);
    const std::size_t per = dim + 2 * rank * dim;
    for (std::size_t i = 0; i < (T - 1) * per; ++i) {
      const float f = static_cast<float>(i);
      unsigned char b[4];
      std::memcpy(b, &f, 4);
      bytes.insert(bytes.end(), b, b + 4);
    }
    std::string e;
    auto a = lp::ParseAdapter(bytes, &e);
    bool ok = a && a->per_iteration.size() == 2 && a->per_iteration[1][0] == static_cast<float>(per) &&
              lp::AdapterMatches(*a, lp::Plan{4, 8, 2}, dim, &e) && lp::AdapterMatches(*a, lp::Plan{4, 8, 3}, dim, &e) &&
              !lp::AdapterMatches(*a, lp::Plan{4, 8, 4}, dim, &e) && !lp::AdapterMatches(*a, lp::Plan{4, 9, 2}, dim, &e);
    bytes.pop_back();
    ok &= !lp::ParseAdapter(bytes, &e);
    check(ok, "Adapter-Datei: Lesen, Größe, Passung zum Plan");
  }
  // Kernel gegen einfachen Code; Null-Adapter ist bitgleich die Eingabe.
  {
    const std::uint32_t rows = 3, dim = 600, rank = 5;
    std::mt19937 rng(88);
    std::normal_distribution<float> d(0.0F, 1.0F);
    auto rnd = [&](std::size_t n) {
      std::vector<float> v(n);
      for (auto& x : v) x = d(rng);
      return v;
    };
    auto x = rnd(rows * dim), h0 = rnd(rows * dim), decay = rnd(dim), a = rnd(rank * dim), b = rnd(dim * rank);
    std::vector<float> u(rows * rank), want = x;
    for (std::uint32_t t = 0; t < rows; ++t) {
      std::vector<double> ur(rank, 0.0);
      for (std::uint32_t r = 0; r < rank; ++r)
        for (std::uint32_t j = 0; j < dim; ++j)
          ur[r] += double(a[r * dim + j]) * x[t * dim + j];
      for (std::uint32_t j = 0; j < dim; ++j) {
        double dl = double(decay[j]) * (h0[t * dim + j] - x[t * dim + j]);
        for (std::uint32_t r = 0; r < rank; ++r)
          dl += double(b[j * rank + r]) * ur[r];
        want[t * dim + j] = static_cast<float>(x[t * dim + j] + dl);
      }
    }
    lk::LoraDown(x.data(), a.data(), u.data(), rows, dim, rank, nullptr);
    lk::MixApply(x.data(), h0.data(), decay.data(), b.data(), u.data(), rows, dim, rank, nullptr);
    double worst = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
      worst = std::max(worst, std::fabs(double(x[i]) - want[i]) / (1.0 + std::fabs(want[i])));
    check(worst < 1e-4, "Adapter-Kernel = Referenz (LoRA + Abklingen zum Bereichseingang)");

    auto y = rnd(rows * dim);
    const auto y0 = y;
    std::vector<float> zero_d(dim, 0.0F), zero_a(rank * dim, 0.0F), zero_b(dim * rank, 0.0F);
    lk::LoraDown(y.data(), zero_a.data(), u.data(), rows, dim, rank, nullptr);
    lk::MixApply(y.data(), h0.data(), zero_d.data(), zero_b.data(), u.data(), rows, dim, rank, nullptr);
    check(std::memcmp(y.data(), y0.data(), y.size() * sizeof(float)) == 0, "Null-Adapter: Residuum bitgleich");
  }
  // Prefix-Speicher (TOB-88-Fix): Snapshots/Checkpoints laufen über plan.StateCount() Zustände mit dem Typ von
  // LayerOfState (wie WalkSnapshot). Ohne Plan genau das bisherige Format (gleiche Kennung, Zustände 0 … L-1).
  {
    const std::array<char, 8> base{'Q', 'F', 'N', 'S', 'N', 'A', 'P', '6'};
    const auto linear = [](std::uint32_t layer) { return (layer + 1) % 4 != 0; };
    bool ok = true;
    for (const lp::Plan p : {lp::Plan{}, lp::Plan{16, 24, 1}}) {
      ok &= lp::SnapshotMagic(p, base) == base && !lp::PlanFromSnapshotMagic(base).Active() &&
            p.StateCount(L) == L;
      for (std::uint32_t s = 0; s < L; ++s)
        ok &= p.LayerOfState(L, s) == s;
    }
    check(ok, "Snapshot ohne Plan: Kennung und Zustandsfolge wie bisher");
    ok = true;
    for (const lp::Plan p : {lp::Plan{20, 28, 2}, lp::Plan{16, 24, 3}, lp::Plan{40, 48, 4}, lp::Plan{0, 4, 2}}) {
      const auto m = lp::SnapshotMagic(p, base);
      const auto q = lp::PlanFromSnapshotMagic(m);
      ok &= m != base && q.first == p.first && q.end == p.end && q.iterations == p.iterations;
      // Jeder Zustand, den der Forward benutzt, steht genau einmal im Snapshot, mit dem Typ seiner Schicht.
      std::vector<int> used(q.StateCount(L), 0);
      for (std::uint32_t s = 0; s < p.Steps(0, L); ++s) {
        const auto a = p.At(0, L, s);
        const auto idx = p.StateIndex(L, a.layer, a.iteration);
        ok &= idx < used.size() && linear(q.LayerOfState(L, idx)) == linear(a.layer);
        if (idx < used.size())
          ++used[idx];
      }
      for (int v : used)
        ok &= v == 1;
    }
    ok &= lp::SnapshotMagic(lp::Plan{20, 28, 2}, base) != lp::SnapshotMagic(lp::Plan{20, 28, 3}, base) &&
          lp::SnapshotMagic(lp::Plan{20, 28, 2}, base) != lp::SnapshotMagic(lp::Plan{16, 24, 2}, base);
    check(ok, "Snapshot mit Plan: Kennung trägt den Plan, alle Wiederholungs-Zustände genau einmal, Typ passt");
  }
  // Lange Prompts / Checkpoints teilen einen Prefill in Stücke: der Adapter rechnet je Zeile, also bitgleich, egal wo
  // geteilt wird (Voraussetzung für Stück-Prefill = am Stück und Cache-Treffer = kalt).
  {
    const std::uint32_t rows = 37, dim = 256, rank = 4, cut = 13;
    std::mt19937 rng(7);
    std::normal_distribution<float> d(0.0F, 1.0F);
    auto rnd = [&](std::size_t n) {
      std::vector<float> v(n);
      for (auto& x : v) x = d(rng);
      return v;
    };
    const auto x0 = rnd(rows * dim), h0 = rnd(rows * dim), decay = rnd(dim), a = rnd(rank * dim), b = rnd(dim * rank);
    auto whole = x0, split = x0;
    std::vector<float> u(rows * rank);
    lk::LoraDown(whole.data(), a.data(), u.data(), rows, dim, rank, nullptr);
    lk::MixApply(whole.data(), h0.data(), decay.data(), b.data(), u.data(), rows, dim, rank, nullptr);
    for (const auto [r0, r1] : {std::pair{0u, cut}, std::pair{cut, rows}}) {
      float* xs = split.data() + std::size_t{r0} * dim;
      lk::LoraDown(xs, a.data(), u.data(), r1 - r0, dim, rank, nullptr);
      lk::MixApply(xs, h0.data() + std::size_t{r0} * dim, decay.data(), b.data(), u.data(), r1 - r0, dim, rank,
                   nullptr);
    }
    check(std::memcmp(whole.data(), split.data(), whole.size() * sizeof(float)) == 0,
          "Adapter zeilenweise: geteilter Prefill bitgleich zum ganzen");
  }
  std::printf(fails == 0 ? "loop_cpu_test: alles ok\n" : "loop_cpu_test: %d Fehler\n", fails);
  return fails == 0 ? 0 : 1;
}
