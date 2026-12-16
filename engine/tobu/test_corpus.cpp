// Test des Fremdkorpus (tobu/corpus.hpp) ohne GPU, ohne Modell – läuft mit dem System-Compiler:
//
//   clang++ -std=c++20 -O2 -Wall -Wextra -I editions/qwen38-flash-next-gfx1151/engine \
//     editions/qwen38-flash-next-gfx1151/engine/tobu/test_corpus.cpp -o /tmp/test_corpus && /tmp/test_corpus
//
// Prüft das lazy Entfernen (TOB-56): nach Drop/Set auf bestehende Id liefert Find nie Fundstellen entfernter oder
// ersetzter Dokumente, Treffer stimmen mit einem frisch aufgebauten Korpus überein, Neuaufbau erst bei tot > lebend.
// TOB-57: flacher Index (keine Rehash-Spitze beim Aufbau), Verdichtung in Scheiben über mehrere Set/Drop, volle
// Kandidatenlisten verdrängen zuerst tote Fundstellen (Find wie ein frisch in derselben Set-Reihenfolge aufgebauter
// Korpus, auch bei kleinem Vokabular). Zum Schluss ein Mikro-Bench (600 Dokumente × 2000 Tokens, Einzel-Drops + Set
// auf bestehende Id, Find-Latenz, längster Einzelaufruf).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "tobu/corpus.hpp"

namespace {

int fails = 0;

void check(bool ok, const char* name) {
  std::printf("%s %s\n", ok ? "ok    " : "FEHLER", name);
  if (!ok) ++fails;
}

using Tokens = std::vector<std::int32_t>;

Tokens Random(std::mt19937& rng, std::size_t n, std::int32_t vocab) {
  std::uniform_int_distribution<std::int32_t> d(0, vocab - 1);
  Tokens t(n);
  for (auto& x : t) x = d(rng);
  return t;
}

tobu::Corpus::Match FindIn(const tobu::Corpus& c, const Tokens& ctx, std::size_t minimum = 4) {
  return c.Find(std::span<const std::int32_t>(ctx), {}, minimum);
}

double Seconds(std::chrono::steady_clock::time_point a) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}

}  // namespace

int main() {
  std::mt19937 rng(56);

  {  // Drop: Treffer verschwinden, andere bleiben, kein Neuaufbau solange tot <= lebend
    tobu::Corpus c;
    const Tokens a = Random(rng, 200, 1000), b = Random(rng, 200, 1000), z = Random(rng, 200, 1000);
    c.Set(1, a);
    c.Set(2, b);
    c.Set(3, z);
    const Tokens ctx_a(a.begin() + 50, a.begin() + 70), ctx_b(b.begin() + 50, b.begin() + 70);
    check(FindIn(c, ctx_a).id == 1 && FindIn(c, ctx_a).pos == 70, "Treffer in Dokument 1 vor Drop");
    c.Drop(1);
    check(FindIn(c, ctx_a).length == 0, "nach Drop kein Treffer aus Dokument 1");
    check(FindIn(c, ctx_b).id == 2 && FindIn(c, ctx_b).length >= 4, "Dokument 2 bleibt auffindbar");
    check(c.dead_tokens() == 200 && c.tokens() == 400 && c.documents() == 2, "Drop zählt tot, kein Neuaufbau");
    c.Drop(2);  // tot 400 > lebend 200 -> Neuaufbau
    check(c.dead_tokens() == 0 && c.tokens() == 200, "Neuaufbau erst bei tot > lebend");
    check(FindIn(c, ctx_b).length == 0, "nach Neuaufbau kein Treffer aus Dokument 2");
    c.Drop(3);
    check(c.empty() && c.dead_tokens() == 0, "letztes Dokument entfernt: Index leer");
  }

  {  // Set auf bestehende Id: alte Fundstellen (alte Generation) zählen nicht, auch wenn Positionen noch passen würden
    tobu::Corpus c;
    const Tokens old = Random(rng, 300, 1000), filler = Random(rng, 1000, 1000);
    c.Set(7, old);
    c.Set(8, filler);
    Tokens neu = old;  // gleiche Länge, nur ein Abschnitt geändert
    for (std::size_t i = 100; i < 140; ++i) neu[i] = (neu[i] + 1) % 1000;
    c.Set(7, neu);
    const Tokens ctx_old(old.begin() + 110, old.begin() + 130), ctx_new(neu.begin() + 110, neu.begin() + 130);
    check(FindIn(c, ctx_old).length == 0, "Set: alte Fassung nicht mehr auffindbar");
    const auto m = FindIn(c, ctx_new);
    check(m.id == 7 && m.pos == 130 && m.length == 20, "Set: neue Fassung auffindbar");
    check(m.doc != nullptr && (*m.doc)[m.pos] == neu[130], "Set: Match zeigt in die neue Fassung");
    check(c.documents() == 2 && c.tokens() == 1300 && c.dead_tokens() == 300, "Set: Zähler (lebend/tot)");
  }

  {  // Gleichstand: zuletzt/priorisiert gesetztes Dokument gewinnt
    tobu::Corpus c;
    const Tokens shared = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    Tokens d1 = shared;
    d1.push_back(111);
    Tokens d2 = shared;
    d2.push_back(222);
    c.Set(1, d1);
    c.Set(2, d2);
    const auto m = FindIn(c, shared, 4);
    check(m.id == 2 && m.pos == shared.size() && (*m.doc)[m.pos] == 222, "Gleichstand: jüngeres/priorisiertes Dokument gewinnt");
  }

  {  // Resume-Cursor: kurzes Wiederaufsetzen (5 Tokens statt 12) nach 1-Zeilen-Edit, require_resume, Generation-Schutz
    tobu::Corpus c;
    Tokens doc(200);
    for (int i = 0; i < 200; ++i) doc[static_cast<std::size_t>(i)] = 1000 + i;
    c.Set(42, doc);
    // Ohne Resume: 6-Token-Kontext reicht nicht für minimum=12
    const Tokens short_ctx(doc.begin() + 60, doc.begin() + 66);
    check(c.Find(short_ctx, {}, 12).length == 0, "Resume: 6 Tokens reichen ohne Cursor nicht für min=12");
    // Erster voller Treffer bei pos=50 -> Cursor bei pos=50 + akzeptiert
    const Tokens full_ctx(doc.begin() + 30, doc.begin() + 50);
    const auto m0 = c.Find(full_ctx, {}, 12);
    check(m0.id == 42 && m0.pos == 50 && m0.gen > 0, "Resume: erster Treffer liefert Id und Generation");
    const tobu::Corpus::Resume res{m0.id, m0.gen, m0.pos};
    // Nach einem 1-Zeilen-Edit (pos 66 liegt im Fenster [50-8, 50+512]): 6 Tokens reichen!
    const auto m1 = c.Find(short_ctx, {}, 12, &res, false);
    check(m1.id == 42 && m1.pos == 66 && m1.length == 6, "Resume: 6 Tokens setzen im Fenster ab kResumeMinMatch=5 fort");
    // require_resume=true (sampled): erlaubt vollen Treffer im Fenster, blockt ohne Cursor
    check(c.Find(full_ctx, {}, 12, nullptr, true).length == 0, "Resume: require_resume ohne Cursor -> kein Treffer");
    const auto m2 = c.Find(full_ctx, {}, 12, &res, true);
    check(m2.id == 42 && m2.pos == 50, "Resume: require_resume mit aktivem Cursor -> Treffer im Fenster");
    // Dokument ersetzt -> alte Generation gilt nicht mehr für den Cursor
    c.Set(42, doc);
    check(c.Find(short_ctx, {}, 12, &res, false).length == 0, "Resume: geänderte Generation hebt Cursor auf");
    // Predicted Outputs (kPredBase): greifen ohne Cursor ab kResumeMinMatch=5
    c.Set(tobu::Corpus::kPredBase, doc);
    const auto mp = c.Find(short_ctx, {}, 12);
    check(mp.id == tobu::Corpus::kPredBase && mp.pos == 66 && mp.length == 6,
          "Prediction (kPredBase): 6 Tokens greifen sofort ohne Cursor");
  }

  // Zufallsfolge aus Set/Drop: Find wie ein frisch aufgebauter Korpus in derselben Set-Reihenfolge. Großes Vokabular:
  // Kandidatengrenze unerreicht; kleines Vokabular: Listen laufen voll, tote Fundstellen dürfen keine lebenden
  // verdrängen (TOB-57).
  for (const std::int32_t vocab : {60000, 12}) {
    tobu::Corpus c;
    std::vector<Tokens> live(40);
    std::vector<bool> has(40, false);
    std::vector<int> order;  // Ids in Reihenfolge ihres letzten Set
    std::uniform_int_distribution<int> pick(0, 39), op(0, 2);
    bool same = true, never_dead = true;
    for (int step = 0; step < 3000; ++step) {
      const int id = pick(rng);
      std::erase(order, id);
      if (op(rng) == 0) {
        c.Drop(id);
        has[id] = false;
      } else {
        live[id] = Random(rng, 30 + id, vocab);
        has[id] = true;
        order.push_back(id);
        c.Set(id, live[id]);
      }
      tobu::Corpus fresh;
      for (const int i : order) fresh.Set(i, live[i]);
      for (int q = 0; q < 4; ++q) {
        const int j = pick(rng);
        if (live[j].size() < 20) continue;
        const Tokens ctx(live[j].begin() + 5, live[j].begin() + 20);
        const auto a = FindIn(c, ctx), b = FindIn(fresh, ctx);
        if (a.id != b.id || a.pos != b.pos || a.length != b.length) same = false;
        if (a.length > 0 && (!has[a.id] || (*a.doc) != live[a.id])) never_dead = false;
      }
      if (c.tokens() != fresh.tokens() || c.documents() != fresh.documents()) same = false;
      if (c.dead_tokens() > c.tokens() && !c.empty()) same = false;
    }
    check(same, vocab > 1000 ? "Zufallsfolge: Find/Zähler wie frisch aufgebaut, tot <= lebend"
                             : "Zufallsfolge, volle Listen: Find wie frisch aufgebaut (tote verdrängen keine lebenden)");
    check(never_dead, "Zufallsfolge: nie ein Treffer aus entferntem/ersetztem Dokument");
  }

  {  // Verdichtung in Scheiben: großer Index, Verdichtung über mehrere Aufrufe, Find währenddessen korrekt
    tobu::Corpus c;
    std::vector<Tokens> docs;
    for (int i = 0; i < 64; ++i) docs.push_back(Random(rng, 4000, 1 << 20));
    for (int i = 0; i < 64; ++i) c.Set(i, docs[static_cast<std::size_t>(i)]);
    const std::size_t keys0 = c.keys();
    int i = 0;
    while (!c.compacting() && i < 64) c.Drop(i++);
    const int started = i;
    bool ok = c.compacting(), finds = true;
    int ops = 0;
    for (; c.compacting() && i < 63; ++i, ++ops) {
      const Tokens ctx(docs[63].begin() + 10, docs[63].begin() + 30), gone(docs[0].begin() + 10, docs[0].begin() + 30);
      if (FindIn(c, ctx).id != 63 || FindIn(c, gone).length != 0) finds = false;
      c.Drop(i);
    }
    check(ok && ops >= 2, "Verdichtung läuft über mehrere Drops (kein einzelner Aufruf über den ganzen Index)");
    check(finds, "während der Verdichtung: lebende auffindbar, entfernte nicht");
    check(!c.compacting() && c.keys() < keys0 * (64 - started + ops) / 64 + 1000,
          "nach der Verdichtung: Schlüssel entfernter Dokumente freigegeben");
  }

  {  // Mikro-Bench: 600 × 2000 Tokens, 600 Einzel-Drops bzw. Set auf bestehende Id; Find-Latenz
    constexpr int kDocs = 600;
    constexpr std::size_t kLen = 2000;
    std::vector<Tokens> docs;
    for (int i = 0; i < kDocs; ++i) docs.push_back(Random(rng, kLen, 150000));
    tobu::Corpus c;
    double build_max = 0;
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < kDocs; ++i) {
      const auto t1 = std::chrono::steady_clock::now();
      c.Set(i, docs[i]);
      build_max = std::max(build_max, Seconds(t1));
    }
    const double build = Seconds(t);
    std::vector<Tokens> queries;
    for (int i = 0; i < 2000; ++i) {
      const auto& d = docs[static_cast<std::size_t>(i) % kDocs];
      queries.emplace_back(d.begin() + 100 + i % 500, d.begin() + 140 + i % 500);
    }
    t = std::chrono::steady_clock::now();
    std::size_t hits = 0;
    for (const auto& q : queries) hits += FindIn(c, q).length > 0;
    const double find0 = Seconds(t) / queries.size();

    t = std::chrono::steady_clock::now();
    double op_max = 0;
    for (int r = 1; r <= 3; ++r)  // jede Datei dreimal geändert (Verdichtung läuft dabei an)
      for (int i = 0; i < kDocs; ++i) {
        const auto t1 = std::chrono::steady_clock::now();
        c.Set(i, docs[(i + r) % kDocs]);
        op_max = std::max(op_max, Seconds(t1));
      }
    const double sets = Seconds(t);
    t = std::chrono::steady_clock::now();
    for (const auto& q : queries) hits += FindIn(c, q).length > 0;
    const double find1 = Seconds(t) / queries.size();

    t = std::chrono::steady_clock::now();
    for (int i = 0; i < kDocs; ++i) {
      const auto t1 = std::chrono::steady_clock::now();
      c.Drop(i);
      op_max = std::max(op_max, Seconds(t1));
    }
    const double drops = Seconds(t);
    std::printf("bench  600×2000: Aufbau %.3f s (längstes Set %.1f ms), %d Set auf bestehende Id %.3f s, "
                "%d Einzel-Drops %.3f s, längster Set/Drop %.1f ms, Find %.2f µs -> %.2f µs (%zu/%zu Treffer)\n",
                build, build_max * 1e3, 3 * kDocs, sets, kDocs, drops, op_max * 1e3, find0 * 1e6, find1 * 1e6, hits,
                2 * queries.size());
    check(hits == 2 * queries.size(), "Bench: alle Anfragen treffen, auch nach wiederholtem Ersetzen");
    check(build_max < 0.05, "Bench: kein Set im Aufbau >= 50 ms (alt: Rehash-Spitze ~250 ms)");
    check(op_max < 0.05, "Bench: kein Set/Drop >= 50 ms (alt: Verdichtung in einem Aufruf ~290 ms)");
    check(drops < 3.0, "Bench: 600 single drops < 3 s (target < 1 s; full rebuild would take ~100 s)");
    check(c.empty(), "Bench: alles entfernt");
  }

  // Slot & tenant isolation: tool hints, predictions, and response store stay separated per slot
  {
    tobu::Corpus c;
    const Tokens q_tool = {500, 501, 502, 503, 504, 505};
    Tokens doc_tool0 = q_tool; doc_tool0.push_back(900);
    const Tokens q_pred = {600, 601, 602, 603, 604, 605};
    Tokens doc_pred0 = q_pred; doc_pred0.push_back(901);
    const Tokens q_store = {700, 701, 702, 703, 704, 705, 706, 707};
    Tokens doc_s1 = q_store; doc_s1.push_back(902);
    c.Set(tobu::Corpus::kToolBase + 0, doc_tool0);
    c.Set(tobu::Corpus::kPredBase + 0, doc_pred0);
    c.Set(tobu::Corpus::kStoreBase + 1 * tobu::Corpus::kStoreBucketStride + 1, doc_s1);
    const std::span<const std::int32_t> empty{};
    // Slot 0 sieht eigene Tool-Hints & Predictions; Slot 1 sieht sie NICHT
    check(c.Find(q_tool, empty, 5, nullptr, false, 0, -1).length == 6, "Isolation: eigener Slot sieht Tool-Hint");
    check(c.Find(q_tool, empty, 5, nullptr, false, 1, -1).length == 0, "Isolation: fremder Slot sieht Tool-Hint NICHT");
    check(c.Find(q_pred, empty, 5, nullptr, false, 0, -1).length == 6, "Isolation: eigener Slot sieht Prediction");
    check(c.Find(q_pred, empty, 5, nullptr, false, 1, -1).length == 0, "Isolation: fremder Slot sieht Prediction NICHT");
    // Scope 1 sieht eigenen Response Store; Scope 0 und Scope -1 sehen ihn NICHT
    check(c.Find(q_store, empty, 6, nullptr, false, 0, 1).length == 8, "Isolation: eigener Scope sieht Response Store");
    check(c.Find(q_store, empty, 6, nullptr, false, 0, 0).length == 0, "Isolation: fremder Scope sieht Response Store NICHT");
    check(c.Find(q_store, empty, 6, nullptr, false, 0, -1).length == 0, "Isolation: Scope -1 deaktiviert Response Store");
    // FindSuffix ebenso strikt je Bucket
    const auto s_hit = c.FindSuffix(q_store, empty, 6, 8, 0.8F, 0.45F,
                                    tobu::Corpus::kStoreBase + 1 * tobu::Corpus::kStoreBucketStride,
                                    tobu::Corpus::kStoreBase + 2 * tobu::Corpus::kStoreBucketStride);
    const auto s_miss = c.FindSuffix(q_store, empty, 6, 8, 0.8F, 0.45F,
                                     tobu::Corpus::kStoreBase + 0 * tobu::Corpus::kStoreBucketStride,
                                     tobu::Corpus::kStoreBase + 1 * tobu::Corpus::kStoreBucketStride);
    check(s_hit.count == 1 && s_hit.tokens[0] == 902, "Isolation: FindSuffix trifft im eigenen Scope");
    check(s_miss.count == 0, "Isolation: FindSuffix trifft im fremden Scope NICHT");
    // Disjunkte c85987f-ABI-kompatible Bereiche für Slots 0..127 (Basen unverändert, Slot >= 128 abgewiesen -> kein Store-Overlap!)
    static_assert(tobu::Corpus::kMaxSlots == 128);
    static_assert(tobu::Corpus::kPredBase == tobu::Corpus::kStoreBase - 512);
    static_assert(tobu::Corpus::kToolBase == tobu::Corpus::kPredBase - 256);
    static_assert(tobu::Corpus::kToolBase + tobu::Corpus::kMaxSlots <= tobu::Corpus::kPredBase);
    static_assert(tobu::Corpus::kPredBase + 2 * tobu::Corpus::kMaxSlots <= tobu::Corpus::kStoreBase);
    const Tokens q_s127 = {810, 811, 812, 813, 814, 815};
    Tokens doc_s127 = q_s127; doc_s127.push_back(999);
    c.Set(tobu::Corpus::kPredBase + 2 * 127, doc_s127);
    check(c.Find(q_s127, empty, 5, nullptr, false, 127, -1).length == 6, "Isolation: Slot 127 Prediction disjunkt von Store");
    check(c.Find(q_s127, empty, 5, nullptr, false, 128, 0).length == 0, "Isolation: Slot >= 128 abgewiesen (kein Store-Overlap)");
    // R3 #1: DropRange entfernt kompletten Mandanten-Bucket [lo, hi) ohne andere Buckets zu berühren
    const Tokens q_s2 = {710, 711, 712, 713, 714, 715, 716, 717};
    Tokens doc_s2 = q_s2; doc_s2.push_back(903);
    c.Set(tobu::Corpus::kStoreBase + 2 * tobu::Corpus::kStoreBucketStride + 5, doc_s2);
    const std::size_t dropped_n = c.DropRange(
        tobu::Corpus::kStoreBase + 1 * tobu::Corpus::kStoreBucketStride,
        tobu::Corpus::kStoreBase + 2 * tobu::Corpus::kStoreBucketStride);
    check(dropped_n == 1 && c.Find(q_store, empty, 6, nullptr, false, 0, 1).length == 0,
          "DropRange: Scope-1-Bucket komplett geleert");
    check(c.Find(q_s2, empty, 6, nullptr, false, 0, 2).length == 8,
          "DropRange: fremder Scope-2-Bucket unberührt");
  }

  std::printf(fails == 0 ? "alle Prüfungen bestanden\n" : "%d Prüfung(en) fehlgeschlagen\n", fails);
  return fails == 0 ? 0 : 1;
}
