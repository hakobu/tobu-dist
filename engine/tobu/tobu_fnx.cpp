// tobu-fnx: Rechenkern der Edition qwen38-flash-next-gfx1151 als Kindprozess des tobu-Agent-Servers
// (server/agent/engine_flashnext.py). Copyright (c) 2026 hakobu, Apache-2.0 (tobu).
//
// Die Engine darunter (src/: Model/Session/Executor/Kernels) stammt aus gufo (gufo-org/gufo 2845939b, MIT) bzw. der
// flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); siehe THIRD_PARTY_NOTICES.md und die Dateiköpfe.
//
// Protokoll (stdin -> stdout, little endian, int32), wie run/tobu_llama.cpp:
//   Anfrage  cmd, n, data[n]      Antwort  status (0 = ok, < 0 = Fehler), n, data[n]
//   0 INFO               -> vocab, max_context, has_mtp, eos, position, state_id[4]
//                           state_id = erste 16 Bytes des Hashs über die zustandsbestimmenden Quellen (CMake,
//                           state_id.h): gleich -> SSD-Snapshots eines anderen Baus sind gültig (Server-Fingerabdruck)
//   1 RESET              -> -                         Zustand leeren
//   2 SYNC  ids...       -> position, us              Prompt (gemeinsamer Präfix mit dem Zustand bleibt, Rest Prefill)
//   3 STEP  max_tokens   -> stop, n, tok[n], cycles, drafted, accepted, us
//                           eine Decode-Runde (greedy; mit MTP: Entwurf + Prüfung + Annahme in der Engine)
//   4 EVAL  token        -> position                  Token ohne Auswahl anhängen (erzwungene Tokens, Denk-Budget)
//   5 LOGITS             -> float32[vocab]            Logits der aktuellen Zeile (Sampling, Grammatik)
//   6 SAVE  slot         -> bytes_lo, bytes_hi        Zustand in den Host-Speicher (Slot)
//   7 LOAD  slot         -> position
//   8 DROP  slot         -> -
//  12 CORPUS_SET id, tokens... -> docs, tokens        Arbeitsstand-Dokument (Copy-Quelle, E4)
//  13 CORPUS_DROP id (-1 alle) -> docs, tokens
//  14 SELECT k             -> position                  Slot (Session) für die folgenden Befehle (--sessions N)
//                           Kontext je Slot: --session-contexts c0,c1,... (TOB-70, z. B. kleiner Vorrang-Slot mit
//                           kleinem KV-Cache); fehlende Angaben oder 0 = --context. INFO meldet weiter --context.
//  11 PEEK               -> token                     erstes Token der nächsten Runde (ohne Einspeisen)
//  10 CONFIG len, json   -> -                         Grammatik/Denk-Budget/Sampling/Schriften-Sperre je Anfrage
//                           (in der Engine)
//  15 STEPB k, (slot, max_tokens)[k] -> je Anfrage: status, stop, n, tok[n], cycles, drafted, accepted; dann us
//                           eine Decode-Runde für k Slots gebündelt (S2): MTP-Slots über Gufos Session::DecodeBatch,
//                           Einzeltoken-Slots über EvaluateBatch – je Slot bitgleich zu STEP (Gufo prüft das exakt)
//  16 USAGE reset        -> layers, experts, u32[3][layers][experts]   Expertennutzung (kaizen 2, TOBU_FNX_EXPERT_USAGE=1;
//                           sonst layers = experts = 0). Phasen 0 Prefill, 1 Decode/Prüfzeilen, 2 MTP-Kopf. Prozessweit
//                           (alle Slots), reset = 1 setzt danach auf null.
//  17 TEACH ns, (b, e)[ns], ids... -> rows, hc_dim, hidden, pos[rows], fp16 r[rows][hc_dim], fp16 y[rows][hidden]
//                           (ns < 0: Stufe B mit |ns| Spannen, zusätzlich fp16 a[rows][hc_dim], m[rows][hidden],
//                           o[rows][hidden])
//                           kaizen 1b: Slot zurücksetzen, Prompt mit vollem MTP-Körper vorfüllen, für MTP-Positionen in
//                           den Spannen das Residuum vor hc_head (r) und dessen Ausgabe (y); Slot danach zurückgesetzt
//  18 SCORE ids...       -> float32 logp[n-1], int32 argmax_ok[n-1]   Qualitätsmessung (Perplexität): Slot zurücksetzen, je
//                           Position log p(ids[i+1] | ids[..i]) aus den Logits des Plain-Wegs, Token einspeisen; dazu ob das
//                           Argmax das nächste Token trifft. Slot danach zurückgesetzt.
//  19 IMAGE id, detail, w, h, max_pixels, rgb[w*h*3 Bytes, auf int32 gepolstert] -> gh, gw, tokens, sha256[8]
//                           Bild (RGB8, Server dekodiert) auf das Modellraster skalieren (Gufo ResizeImage, detail 0 auto /
//                           1 low, max_pixels 0 = 16,7 MP) und im Bildspeicher unter id ablegen (LRU, TOBU_FNX_IMAGE_MB=64)
//  20 VPROMPT k, (id, offset)[k] -> prefix_length, delta   Bild-Layout an den gewählten Slot hängen (offset = erstes
//                           Bild-Token im Prompt, Server erweitert <|image_pad|> auf gh*gw); k = 0 -> ohne Bilder. Die
//                           Embeddings rechnet erst der nächste SYNC (lazy). Vor SYNC senden; LOAD setzt das Layout zurück.
//  21 IMAGE_DROP id (-1 alle) -> n (verbleibende Bilder)
//  25 STATS               -> (lo, hi)[13]: cycles, drafted, accepted, lookup, lookup_accepted, lookup_cycles,
//                           corpus, corpus_accepted, corpus_cycles, store, store_accepted, store_cycles, dflash_cycles
//                           Entwurfszähler des gewählten Slots seit Start (u64 als zwei int32); lookup* = alle Kopien,
//                           corpus* = davon aus tobu-link-Dateien, store* = aus dem Antwort-Speicher. Der Server bildet je
//                           Anfrage die Differenz (Nutzen je Quelle in usage.tobu)
//                           Vision-Turm (--mmproj): Gewichte erst beim ersten Bild in die GPU, nach TOBU_FNX_VISION_IDLE_S
//                           (600) ohne Bild wieder frei (TOB-37).
//  26 LOOP [f32 adapter...] -> T, first, end, rank, hc_dim, gesetzt   Looped Layers (TOB-88, Experiment, TOBU_FNX_LOOP
//                           first:end:T): ohne Werte nur Abfrage; mit (T-1)·(hc + 2·rank·hc) Floats (als int32-Bits, Layout
//                           wie die TBLP-Datei ohne Kopf) Adapter ersetzen. Braucht TOBU_FNX_LOOP_ADAPTER oder _RANK.
//                           Setzen leert alle Slots und Snapshots (alte Zustände passen nicht mehr); INFO meldet mit
//                           Plan eine eigene state_id (Plan + Adapter), SSD-Snapshots des Normalbetriebs bleiben getrennt.
//  22 PERSIST slot, len, path -> MiB          Snapshot des Speicherplatzes slot auf die SSD (Gufo-Format mit Prüfkopf):
//                           jetzt materialisieren, ein Hintergrund-Thread schreibt path.tmp und benennt um; DROP danach ok
//  23 LOADFILE len, path     -> position         Snapshot-Datei in den Slot laden (wie LOAD; Gufo prüft Format/Größe)
//  24 PERSIST_WAIT           -> offene Schreiber  wartet, bis alle PERSIST-Schreiber fertig sind (Stopp, Tests)
//   9 SYNCCP nb, b[nb], slot[nb], ids... -> position, us, MiB[nb]   Prompt wie SYNC, Checkpoints an Rasterpunkten
//                           im selben Durchgang (Prefix-Speicher des Servers; Wiederaufnahme mit LOAD + SYNC/SYNCCP)
//
// Start: tobu-fnx --model <gguf teil 1> [--mtp <gguf>] [--ple <engram-gguf>] [--dflash <dflash2.gguf>] [--mmproj <mmproj-BF16.gguf>] [--context N] [--draft N]
//        [--sessions N] [--session-contexts c0,c1,...]
// Prüfmodus ohne Protokoll: tobu-fnx ... --ids <datei: token-ids, Leerzeichen> --n <max> -> erzeugte Ids auf stdout.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unistd.h>

#include <hip/hip_runtime.h>

#include "engine.hpp"
#include "qwen/vision/prompt.hpp"
#include "src/core/crypto/sha256.hpp"
#include "tobu/corpus.hpp"
#include "tobu/crash.hpp"   // TOB-75: Signale, HIP-Fehler mit Größe
#include "state_id.h"   // erzeugt (cmake/state_id.cmake): Zustands-Kennung für INFO
#include "tobu/scripts.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"

namespace fni = gufo::models::flash_next_iq;
using gufo::core::SessionMode;

namespace {

bool rd(void* p, size_t n) { return fread(p, 1, n, stdin) == n; }

void reply(int32_t status, const int32_t* d, int32_t n) {
  int32_t h[2] = {status, n};
  fwrite(h, 4, 2, stdout);
  if (n > 0) fwrite(d, 4, static_cast<size_t>(n), stdout);
  fflush(stdout);
}

void reply_bytes(int32_t status, const void* d, size_t nbytes) {
  int32_t h[2] = {status, static_cast<int32_t>(nbytes / 4)};
  fwrite(h, 4, 2, stdout);
  if (nbytes) fwrite(d, 1, nbytes, stdout);
  fflush(stdout);
}

int32_t us_since(std::chrono::steady_clock::time_point t0) {
  return static_cast<int32_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
}

struct Args {
  std::string model, mtp, ids, splits, memory;
  std::vector<uint32_t> session_contexts;   // TOB-70: Kontext je Session (0 = --context)
  uint32_t context = 65536, draft = 0, sessions = 1;
  std::string ple;   // TOB-40: N-Gramm-Tabelle aus eigener GGUF (engram)
  std::string dflash;   // TOB-71: DFlash2-Entwurfsmodell (Pilot, Standard aus)
  std::string mmproj;   // TOB-37: Vision-Turm (mmproj-BF16.gguf); leer = nur Text
  float presence = 0.0F;  // nur für Vergleiche mit Gufos Server-Vorgabe (Denken aus: 1,5); tobu-exact = 0
  long n = 256;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto v = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--model") a.model = v();
    else if (k == "--mtp") a.mtp = v();
    else if (k == "--context") a.context = static_cast<uint32_t>(std::stoul(v()));
    else if (k == "--draft") a.draft = static_cast<uint32_t>(std::stoul(v()));
    else if (k == "--sessions") a.sessions = static_cast<uint32_t>(std::stoul(v()));
    else if (k == "--session-contexts") {
      const std::string l = v();
      for (size_t pos = 0; pos < l.size();) {
        size_t end = l.find(',', pos);
        if (end == std::string::npos) end = l.size();
        a.session_contexts.push_back(end > pos ? static_cast<uint32_t>(std::stoul(l.substr(pos, end - pos))) : 0U);
        pos = end + 1;
      }
    }
    else if (k == "--ple") a.ple = v();
    else if (k == "--dflash") a.dflash = v();
    else if (k == "--mmproj") a.mmproj = v();
    else if (k == "--memory") a.memory = v();
    else if (k == "--ids") a.ids = v();
    else if (k == "--n") a.n = std::stol(v());
    else if (k == "--splits") a.splits = v();
    else if (k == "--presence-penalty") a.presence = std::stof(v());
  }
  return a;
}

// Eine Decode-Runde, greedy – derselbe Rechenweg wie Gufos Server (runner.cpp DecodeStep):
//  * mit MTP und max_tokens > 1: Session::DecodeStep (Entwurf + Prüfung + Annahme),
//  * sonst Gufos Basisweg (TextModelRunner::DecodeStep): Token aus den Logits wählen (SamplerState::Sample),
//    am Stop-Token anhalten (EndsTurn, nicht einspeisen), sonst Session::Evaluate.
// Session::DecodeStep im autoregressiven Modus ist ein dritter Weg und rechnet nicht bitgleich zum Basisweg
// (E2-Messung 19.11.2026: 6 von 7 Bench-Ausgaben anders) – deshalb nie benutzen.
bool step(fni::Model& m, fni::Session& s, gufo::sampling::SamplerState& sampler, size_t max_tokens,
          fni::Session::DecodeResult* out, std::string* err) {
  out->tokens.clear();
  out->stop = false;
  if (m.HasMtp() && max_tokens > 1) {
    // DecodeStep nimmt die Tokens selbst in den Sampler auf (FinishDecode); Gufos Runner arbeitet auf einer Kopie und
    // übernimmt sie danach – hier dasselbe, damit Grammatik/Strafen jedes Token genau einmal sehen.
    auto working = sampler;
    if (!s.DecodeStep(max_tokens, working, out, err, /*stop_at_eos=*/true)) return false;
    sampler = std::move(working);
    return true;
  }
  const auto logits = s.Logits();
  if (logits.empty()) {
    *err = "keine Logits";
    return false;
  }
  const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
  out->tokens.push_back(token);
  if (m.IsStopToken(token)) {
    out->stop = true;
    return true;
  }
  sampler.Accept(static_cast<gufo::sampling::TokenId>(token));
  return s.Evaluate(token, err,
                    sampler.config().can_use_unmodified_argmax() &&
                        !sampler.config().logprobs);
}

// Denk-Budget mit tobu-Bedeutung (TOB-32, server/agent/think_budget.py): nach `tokens` erzeugten Denk-Tokens wird
// "\n</think>\n\n" erzwungen (Gufo zählt sonst ab <think> im Prompt und erzwingt nur "\n</think>"). Endet das Denken
// selbst (</think>, <tool_call>), zählt nichts mehr. Die Antwort-Reserve (TOB-33) rechnet der Server vorher ab.
std::shared_ptr<const gufo::sampling::ReasoningBudget> make_budget(const fni::Model& m, int32_t tokens) {
  auto b = std::make_shared<gufo::sampling::ReasoningBudget>();
  b->tokens = static_cast<std::size_t>(tokens);
  const char* forced_text = m.config().hidden_size == 2048 ? "</think>" : "\n</think>\n\n";
  for (auto t : m.Tokenize(forced_text)) b->forced.push_back(static_cast<gufo::sampling::TokenId>(t));
  for (const char* e : {"</think>", "<tool_call>"}) {
    const auto ids = m.Tokenize(e);
    if (ids.size() == 1) b->ends.push_back(static_cast<gufo::sampling::TokenId>(ids[0]));
  }
  return b;  // prompt leer: gezählt wird ab dem ersten erzeugten Token; partial_utf8/blank aus (tobu-Bedeutung)
}

// Werkzeug-Grammatik wie Gufos Server (text_model_runner.cpp ConstrainChatRequest, Qwen-XML) aus OpenAI-Werkzeugen.
// tool_choice: "auto" | "required" | "none" | {"function": {"name": ...}} (nur diese Funktion, required, einzeln).
// Structured Output (response_format json_schema) wie Gufos Server (response_format.hpp): JsonConstraint::Compile mit
// open_objects (llama.cpp-Bedeutung), nicht strikt; mit Werkzeugen Basis-Grammatik von WithTools (dann nicht parallel).
// `tools` darf null sein (nur Schema).
std::shared_ptr<gufo::sampling::TokenConstraint> make_constraint(
    const fni::Model& m, const gufo::json::Value* tools, const gufo::json::Value* choice, bool parallel, bool think,
    const gufo::json::Value* schema, std::string* err) {
  using JC = gufo::sampling::JsonConstraint;
  static std::shared_ptr<const gufo::sampling::ConstraintVocabulary> vocab;   // einmal je Prozess (248k Stücke)
  if (!vocab)
    vocab = std::make_shared<const gufo::sampling::ConstraintVocabulary>(m.VocabSize(), [&](std::uint32_t id) {
      return gufo::sampling::ConstraintVocabulary::Piece{m.TokenText(static_cast<int32_t>(id)),
                                                         m.IsStopToken(static_cast<int32_t>(id))};
    });
  std::shared_ptr<const JC> base;
  if (schema != nullptr && schema->is_object()) base = JC::Compile(*schema, false, true);
  const auto bind = [&](std::shared_ptr<const JC> g) -> std::shared_ptr<gufo::sampling::TokenConstraint> {
    if (!g) return nullptr;
    if (think) g = JC::WithReasoning(g, "</think>");
    auto tc = std::make_shared<gufo::sampling::TokenConstraint>();
    tc->grammar = g;
    tc->vocabulary = vocab;
    return tc;
  };
  if (tools == nullptr || !tools->is_array() || tools->empty()) return bind(base);
  bool required = false;
  std::string only;
  if (choice != nullptr && choice->is_string()) {
    if (choice->get_str() == "none") return bind(base);
    required = choice->get_str() == "required";
  } else if (choice != nullptr && choice->is_object()) {
    if (const auto* fn = choice->find("function")) only = fn->member_str("name");
    required = true;
    parallel = false;
  }
  std::vector<JC::Tool> ts;
  for (const auto& t : tools->items()) {
    if (!t.is_object()) continue;
    const auto* fn = t.find("function");
    if (fn == nullptr || !fn->is_object()) continue;
    const std::string name = fn->member_str("name");
    if (!only.empty() && name != only) continue;
    const auto* strict = fn->find("strict");
    const auto* params = fn->find("parameters");
    const auto empty = gufo::json::parse("{\"type\":\"object\"}");
    ts.emplace_back(name, JC::ToolParameters(params ? *params : empty, strict && strict->as_bool(),
                                             JC::ToolFormat::kQwen));
  }
  if (ts.empty()) {
    if (required) *err = "tool_choice verlangt ein Werkzeug, das nicht in tools steht";
    return required ? nullptr : bind(base);
  }
  // TOB-59: ein Name in keiner Liste wird nicht auf einen gelisteten umgebogen; die Ausgabe endet nach dem Kopf und der
  // Server meldet „unknown tool“. Nicht bei benanntem tool_choice (dort gilt nur dieses Werkzeug).
  JC::ToolSyntax syntax = JC::Syntax(JC::ToolFormat::kQwen);
  syntax.unknown_name_escape = only.empty();
  return bind(JC::WithTools(base, std::move(ts), required, parallel && !base, syntax));
}

// Schriften-Sperre „no-CJK“ (Entscheidung, docs/PLAN-engine-flashnext.md): Maske über das ganze Vokabular aus
// den Token-Texten (tobu/scripts.hpp, auch Byte-Stücke), einmal je Prozess beim ersten Gebrauch; Anzahl auf stderr.
// Stop-Tokens bleiben immer frei.
std::shared_ptr<const std::vector<std::uint8_t>> cjk_mask(const fni::Model& m) {
  static std::shared_ptr<const std::vector<std::uint8_t>> mask;
  if (!mask) {
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t count = 0;
    auto v = tobu::scripts::CjkMask(m.VocabSize(), [&](std::size_t id) {
      const auto t = static_cast<int32_t>(id);
      return m.IsStopToken(t) ? std::string() : m.TokenText(t);
    }, &count);
    mask = std::make_shared<const std::vector<std::uint8_t>>(std::move(v));
    fprintf(stderr, "tobu-fnx: Schriften-Sperre cjk: %zu von %u Tokens gesperrt (%.0f ms)\n", count, m.VocabSize(),
            us_since(t0) / 1e3);
  }
  return mask;
}

// CONFIG-Feld "ban_scripts": ["cjk"] -> Sperrmaske (null = keine Sperre). Unbekannte Schrift -> Fehler (CONFIG -3).
std::shared_ptr<const std::vector<std::uint8_t>> banned_for(const fni::Model& m, const gufo::json::Value* scripts) {
  if (scripts == nullptr || scripts->is_null()) return nullptr;
  if (!scripts->is_array()) throw std::invalid_argument("ban_scripts muss eine Liste sein");
  std::shared_ptr<const std::vector<std::uint8_t>> out;
  for (const auto& s : scripts->items()) {
    if (!s.is_string() || s.get_str() != "cjk")
      throw std::invalid_argument("ban_scripts: unbekannte Schrift (nur \"cjk\")");
    out = cjk_mask(m);  // bisher nur eine Schrift; weitere würden hier verodert
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  tobu::crash::Install();
  const Args a = parse(argc, argv);
  if (a.model.empty()) {
    fprintf(stderr, "usage: tobu-fnx --model <gguf> [--mtp <gguf>] [--context N] [--ids file --n N]\n");
    return 2;
  }
  fni::ModelOptions mo;
  mo.max_context = a.context;
  mo.mtp_model_path = a.mtp;
  mo.ple_path = a.ple;
  mo.dflash_model_path = a.dflash;
  mo.vision_model_path = a.mmproj;
  if (a.draft) mo.max_draft_tokens = a.draft;
  // Kostenmodell der MTP-Entwürfe für gebündelten Decode (S2) wie Gufos Server (runner.hpp
  // DecodeConcurrencyForSessions): Sessions, höchstens 8. Ändert nur Entwurfslängen, nie die Tokens.
  mo.decode_concurrency = std::min<uint32_t>(std::max<uint32_t>(a.sessions, 1), 8);
  std::string err;
  const auto t_load = std::chrono::steady_clock::now();
  auto model = fni::Model::Load(a.model, mo, &err);
  if (!model) {
    fprintf(stderr, "tobu-fnx: Modell nicht geladen: %s\n", err.c_str());
    return 1;
  }
  const SessionMode mode = model->HasMtp() ? SessionMode::kSpeculative : SessionMode::kAutoregressive;
  if (!a.memory.empty()) {
    // --memory c1,c2,...: Speicherbedarf nach Gufos eigener Rechnung (MiB), ohne Sessions anzulegen.
    std::size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    printf("{\"resident_mib\": %zu, \"deferred_scratch_mib\": %zu, \"gpu_free_mib\": %zu, \"gpu_total_mib\": %zu, "
           "\"mtp\": %d, \"sessions\": [", model->ResidentBytes() >> 20, model->DeferredScratchBytes() >> 20,
           free_b >> 20, total_b >> 20, model->HasMtp() ? 1 : 0);
    bool first = true;
    for (size_t pos = 0; pos < a.memory.size();) {
      size_t end = a.memory.find(',', pos);
      if (end == std::string::npos) end = a.memory.size();
      const uint32_t c = static_cast<uint32_t>(std::stoul(a.memory.substr(pos, end - pos)));
      pos = end + 1;
      printf("%s{\"context\": %u, \"speculative_mib\": %zu, \"autoregressive_mib\": %zu}", first ? "" : ", ", c,
             model->SessionBytes(SessionMode::kSpeculative, c) >> 20,
             model->SessionBytes(SessionMode::kAutoregressive, c) >> 20);
      first = false;
    }
    printf("]}\n");
    return 0;
  }
  // Slots (parallele Anfragen): je Slot eine eigene Gufo-Session (Zustand bleibt in der GPU) mit eigenem Sampler und
  // eigener CONFIG; SELECT k wählt den Slot für die folgenden Befehle.
  struct Slot {
    std::unique_ptr<fni::Session> session;
    gufo::sampling::SamplingConfig cfg;                       // temperature 0 = greedy (tobu exact)
    std::shared_ptr<gufo::sampling::TokenConstraint> constraint;  // Werkzeug-Grammatik (Qwen-XML), sonst leer
    int32_t think_budget{-1};                                 // Denk-Budget in Tokens, -1 = keines
    bool thinking{false};
    bool vision{false};                                       // Bild-Layout gesetzt (VPROMPT k > 0)
    gufo::sampling::SamplerState sampler;
    // Looped-Adapter, T je Anfrage: cap = Zustände angelegt bis T (TOBU_FNX_LOOP_SLOTS: die letzten k Slots mit
    // TOBU_FNX_LOOP_TMAX, sonst die Vorgabe TOBU_FNX_LOOP_T); loop_t = T des Zustands (0 = unbekannt, z. B. nach
    // LOADFILE), want_t = T der laufenden Anfrage (CONFIG "loop_t", sonst Vorgabe). Weicht want_t ab, beginnt der
    // nächste SYNC/SYNCCP von vorn (Zustände der Wiederholungen lassen sich nicht nachrechnen).
    uint32_t cap{1}, loop_t{1}, want_t{1};
  };
  if (a.sessions > static_cast<uint32_t>(tobu::Corpus::kMaxSlots)) {
    fprintf(stderr, "tobu-fnx: --sessions %u überschreitet Maximum %d\n", a.sessions, tobu::Corpus::kMaxSlots);
    return 2;
  }
  std::vector<Slot> sl(std::max<uint32_t>(1, a.sessions));
  if (a.session_contexts.size() > sl.size()) {
    fprintf(stderr, "tobu-fnx: --session-contexts nennt %zu Sessions, es gibt %zu\n", a.session_contexts.size(),
            sl.size());
    return 2;
  }
  const uint32_t loop_def = model->LoopDefaultT(), loop_max = model->LoopMaxT();
  const size_t loop_slots = getenv("TOBU_FNX_LOOP_SLOTS") ? std::min<size_t>(atol(getenv("TOBU_FNX_LOOP_SLOTS")), sl.size()) : 0;
  if (loop_slots > 0 && loop_max < 2) {
    fprintf(stderr, "tobu-fnx: TOBU_FNX_LOOP_SLOTS braucht den Looped-Adapter (TOBU_FNX_LOOP_CKPT)\n");
    return 2;
  }
  for (size_t k = 0; k < sl.size(); ++k) {
    auto& S = sl[k];
    S.cap = k + loop_slots >= sl.size() ? loop_max : loop_def;
    S.loop_t = S.want_t = loop_def;
    (void)model->UseLoopT(S.cap);   // Zustände der Sitzung für ihr größtes T anlegen
    // TOB-70: eigene (kleinere) Kontextgröße je Session -> KV-Cache und Scratch nur so groß (Gufo legt alles in
    // CreateSession nach max_context an); Snapshots sind kontextunabhängig (Geometrie ohne max_context), passen also
    // zwischen großen und kleinen Sessions, solange die Position in den Kontext passt (sonst Fehler beim LOAD).
    const uint32_t c = k < a.session_contexts.size() && a.session_contexts[k] ? a.session_contexts[k] : a.context;
    if (c > a.context) {
      fprintf(stderr, "tobu-fnx: --session-contexts: Session %zu mit %u > --context %u\n", k, c, a.context);
      return 2;
    }
    S.session = model->CreateSession(mode, c, &err);
    if (c != a.context)
      fprintf(stderr, "tobu-fnx: Session %zu mit Kontext %u (%zu MiB)\n", k, c, model->SessionBytes(mode, c) >> 20);
    if (!S.session) {
      fprintf(stderr, "tobu-fnx: Session nicht angelegt: %s\n", err.c_str());
      return 1;
    }
    S.session->SetSlotId(static_cast<int32_t>(k));
    S.cfg.presence_penalty = a.presence;   // --presence-penalty bildet Gufos Server-Vorgabe nach (Vergleiche)
  }
  (void)model->UseLoopT(loop_def);
  if (loop_slots > 0)
    fprintf(stderr, "tobu-fnx: Looped-Slots %zu..%zu (T bis %u, Vorgabe %u)\n", sl.size() - loop_slots, sl.size() - 1,
            loop_max, loop_def);
  std::map<int32_t, uint32_t> snap_t;   // T der Snapshots je Speicherplatz (SAVE/SYNCCP), für LOAD
  int32_t cur = 0;
  fprintf(stderr, "tobu-fnx: bereit in %.1f s (vocab %u, context %u, mtp %d, sessions %zu)\n", us_since(t_load) / 1e6,
          model->VocabSize(), a.context, model->HasMtp() ? 1 : 0, sl.size());
  fprintf(stderr, "tobu-fnx: effective_config=%s\n", model->EffectiveConfigJson().c_str());
  auto make_sampler_for = [&](Slot& S, std::span<const int32_t> prompt) {
    auto c = S.cfg;
    c.constraint = S.constraint;
    if (S.thinking && S.think_budget >= 0) c.reasoning_budget = make_budget(*model, S.think_budget);
    return gufo::sampling::SamplerState(c, std::span<const gufo::sampling::TokenId>(
        reinterpret_cast<const gufo::sampling::TokenId*>(prompt.data()), prompt.size()));
  };
  for (auto& S : sl) S.sampler = make_sampler_for(S, {});
// Namen der Befehle auf den aktuellen Slot binden (session, sampler, cfg, ... wie vor den Slots).
#define TOBU_BIND_SLOT(k)                                                                  \
  Slot& S_ = sl[k];                                                                         \
  auto& session = S_.session;                                                               \
  auto& sampler = S_.sampler;                                                               \
  auto& cfg = S_.cfg;                                                                       \
  auto& constraint = S_.constraint;                                                         \
  auto& think_budget = S_.think_budget;                                                     \
  auto& thinking = S_.thinking;                                                             \
  auto make_sampler = [&](std::span<const int32_t> prompt) { return make_sampler_for(S_, prompt); }; \
  (void)cfg; (void)constraint; (void)think_budget; (void)thinking;

  if (!a.ids.empty()) {  // Prüfmodus (Slot 0)
    TOBU_BIND_SLOT(0)
    std::ifstream f(a.ids);
    std::vector<int32_t> ids;
    for (int32_t t; f >> t;) ids.push_back(t);
    const auto t0 = std::chrono::steady_clock::now();
    // --splits a,b,...: Prefill in Schritten (Sync(prompt[:a]), Sync(prompt[:b]), ..., Sync(prompt)) – Prüfung, ob die
    // Aufteilung des Prefills die Ausgabe ändert.
    for (size_t pos = 0; !a.splits.empty() && pos < a.splits.size();) {
      size_t end = a.splits.find(',', pos);
      if (end == std::string::npos) end = a.splits.size();
      const size_t k = std::stoul(a.splits.substr(pos, end - pos));
      pos = end + 1;
      if (k == 0 || k >= ids.size()) continue;
      const auto ts = std::chrono::steady_clock::now();
      if (!session->Sync(std::span<const int32_t>(ids.data(), k), &err)) {
        fprintf(stderr, "tobu-fnx: Sync(%zu): %s\n", k, err.c_str());
        return 1;
      }
      fprintf(stderr, "tobu-fnx: Sync bis %zu: %.3f s\n", k, us_since(ts) / 1e6);
    }
    const auto t_last = std::chrono::steady_clock::now();
    const size_t from = session->Position();
    if (!session->Sync(ids, &err)) {
      fprintf(stderr, "tobu-fnx: Sync: %s\n", err.c_str());
      return 1;
    }
    if (!a.splits.empty())
      fprintf(stderr, "tobu-fnx: Rest %zu -> %zu (%zu Tokens): %.3f s (%.0f tok/s)\n", from, ids.size(),
              ids.size() - from, us_since(t_last) / 1e6, (ids.size() - from) / (us_since(t_last) / 1e6));
    const double pf = us_since(t0) / 1e6;
    sampler = make_sampler(ids);
    std::vector<int32_t> gen;
    fni::Session::DecodeResult r;
    const auto t1 = std::chrono::steady_clock::now();
    while (static_cast<long>(gen.size()) < a.n) {
      if (!step(*model, *session, sampler, static_cast<size_t>(a.n - static_cast<long>(gen.size())), &r, &err)) {
        fprintf(stderr, "tobu-fnx: DecodeStep: %s\n", err.c_str());
        return 1;
      }
      gen.insert(gen.end(), r.tokens.begin(), r.tokens.end());
      if (r.stop || r.tokens.empty()) break;
    }
    const double dc = us_since(t1) / 1e6;
    for (auto t : gen) printf("%d ", t);
    printf("\n");
    const auto& st = session->Statistics();
    fprintf(stderr, "tobu-fnx: prompt %zu, prefill %.3f s (%.0f tok/s), %zu tokens in %.3f s (%.2f tok/s), "
            "cycles %llu drafted %llu accepted %llu small_head %llu lookup %llu/%llu dflash %llu/%llu in %llu carry %llu\n", ids.size(), pf,
            ids.size() / pf, gen.size(), dc, gen.size() > 1 ? (gen.size() - 1) / dc : 0.0,
            (unsigned long long)st.cycles, (unsigned long long)st.drafted, (unsigned long long)st.accepted,
            (unsigned long long)st.small_head_cycles, (unsigned long long)st.lookup_accepted,
            (unsigned long long)st.lookup, (unsigned long long)st.dflash_accepted,
            (unsigned long long)st.dflash_drafted, (unsigned long long)st.dflash_cycles,
            (unsigned long long)st.dflash_carry_hits);
    return 0;
  }

  std::map<int32_t, std::shared_ptr<fni::SessionSnapshot>> slots;   // shared: Schreiber-Threads (PERSIST) halten mit
  tobu::Corpus corpus;                 // E4: Arbeitsstand (tobu-link) als zweite Copy-Quelle
  for (auto& S : sl) S.session->SetCorpus(&corpus);
  if (const char* cm = getenv("TOBU_FNX_CORPUS_MIN"))          // Mindestlänge Korpus-Treffer (greedy), Standard 12
    for (auto& S : sl) S.session->SetCorpusMinMatch(static_cast<size_t>(atol(cm)));
  // TOB-37 Vision: Bildspeicher (skaliert, LRU nach Bytes) und Leerlauf-Freigabe des Turms.
  namespace qv = gufo::models::qwen_iq::vision;
  const auto& encoder = model->VisionEncoder();
  struct StoredImage {
    std::shared_ptr<const gufo::core::Image> img;
    uint64_t used;
  };
  std::map<int32_t, StoredImage> images;
  uint64_t image_tick = 0;
  size_t image_bytes = 0;
  const size_t image_limit = static_cast<size_t>(getenv("TOBU_FNX_IMAGE_MB") ? atol(getenv("TOBU_FNX_IMAGE_MB")) : 64) << 20;
  const double vision_idle_s = getenv("TOBU_FNX_VISION_IDLE_S") ? atof(getenv("TOBU_FNX_VISION_IDLE_S")) : 600.0;
  auto vision_used = std::chrono::steady_clock::now();
  if (encoder) setvbuf(stdin, nullptr, _IONBF, 0);   // poll() unten sieht sonst gepufferte Befehle nicht
  // Persistenter Prefix-Speicher: einzelner geordneter Schreiber-Thread mit Byte-Budget (kein IPC-Stall,
  // keine unbegrenzten Materialisierungen, prozess-eindeutige .tmp-Dateien).
  struct PersistJob {
    std::shared_ptr<fni::SessionSnapshot> snap;
    std::span<const uint8_t> bytes;
    std::string path;
    uint64_t seq;
  };
  constexpr size_t kMaxPersistQueue = 16;
  const size_t persist_budget_bytes = []() -> size_t {
    const char* e = getenv("TOBU_FNX_PERSIST_QUEUE_MB");
    const long mb = e ? atol(e) : 1024;
    return static_cast<size_t>(std::max<long>(64, mb)) << 20;
  }();
  const size_t loadfile_max_bytes = []() -> size_t {
    const char* e = getenv("TOBU_FNX_LOADFILE_MAX_MB");
    const long mb = e ? atol(e) : 4096;
    return static_cast<size_t>(std::max<long>(64, mb)) << 20;
  }();
  const long shutdown_grace_ms = []() -> long {
    const char* e = getenv("TOBU_FNX_SHUTDOWN_GRACE_MS");
    const long ms = e ? atol(e) : 3000;
    return std::max<long>(100, ms);
  }();
  const long persist_pid = static_cast<long>(getpid());
  struct PersistDone {
    uint64_t seq;
    int32_t status;  // 1 = ok, 0 = failed, -1 = cancelled
  };
  constexpr size_t kMaxPersistDone = 512;
  std::mutex wmu;
  std::condition_variable wcv;
  std::deque<PersistJob> persist_q;
  std::deque<PersistDone> persist_done;
  size_t persist_bytes = 0;
  bool persist_busy = false;
  std::atomic<bool> persist_stop{false};
  uint64_t persist_seq = 0;
  uint64_t persist_failed = 0;
  auto record_persist_done = [&](uint64_t seq, int32_t st) {
    if (persist_done.size() >= kMaxPersistDone) persist_done.pop_front();
    persist_done.push_back({seq, st});
  };
  std::thread persist_worker([&] {
    for (;;) {
      PersistJob job;
      {
        std::unique_lock<std::mutex> g(wmu);
        wcv.wait(g, [&] { return persist_stop.load(std::memory_order_acquire) || !persist_q.empty(); });
        if (persist_stop.load(std::memory_order_acquire)) {
          for (auto& dropped : persist_q) {
            if (persist_bytes >= dropped.bytes.size()) persist_bytes -= dropped.bytes.size();
            else persist_bytes = 0;
            record_persist_done(dropped.seq, -1);
          }
          persist_q.clear();
          wcv.notify_all();
          break;
        }
        job = std::move(persist_q.front());
        persist_q.pop_front();
        persist_busy = true;
      }
      const std::string tmp =
          job.path + ".tmp." + std::to_string(persist_pid) + "." + std::to_string(job.seq);
      bool ok = false;
      bool cancelled = false;
      if (FILE* f = fopen(tmp.c_str(), "wb")) {
        const int fd = fileno(f);
        (void)fchmod(fd, 0600);           // Zustände aus Kunden-Prompts: nur der Besitzer
        ok = true;
        constexpr size_t kWriteChunk = 4u << 20;
        size_t off = 0;
        while (off < job.bytes.size()) {
          if (persist_stop.load(std::memory_order_acquire)) {
            cancelled = true;
            ok = false;
            break;
          }
          const size_t nbytes = std::min(kWriteChunk, job.bytes.size() - off);
          if (fwrite(job.bytes.data() + off, 1, nbytes, f) != nbytes) {
            ok = false;
            break;
          }
          off += nbytes;
        }
        if (ok) {
          ok = (fflush(f) == 0) && ok;
          ok = (fsync(fd) == 0) && ok;
          (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // Page-Cache freigeben (UMA)
        }
        ok = (fclose(f) == 0) && ok;
      }
      if (ok && !persist_stop.load(std::memory_order_acquire)) {
        ok = rename(tmp.c_str(), job.path.c_str()) == 0;
      } else if (ok) {
        cancelled = true;
        ok = false;
      }
      if (!ok) {
        if (!cancelled)
          fprintf(stderr, "tobu-fnx: PERSIST %s: Schreiben fehlgeschlagen\n", job.path.c_str());
        remove(tmp.c_str());
      }
      const size_t done_bytes = job.bytes.size();
      const uint64_t done_seq = job.seq;
      job.snap.reset();
      {
        std::lock_guard<std::mutex> g(wmu);
        if (!ok && !cancelled) ++persist_failed;
        record_persist_done(done_seq, ok ? 1 : (cancelled ? -1 : 0));
        persist_bytes = persist_bytes >= done_bytes ? (persist_bytes - done_bytes) : 0;
        persist_busy = false;
        wcv.notify_all();
      }
    }
  });
  const bool save_borrowed = [] {
    const char* e = getenv("TOBU_FNX_SAVE_BORROWED");
    return e == nullptr || strcmp(e, "0") != 0;
  }();
  auto path_of = [&](const int32_t* w, int32_t nw) -> std::string {
    if (nw < 1 || w[0] < 0 || static_cast<int64_t>(w[0]) > 4 * static_cast<int64_t>(nw - 1)) return {};
    return std::string(reinterpret_cast<const char*>(w + 1), static_cast<size_t>(w[0]));
  };
  std::vector<int32_t> in, out;
  for (;;) {
    while (encoder && encoder->ResidentBytes() > 0) {   // Turm in der GPU: im Leerlauf nach vision_idle_s freigeben
      const double idle = std::chrono::duration<double>(std::chrono::steady_clock::now() - vision_used).count();
      if (idle >= vision_idle_s) {
        encoder->Release();
        fprintf(stderr, "tobu-fnx: Vision-Turm freigegeben (%.0f s ohne Bild)\n", idle);
        break;
      }
      pollfd pf{0, POLLIN, 0};
      const int ms = static_cast<int>(std::min(60.0, vision_idle_s - idle + 0.5) * 1000);
      if (poll(&pf, 1, ms) != 0) break;              // Befehl da (oder Fehler): normal lesen
    }
    int32_t h[2];
    if (!rd(h, 8)) break;
    const int32_t cmd = h[0], n = h[1];
    in.assign(n > 0 ? n : 0, 0);
    if (n > 0 && !rd(in.data(), 4 * static_cast<size_t>(n))) break;
    out.clear();
    err.clear();
    tobu::crash::BeginCommand(cmd, cmd == 15 ? -1 : cur, n);
    TOBU_BIND_SLOT(cur)
    // T des Slots für alle Rechenbefehle (STEPB schaltet je Slot selbst); T 1 ohne Adapter: nichts zu tun.
    auto loop_sync = [&] {   // vor SYNC/SYNCCP: hat die Anfrage ein anderes T als der Zustand -> von vorn
      if (S_.loop_t != S_.want_t) {
        if (session->Position() > 0) session->Reset();
        S_.loop_t = S_.want_t;
      }
      (void)model->UseLoopT(S_.loop_t);
    };
    if (cmd != 15 && S_.loop_t >= 1) (void)model->UseLoopT(S_.loop_t);
    switch (cmd) {
      case 14: {
        // SELECT k: Slot für die folgenden Befehle -> Position des Slots
        if (n < 1 || in[0] < 0 || in[0] >= static_cast<int32_t>(sl.size())) {
          reply(-1, nullptr, 0);
          break;
        }
        cur = in[0];
        const int32_t p = static_cast<int32_t>(sl[cur].session->Position());
        reply(0, &p, 1);
      } break;
      case 0: {
        // INFO -> [0..4] vocab, ctx, has_mtp, eos, pos; [5..8] state_id (16 B);
        // [9] capabilities (bit0=scoped CORPUS_DROP, bit1=per-job PERSIST seq/outcomes, bit2=exact snap header meta,
        //                   bit3=EFFECTIVE_CONFIG cmd 27);
        // [10] sizeof(SessionSnapshotHeader); [11] offsetof(SessionSnapshotHeader, image_identity_bytes).
        constexpr int32_t kTobuCaps = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3);
        int32_t d[12] = {static_cast<int32_t>(model->VocabSize()), static_cast<int32_t>(a.context),
                         model->HasMtp() ? 1 : 0, model->EosToken(), static_cast<int32_t>(session->Position()),
                         0, 0, 0, 0, kTobuCaps,
                         static_cast<int32_t>(fni::Session::SnapshotHeaderSize()),
                         static_cast<int32_t>(fni::Session::SnapshotImageIdOffset())};
        std::memcpy(d + 5, kTobuStateId, 16);
        // TOB-88: mit Looped Layers rechnen Zustände anders (Plan, Adapter) -> eigene state_id, damit der Server
        // keine SSD-Snapshots des Normalbetriebs lädt (und beim Verwerfen löscht). Ohne Plan unverändert.
        if (const uint64_t tag = model->LoopTag(); tag != 0) {
          uint64_t id[2];
          std::memcpy(id, kTobuStateId, 16);
          id[0] ^= tag;
          id[1] ^= 0x504f4f4c38384254ULL;   // "TB88LOOP"
          std::memcpy(d + 5, id, 16);
        }
        reply(0, d, 12);
      } break;
      case 1:
        session->Reset();
        session->ConfigureVision(nullptr);   // Bild-Layout gehört zum alten Prompt (M-RoPE-Positionen)
        S_.loop_t = S_.want_t;
        sampler = make_sampler({});
        reply(0, nullptr, 0);
        break;
      case 2: {
        const auto t0 = std::chrono::steady_clock::now();
        loop_sync();
        if (!session->Sync(in, &err)) {
          fprintf(stderr, "tobu-fnx: Sync: %s\n", err.c_str());
          tobu::crash::FatalIfHip(err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        sampler = make_sampler(in);
        int32_t d[2] = {static_cast<int32_t>(session->Position()), us_since(t0)};
        reply(0, d, 2);
      } break;
      case 3: {
        const auto t0 = std::chrono::steady_clock::now();
        const auto before = session->Statistics();
        fni::Session::DecodeResult r;
        bool ok = false;
        try {
          ok = n >= 1 && in[0] >= 1 && step(*model, *session, sampler, static_cast<size_t>(in[0]), &r, &err);
        } catch (const std::exception& e) {
          err = e.what();
        }
        if (!ok) {
          fprintf(stderr, "tobu-fnx: DecodeStep: %s\n", err.c_str());
          tobu::crash::FatalIfHip(err.c_str());
          reply(-2, nullptr, 0);
          break;
        }

        const auto& st = session->Statistics();
        out.push_back(r.stop ? 1 : 0);
        out.push_back(static_cast<int32_t>(r.tokens.size()));
        out.insert(out.end(), r.tokens.begin(), r.tokens.end());
        out.push_back(static_cast<int32_t>(st.cycles - before.cycles));
        out.push_back(static_cast<int32_t>(st.drafted - before.drafted));
        out.push_back(static_cast<int32_t>(st.accepted - before.accepted));
        out.push_back(us_since(t0));
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 4: {
        if (n < 1 || in[0] < 0 || static_cast<uint32_t>(in[0]) >= model->VocabSize()) {
          reply(-1, nullptr, 0);
          break;
        }
        auto next_sampler = sampler;
        try {
          next_sampler.Accept(static_cast<gufo::sampling::TokenId>(in[0]));   // wirft bei verbotenem Token (Grammatik)
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: EVAL %d: %s\n", in[0], e.what());
          reply(-4, nullptr, 0);
          break;
        }
        if (!session->Evaluate(in[0], &err)) {
          fprintf(stderr, "tobu-fnx: Evaluate: %s\n", err.c_str());
          tobu::crash::FatalIfHip(err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        sampler = std::move(next_sampler);
        const int32_t p = static_cast<int32_t>(session->Position());
        reply(0, &p, 1);
      } break;
      case 5: {
        const auto lg = session->Logits();
        if (lg.empty()) {
          reply(-1, nullptr, 0);
          break;
        }
        reply_bytes(0, lg.data(), lg.size() * 4);
      } break;
      case 6: {
        const int32_t s = n > 0 ? in[0] : 0;
        const auto smode = save_borrowed ? fni::Session::SnapshotMode::kBorrowed
                                         : fni::Session::SnapshotMode::kMaterialized;
        auto snap = session->SaveSnapshot(&err, smode);
        if (!snap) {
          fprintf(stderr, "tobu-fnx: SaveSnapshot: %s\n", err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        const uint64_t bytes = snap->SizeBytes();
        slots[s] = std::move(snap);
        snap_t[s] = S_.loop_t;
        int32_t d[2] = {static_cast<int32_t>(bytes & 0x7fffffff), static_cast<int32_t>(bytes >> 31)};
        reply(0, d, 2);
      } break;
      case 7: {
        const int32_t s = n > 0 ? in[0] : 0;
        auto it = slots.find(s);
        const auto st_it = snap_t.find(s);
        const uint32_t lt = st_it == snap_t.end() ? loop_def : st_it->second;
        if (lt > S_.cap) {   // Snapshot mit mehr Wiederholungs-Zuständen, als der Slot hat
          fprintf(stderr, "tobu-fnx: RestoreSnapshot: Snapshot T %u > Slot-Kapazität %u\n", lt, S_.cap);
          reply(-2, nullptr, 0);
          break;
        }
        if (it == slots.end() || !session->RestoreSnapshot(*it->second, &err)) {
          fprintf(stderr, "tobu-fnx: RestoreSnapshot: %s\n", err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        S_.loop_t = lt;
        const int32_t p = static_cast<int32_t>(session->Position());
        reply(0, &p, 1);
      } break;
      case 8:
        slots.erase(n > 0 ? in[0] : 0);
        snap_t.erase(n > 0 ? in[0] : 0);
        reply(0, nullptr, 0);
        break;
      case 12: {
        // CORPUS_SET id, tokens... : Dokument des Arbeitsstands setzen/ersetzen -> Dokumente, Tokens gesamt
        if (n < 1) {
          reply(-1, nullptr, 0);
          break;
        }
        corpus.Set(in[0], std::vector<int32_t>(in.begin() + 1, in.end()));
        const int32_t d[2] = {static_cast<int32_t>(corpus.documents()), static_cast<int32_t>(corpus.tokens())};
        reply(0, d, 2);
      } break;
      case 13: {
        // CORPUS_DROP: exakte Stelligkeit erzwingen (nie still auf globales Clear durchfallen!):
        //   (-2, scope) -> kompletter Mandanten-Bucket [kStoreBase + scope*stride, +stride)
        //   (-1)        -> gesamter Korpus
        //   (did >= 0)  -> einzelnes Dokument
        if (n == 2 && in[0] == -2) {
          const int32_t scope = in[1];
          constexpr int32_t kMaxScopes = 1 << 14;
          if (scope < 0 || scope >= kMaxScopes) {
            reply(-1, nullptr, 0);
            break;
          }
          const int32_t lo = tobu::Corpus::kStoreBase + scope * tobu::Corpus::kStoreBucketStride;
          const int32_t hi = lo + tobu::Corpus::kStoreBucketStride;
          (void)corpus.DropRange(lo, hi);
        } else if (n == 1 && in[0] == -1) {
          corpus.Clear();
        } else if (n == 1 && in[0] >= 0) {
          corpus.Drop(in[0]);
        } else {
          reply(-1, nullptr, 0);
          break;
        }
        const int32_t d[2] = {static_cast<int32_t>(corpus.documents()), static_cast<int32_t>(corpus.tokens())};
        reply(0, d, 2);
      } break;
      case 11: {
        // PEEK -> token: das Token, das die nächste Runde als erstes wählen wird (Sampler-Kopie über die aktuellen
        // Logits, mit Grammatik/Denk-Budget/Strafen), ohne es einzuspeisen – erstes Token sofort nach dem Prefill.
        const auto lg = session->Logits();
        if (lg.empty()) {
          reply(-1, nullptr, 0);
          break;
        }
        try {
          auto copy = sampler;
          const int32_t t = static_cast<int32_t>(copy.Sample(lg));
          reply(0, &t, 1);
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: PEEK: %s\n", e.what());
          reply(-4, nullptr, 0);
        }
      } break;
      case 10: {
        // CONFIG len, utf8-JSON in int32-Wörtern: {"tools":[...]|null,"tool_choice":...,"parallel":bool,
        // "thinking":bool,"think_budget":N|-1,"temperature","top_p","top_k","min_p","presence_penalty",
        // "frequency_penalty","repeat_penalty","seed","ban_scripts":["cjk"],"json_schema":{…}} – gilt für folgende SYNC/SYNCCP
        // (Sampler je Anfrage). ban_scripts: harte Sperre im Sampler (SamplingConfig::banned), fehlt/leer = keine.
        const int32_t len = n > 0 ? in[0] : -1;
        if (len < 0 || 4 * static_cast<int64_t>(n - 1) < len) {
          reply(-1, nullptr, 0);
          break;
        }
        try {
          const std::string text(reinterpret_cast<const char*>(in.data() + 1), static_cast<size_t>(len));
          const auto j = gufo::json::parse(text);
          gufo::sampling::SamplingConfig c;
          c.temperature = static_cast<float>(j.member_double("temperature", 0.0));
          c.top_p = static_cast<float>(j.member_double("top_p", 1.0));
          c.top_k = static_cast<std::int32_t>(j.member_double("top_k", 0.0));
          c.min_p = static_cast<float>(j.member_double("min_p", 0.0));
          c.presence_penalty = static_cast<float>(j.member_double("presence_penalty", a.presence));
          c.frequency_penalty = static_cast<float>(j.member_double("frequency_penalty", 0.0));
          c.repeat_penalty = static_cast<float>(j.member_double("repeat_penalty", 1.0));
          c.seed = static_cast<std::int64_t>(j.member_double("seed", -1.0));
          c.banned = banned_for(*model, j.find("ban_scripts"));
          c.Validate();
          thinking = j.find("thinking") != nullptr && j.find("thinking")->as_bool();
          think_budget = static_cast<int32_t>(j.member_double("think_budget", -1.0));
          // Looped-Adapter: T dieser Anfrage (fehlt -> Vorgabe TOBU_FNX_LOOP_T). Wirkt beim nächsten SYNC/SYNCCP.
          const int32_t lt = static_cast<int32_t>(j.member_double("loop_t", static_cast<double>(loop_def)));
          if (lt < 1 || static_cast<uint32_t>(lt) > S_.cap)
            throw std::invalid_argument("loop_t " + std::to_string(lt) + " > Slot-Kapazität " + std::to_string(S_.cap));
          S_.want_t = static_cast<uint32_t>(lt);
          constraint.reset();
          const auto* tools = j.find("tools");
          const auto* schema = j.find("json_schema");
          if ((tools != nullptr && tools->is_array() && !tools->empty()) || (schema != nullptr && schema->is_object())) {
            const auto* par = j.find("parallel");
            constraint = make_constraint(*model, tools, j.find("tool_choice"), par == nullptr || par->as_bool(),
                                         thinking, schema, &err);
            if (!err.empty()) throw std::invalid_argument(err);
          }
          // Response-Store Mandanten-/Client-Scope (-1 = deaktiviert, >= 0 = isolierter Bucket)
          if (const auto* ss = j.find("store_scope"); ss != nullptr && ss->is_number()) {
            const auto sc = static_cast<int64_t>(ss->as_double());
            session->SetStoreScope(sc >= 0 && sc < 16384 ? static_cast<int32_t>(sc) : -1);
          } else {
            session->SetStoreScope(0);
          }
          // Qwen-XML Tool-Hint-Dokument für SuffixDecoding (Standard aktiv, TOBU_FNX_SUFFIX=0 schaltet ab): nur aktive Werkzeuge des Slots
          if (cur >= 0 && cur < tobu::Corpus::kMaxSlots) {
            const int32_t hint_id = tobu::Corpus::kToolBase + cur;
            if (const char* se = std::getenv("TOBU_FNX_SUFFIX");
                (se == nullptr || std::strcmp(se, "0") != 0) &&
                tools != nullptr && tools->is_array() && !tools->empty()) {
              std::string skel;
              for (const auto& t : tools->items()) {
                if (!t.is_object()) continue;
                const auto* fn = t.find("function");
                if (fn == nullptr || !fn->is_object()) continue;
                const std::string name = fn->member_str("name");
                if (name.empty()) continue;
                skel += "<tool_call>\n<function=" + name + ">\n";
                if (const auto* params = fn->find("parameters"); params != nullptr && params->is_object()) {
                  if (const auto* props = params->find("properties"); props != nullptr && props->is_object()) {
                    for (const auto& [pname, _] : props->members()) {
                      skel += "<parameter=" + pname + ">\n\n</parameter>\n";
                    }
                  }
                }
                skel += "</function>\n</tool_call>\n";
              }
              auto hint_toks = model->Tokenize(skel);
              if (!hint_toks.empty()) corpus.Set(hint_id, std::move(hint_toks));
              else corpus.Drop(hint_id);
            } else {
              corpus.Drop(hint_id);
            }
          }
          std::vector<int32_t> seed;
          if (const auto* sv = j.find("draft_vocab_seed"); sv != nullptr && sv->is_array()) {
            const auto vocab = static_cast<int64_t>(model->VocabSize());
            for (const auto& item : sv->items()) {
              if (!item.is_number()) continue;
              const auto id = static_cast<int64_t>(item.as_double());
              if (id >= 0 && id < vocab) {
                seed.push_back(static_cast<int32_t>(id));
                if (seed.size() >= 256) break;
              }
            }
          }
          session->SetDraftVocabSeed(std::move(seed));
          cfg = c;
          reply(0, nullptr, 0);
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: CONFIG: %s\n", e.what());
          reply(-3, nullptr, 0);
        }
      } break;
      case 9: {
        // SYNCCP nb, b[nb], slot[nb], ids... : Prompt einspeisen (wie SYNC) und an den Grenzen b (Positionen im Prompt,
        // aufsteigend, hinter dem Zustand) Checkpoints im selben Durchgang festhalten (Gufo SyncThrough, In-Pass-
        // Checkpoints: dieselbe Rechnung wie ohne). Antwort: position, us, bytes[nb] (0 = nicht festgehalten).
        const int32_t nb = n > 0 ? in[0] : -1;
        if (nb < 1 || n < 1 + 2 * nb + 1) {
          reply(-1, nullptr, 0);
          break;
        }
        std::vector<uint32_t> bounds(in.begin() + 1, in.begin() + 1 + nb);
        std::vector<int32_t> slot_ids(in.begin() + 1 + nb, in.begin() + 1 + 2 * nb);
        std::span<const int32_t> prompt(in.data() + 1 + 2 * nb, in.size() - 1 - 2 * nb);
        std::vector<std::unique_ptr<fni::SessionSnapshot>> cps;
        const auto t0 = std::chrono::steady_clock::now();
        loop_sync();
        if (!session->SyncThrough(prompt, bounds, &cps, &err)) {
          fprintf(stderr, "tobu-fnx: SyncThrough: %s\n", err.c_str());
          tobu::crash::FatalIfHip(err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        sampler = make_sampler(prompt);
        out.push_back(static_cast<int32_t>(session->Position()));
        out.push_back(us_since(t0));
        for (int32_t i = 0; i < nb; ++i) {
          int32_t mb = 0;
          if (i < static_cast<int32_t>(cps.size()) && cps[i]) {
            if (!save_borrowed) {
              try {
                (void)cps[i]->bytes();
              } catch (const std::exception& e) {
                fprintf(stderr, "tobu-fnx: SYNCCP materialize: %s\n", e.what());
                cps[i].reset();
              }
            }
          }
          if (i < static_cast<int32_t>(cps.size()) && cps[i]) {
            mb = static_cast<int32_t>((session->PrefillCheckpointBytes(bounds[i]) + (1u << 20) - 1) >> 20);
            slots[slot_ids[i]] = std::move(cps[i]);
            snap_t[slot_ids[i]] = S_.loop_t;
          }
          out.push_back(mb);  // MiB, 0 = nicht festgehalten
        }
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 15: {
        // STEPB k, (slot, max_tokens)[k]: eine Runde für mehrere Slots gleichzeitig (S2, gebündelter Decode). Dieselben
        // Wege wie step(): MTP (max_tokens > 1) -> DecodeBatch auf Sampler-Kopien, sonst Gufos Basisweg mit
        // EvaluateBatch. Gufo prüft Bündel gegen Einzelaufrufe exakt (Logits, Tokens; session_test.cpp).
        const int32_t k = n > 0 ? in[0] : 0;
        bool bad = k < 1 || k > 8 || n != 1 + 2 * k;
        for (int32_t i = 0; !bad && i < k; ++i) {
          const int32_t s = in[1 + 2 * i];
          bad = s < 0 || s >= static_cast<int32_t>(sl.size()) || in[2 + 2 * i] < 1;
          for (int32_t j = 0; !bad && j < i; ++j) bad = in[1 + 2 * j] == s;
        }
        if (bad) {
          reply(-1, nullptr, 0);
          break;
        }
        const auto t0 = std::chrono::steady_clock::now();
        struct Item {
          int32_t slot;
          size_t max_tokens;
          bool mtp;
          fni::Session::DecodeResult r;
          fni::Session::SpeculativeStats before;
          fni::Session::BatchOutcome outcome;
          std::optional<gufo::sampling::SamplerState> working;
          bool solo{false};   // Looped-Adapter: anderes T als die Vorgabe -> eigene Runde nach dem Bündel
        };
        std::vector<Item> it(static_cast<size_t>(k));
        std::vector<fni::Session::DecodeRequest> dec;
        std::vector<fni::Session::AdvanceRequest> adv;
        for (int32_t i = 0; i < k; ++i) {
          Item& x = it[i];
          x.slot = in[1 + 2 * i];
          x.max_tokens = static_cast<size_t>(in[2 + 2 * i]);
          Slot& S = sl[x.slot];
          x.before = S.session->Statistics();
          x.solo = S.loop_t != loop_def;
          if (x.solo) { x.mtp = false; continue; }
          x.mtp = model->HasMtp() && x.max_tokens > 1;
          if (x.mtp) {
            x.working.emplace(S.sampler);   // Kopie wie step(): DecodeStep nimmt die Tokens selbst auf
            dec.push_back({S.session.get(), x.max_tokens, &*x.working, &x.r, true, &x.outcome});
            continue;
          }
          const auto logits = S.session->Logits();
          if (logits.empty()) {
            x.outcome.error = "keine Logits";
            continue;
          }
          const auto token = static_cast<std::int32_t>(S.sampler.Sample(logits));
          x.r.tokens.push_back(token);
          if (model->IsStopToken(token)) {
            x.r.stop = true;
            x.outcome.completed = true;
            continue;
          }
          S.sampler.Accept(static_cast<gufo::sampling::TokenId>(token));
          adv.push_back({S.session.get(), token, &x.outcome});
        }
        try {
          (void)model->UseLoopT(loop_def);
          if (!dec.empty() && !fni::Session::DecodeBatch(dec, &err))
            fprintf(stderr, "tobu-fnx: DecodeBatch: %s\n", err.c_str());
          if (!adv.empty() && !fni::Session::EvaluateBatch(adv, &err))
            fprintf(stderr, "tobu-fnx: EvaluateBatch: %s\n", err.c_str());
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: STEPB: %s\n", e.what());
        }
        // Looped-Slots mit eigenem T: je eine Runde wie STEP (die Vorgabe-Slots bleiben gebündelt und unverändert)
        for (auto& x : it) {
          if (!x.solo) continue;
          Slot& S = sl[x.slot];
          std::string e2;
          try {
            (void)model->UseLoopT(S.loop_t);
            x.outcome.completed = step(*model, *S.session, S.sampler, x.max_tokens, &x.r, &e2);
          } catch (const std::exception& e) {
            e2 = e.what();
          }
          if (!x.outcome.completed) x.outcome.error = e2;
        }
        (void)model->UseLoopT(loop_def);
        for (auto& x : it) {
          Slot& S = sl[x.slot];
          if (x.mtp && x.outcome.completed) S.sampler = std::move(*x.working);
          const auto& st = S.session->Statistics();
          out.push_back(x.outcome.completed ? 0 : -2);
          out.push_back(x.r.stop ? 1 : 0);
          out.push_back(static_cast<int32_t>(x.r.tokens.size()));
          out.insert(out.end(), x.r.tokens.begin(), x.r.tokens.end());
          out.push_back(static_cast<int32_t>(st.cycles - x.before.cycles));
          out.push_back(static_cast<int32_t>(st.drafted - x.before.drafted));
          out.push_back(static_cast<int32_t>(st.accepted - x.before.accepted));
          if (!x.outcome.completed) {
            fprintf(stderr, "tobu-fnx: STEPB Slot %d: %s\n", x.slot, x.outcome.error.c_str());
            tobu::crash::FatalIfHip(x.outcome.error.c_str());
          }
        }
        out.push_back(us_since(t0));
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 17:
      case 28:
      case 30: {  // 30 = TEACH_CONT (keep snapshot; 27 = EFFECTIVE_CONFIG), 28 = TEACH_KL (cold + trunk_y)
        const bool keep_prefix = (cmd == 30);
        const bool want_ty = (cmd == 28);
        const bool stage_b = n > 0 && in[0] < 0;
        const int32_t ns = n > 0 ? (stage_b ? -in[0] : in[0]) : -1;
        if (ns < 0 || n < 1 + 2 * ns + 2) {
          reply(-1, nullptr, 0);
          break;
        }
        tobu::TeachSink sink;
        sink.stage_b = stage_b;
        sink.want_ty = want_ty;
        for (int32_t i = 0; i < ns; ++i)
          sink.spans.emplace_back(static_cast<uint32_t>(in[1 + 2 * i]), static_cast<uint32_t>(in[2 + 2 * i]));
        std::span<const int32_t> prompt(in.data() + 1 + 2 * ns, in.size() - 1 - 2 * ns);
        if (!keep_prefix) session->Reset();
        fni::Model::SetTeach(&sink);
        const bool ok = session->Sync(prompt, &err);
        fni::Model::SetTeach(nullptr);
        session->Reset();
        sampler = make_sampler({});
        if (!ok) {
          fprintf(stderr, "tobu-fnx: TEACH: %s\n", err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        const size_t rows = sink.pos.size();
        const int32_t hc = rows ? static_cast<int32_t>(sink.r.size() / rows) : 0;
        const int32_t hid = rows ? static_cast<int32_t>(sink.y.size() / rows) : 0;
        if (stage_b && (sink.a.size() != rows * hc || sink.m.size() != rows * hid || sink.o.size() != rows * hid)) {
          fprintf(stderr, "tobu-fnx: TEACH Stufe B: Zeilenzahl passt nicht (%zu/%zu/%zu für %zu)\n", sink.a.size(),
                  sink.m.size(), sink.o.size(), rows);
          reply(-2, nullptr, 0);
          break;
        }
        if (want_ty && sink.ty.size() != rows * hid) {
          fprintf(stderr, "tobu-fnx: TEACH_KL: ty Zeilenzahl passt nicht (%zu für %zu)\n", sink.ty.size(), rows);
          reply(-2, nullptr, 0);
          break;
        }
        std::vector<uint8_t> buf(12 + 4 * rows);
        const int32_t head[3] = {static_cast<int32_t>(rows), hc, hid};
        std::memcpy(buf.data(), head, 12);
        std::memcpy(buf.data() + 12, sink.pos.data(), 4 * rows);
        for (const auto* v : {&sink.r, &sink.y, &sink.a, &sink.m, &sink.o, &sink.ty}) {
          const auto* p = reinterpret_cast<const uint8_t*>(v->data());
          buf.insert(buf.end(), p, p + 2 * v->size());
        }
        buf.resize((buf.size() + 3) / 4 * 4);
        reply_bytes(0, buf.data(), buf.size());
      } break;
      case 18: {
        if (n < 2) {
          reply(-1, nullptr, 0);
          break;
        }
        session->Reset();
        std::vector<int32_t> lp_bits, hit;
        bool ok = session->Sync(std::span<const int32_t>(in.data(), 1), &err);
        for (int32_t i = 1; ok && i < n; ++i) {
          const auto lg = session->Logits();
          if (in[i] < 0 || static_cast<std::size_t>(in[i]) >= lg.size()) {
            err = "token id out of range";
            ok = false;
            break;
          }
          float mx = -INFINITY;
          std::size_t am = 0;
          for (std::size_t v = 0; v < lg.size(); ++v)
            if (lg[v] > mx) { mx = lg[v]; am = v; }
          double z = 0.0;
          for (float v : lg) z += std::exp(static_cast<double>(v - mx));
          const float lp = static_cast<float>(static_cast<double>(lg[static_cast<std::size_t>(in[i])] - mx) - std::log(z));
          int32_t b;
          std::memcpy(&b, &lp, 4);
          lp_bits.push_back(b);
          hit.push_back(static_cast<int32_t>(am) == in[i] ? 1 : 0);
          if (i + 1 < n) ok = session->Evaluate(in[i], &err);
        }
        session->Reset();
        sampler = make_sampler({});
        if (!ok) {
          fprintf(stderr, "tobu-fnx: SCORE: %s\n", err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        out = lp_bits;
        out.insert(out.end(), hit.begin(), hit.end());
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 16: {
        std::vector<uint32_t> u;
        uint32_t layers = 0;
        if (!model->ExpertUsage(&u, &layers, n >= 1 && in[0] != 0, &err)) {
          fprintf(stderr, "tobu-fnx: USAGE: %s\n", err.c_str());
          reply(-2, nullptr, 0);
          break;
        }
        out.push_back(u.empty() ? 0 : static_cast<int32_t>(layers));
        out.push_back(u.empty() ? 0 : static_cast<int32_t>(u.size() / 3 / layers));
        for (auto v : u) out.push_back(static_cast<int32_t>(v));
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 19: {
        // IMAGE id, detail, w, h, max_pixels, rgb... -> gh, gw, tokens, sha256[8]
        if (n < 5 || in[2] <= 0 || in[3] <= 0 ||
            static_cast<uint64_t>(n - 5) * 4 < static_cast<uint64_t>(in[2]) * static_cast<uint64_t>(in[3]) * 3) {
          reply(-1, nullptr, 0);
          break;
        }
        if (!encoder) {
          fprintf(stderr, "tobu-fnx: IMAGE ohne Vision-Turm (--mmproj fehlt)\n");
          reply(-3, nullptr, 0);
          break;
        }
        try {
          gufo::core::Image raw;
          raw.width = static_cast<uint32_t>(in[2]);
          raw.height = static_cast<uint32_t>(in[3]);
          const auto* px = reinterpret_cast<const uint8_t*>(in.data() + 5);
          raw.pixels.assign(px, px + static_cast<size_t>(raw.width) * raw.height * 3);
          auto img = std::make_shared<const gufo::core::Image>(qv::ResizeImage(
              raw, in[1] == 1 ? gufo::tokenization_iq::ChatMessage::ImageDetail::kLow
                              : gufo::tokenization_iq::ChatMessage::ImageDetail::kAuto,
              in[4] > 0 ? static_cast<uint32_t>(in[4]) : 16777216u));
          gufo::crypto::Sha256Hasher hs;
          hs.Update(img->pixels);
          const auto dg = hs.Finish();
          if (auto it = images.find(in[0]); it != images.end()) {
            image_bytes -= it->second.img->pixels.size();
            images.erase(it);
          }
          image_bytes += img->pixels.size();
          images[in[0]] = {img, ++image_tick};
          while (image_bytes > image_limit && images.size() > 1) {   // LRU, das neue Bild bleibt
            auto old = images.end();
            for (auto it = images.begin(); it != images.end(); ++it)
              if (it->first != in[0] && (old == images.end() || it->second.used < old->second.used)) old = it;
            if (old == images.end()) break;
            image_bytes -= old->second.img->pixels.size();
            images.erase(old);
          }
          const int32_t gh = static_cast<int32_t>(img->height / 32), gw = static_cast<int32_t>(img->width / 32);
          out = {gh, gw, gh * gw};
          for (int i = 0; i < 8; ++i) {
            int32_t w;
            memcpy(&w, dg.data() + 4 * i, 4);
            out.push_back(w);
          }
          reply(0, out.data(), static_cast<int32_t>(out.size()));
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: IMAGE: %s\n", e.what());
          reply(-2, nullptr, 0);
        }
      } break;
      case 20: {
        // VPROMPT k, (id, offset)[k] -> prefix_length, delta
        if (n < 1 || in[0] < 0 || n < 1 + 2 * in[0]) {
          reply(-1, nullptr, 0);
          break;
        }
        try {
          if (in[0] == 0) {
            session->ConfigureVision(nullptr);
            int32_t d[2] = {0, 0};
            reply(0, d, 2);
            break;
          }
          if (!encoder) {
            reply(-3, nullptr, 0);
            break;
          }
          std::vector<qv::PlacedImage> placed;
          bool missing = false;
          for (int32_t i = 0; i < in[0]; ++i) {
            auto it = images.find(in[1 + 2 * i]);
            if (it == images.end() || in[2 + 2 * i] < 0) {
              missing = true;
              break;
            }
            it->second.used = ++image_tick;
            placed.push_back({it->second.img, static_cast<uint32_t>(in[2 + 2 * i])});
          }
          if (missing) {
            fprintf(stderr, "tobu-fnx: VPROMPT: Bild fehlt im Bildspeicher\n");
            reply(-4, nullptr, 0);
            break;
          }
          auto prompt = std::make_shared<const qv::Prompt>(qv::BuildPrompt(placed, encoder->identity(), session->ContextSize()));
          const int32_t d[2] = {static_cast<int32_t>(prompt->rope.PrefixLength()), prompt->rope.Delta()};
          session->ConfigureVision(std::move(prompt));
          reply(0, d, 2);
        } catch (const std::exception& e) {
          fprintf(stderr, "tobu-fnx: VPROMPT: %s\n", e.what());
          reply(-2, nullptr, 0);
        }
      } break;
      case 21: {
        // IMAGE_DROP id (-1 alle) -> verbleibende Bilder
        if (n >= 1 && in[0] == -1) {
          images.clear();
          image_bytes = 0;
        } else if (n >= 1) {
          if (auto it = images.find(in[0]); it != images.end()) {
            image_bytes -= it->second.img->pixels.size();
            images.erase(it);
          }
        }
        const int32_t left = static_cast<int32_t>(images.size());
        reply(0, &left, 1);
      } break;
      case 22: {
        // PERSIST slot, len, path -> MiB (non-blocking: prüft Queue/Byte-Budget VOR Materialisierung; -3 = voll/zurückgestellt)
        const std::string path = n >= 2 ? path_of(in.data() + 1, n - 1) : std::string();
        auto it = n >= 2 ? slots.find(in[0]) : slots.end();
        if (path.empty() || it == slots.end()) {
          reply(-1, nullptr, 0);
          break;
        }
        std::shared_ptr<fni::SessionSnapshot> snap = it->second;
        const size_t est_bytes = static_cast<size_t>(snap->SizeBytes());
        {
          std::lock_guard<std::mutex> g(wmu);
          if (est_bytes > persist_budget_bytes) {
            reply(-4, nullptr, 0);                  // dauerhaft größer als konfiguriertes Byte-Budget (kein Retry)
            break;
          }
          if (persist_q.size() >= kMaxPersistQueue ||
              persist_bytes > persist_budget_bytes - est_bytes) {
            reply(-3, nullptr, 0);                  // vorübergehender Queue-/Budget-Druck
            break;
          }
          persist_bytes += est_bytes;
        }
        std::span<const uint8_t> bytes;
        try {
          bytes = snap->bytes();                    // materialisieren erst nach erfolgreicher Budget-Reservierung
        } catch (const std::exception& e) {
          {
            std::lock_guard<std::mutex> g(wmu);
            persist_bytes = persist_bytes >= est_bytes ? (persist_bytes - est_bytes) : 0;
          }
          fprintf(stderr, "tobu-fnx: PERSIST: %s\n", e.what());
          reply(-2, nullptr, 0);
          break;
        }
        uint64_t job_seq = 0;
        {
          std::lock_guard<std::mutex> g(wmu);
          persist_bytes = (persist_bytes >= est_bytes ? (persist_bytes - est_bytes) : 0) + bytes.size();
          job_seq = ++persist_seq;
          persist_q.push_back({std::move(snap), bytes, path, job_seq});
          wcv.notify_all();
        }
        const int32_t d[3] = {
            static_cast<int32_t>((bytes.size() + (1u << 20) - 1) >> 20),
            static_cast<int32_t>(static_cast<uint32_t>(job_seq & 0xffffffffu)),
            static_cast<int32_t>(static_cast<uint32_t>(job_seq >> 32)),
        };
        reply(0, d, 3);
      } break;
      case 23: {
        // LOADFILE len, path -> position (komplette Ausführung inkl. Pfadbau im bad_alloc-Schutz:
        // -2 = beschädigt/inkompatibel (löschen), -3 = Speichermangel (behalten),
        // -4 = Größenlimit (behalten), -5 = Slot-Kontext/Betriebsfehler (behalten))
        std::string path;
        bool ok = false;
        int32_t fail_status = -2;
        int fd = -1;
        try {
          path = path_of(in.data(), n);
          if (path.empty()) {
            err = "empty snapshot path";
            fail_status = -5;
          } else {
            fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) {
              const int oe = errno;
              err = std::strerror(oe);
              fail_status = (oe == ENOENT) ? -2 : -5;
            }
          }
          if (fd >= 0) {
            struct stat st{};
            const size_t hdr_sz = fni::Session::SnapshotHeaderSize();
            if (fstat(fd, &st) != 0) {
              const int se = errno;
              err = std::strerror(se);
              fail_status = -5;   // I/O- oder Systemfehler: Snapshot NICHT löschen
            } else if (st.st_size > 0 &&
                       static_cast<uint64_t>(st.st_size) >= hdr_sz &&
                       static_cast<uint64_t>(st.st_size) <= loadfile_max_bytes) {
              const size_t sz = static_cast<size_t>(st.st_size);
              uint8_t hdr[fni::Session::kMaxSnapshotHeaderSize];
              size_t got = 0;
              bool read_ok = true;
              int read_err = 0;
              while (got < hdr_sz) {
                const ssize_t r = read(fd, hdr + got, hdr_sz - got);
                if (r < 0) {
                  if (errno == EINTR) continue;
                  read_err = errno;
                  read_ok = false;
                  break;
                }
                if (r == 0) {
                  read_ok = false;
                  break;
                }
                got += static_cast<size_t>(r);
              }
              if (!read_ok) {
                if (read_err != 0) {
                  err = std::strerror(read_err);
                  fail_status = -5;   // Lesefehler: Datei nicht verwerfen
                } else {
                  err = "short header read";
                }
              } else {
                const auto hst = session->ValidateSnapshotHeaderStatus(
                    std::span<const uint8_t>(hdr, hdr_sz), static_cast<uint64_t>(sz), &err);
                if (hst == fni::Session::SnapshotHeaderStatus::kTooLargeForSlot) {
                  fail_status = -5;
                } else if (hst == fni::Session::SnapshotHeaderStatus::kOk) {
                  std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[sz]);
                  if (!buf) {
                    err = "out of memory";
                    fail_status = -3;
                  } else {
                    std::memcpy(buf.get(), hdr, hdr_sz);
                    while (got < sz) {
                      const ssize_t r = read(fd, buf.get() + got, sz - got);
                      if (r < 0) {
                        if (errno == EINTR) continue;
                        read_err = errno;
                        read_ok = false;
                        break;
                      }
                      if (r == 0) {
                        read_ok = false;   // Datei während des Lesens gekürzt -> sauberer Fehler statt SIGBUS
                        break;
                      }
                      got += static_cast<size_t>(r);
                    }
                    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                    close(fd);
                    fd = -1;
                    if (read_ok && got == sz) {
                      ok = session->RestoreSnapshot(std::span<const uint8_t>(buf.get(), sz), &err);
                    } else if (read_err != 0) {
                      err = std::strerror(read_err);
                      fail_status = -5;   // I/O-Fehler beim Lesen: Snapshot erhalten
                    } else {
                      err = "short read";
                    }
                  }
                }
              }
            } else {
              if (st.st_size > 0 && static_cast<uint64_t>(st.st_size) > loadfile_max_bytes) {
                err = "snapshot exceeds load limit";
                fail_status = -4;
              } else {
                err = "invalid snapshot size";
              }
            }
          }
        } catch (const std::bad_alloc&) {
          err = "out of memory";
          fail_status = -3;
          ok = false;
        }
        if (fd >= 0) close(fd);
        if (!ok) {
          fprintf(stderr, "tobu-fnx: LOADFILE %s: %s\n", path.c_str(), err.empty() ? "nicht lesbar" : err.c_str());
          reply(fail_status, nullptr, 0);
          break;
        }
        S_.loop_t = S_.cap == loop_def ? loop_def : 0;   // T der Datei unbekannt: Looped-Slot rechnet beim SYNC neu
        const int32_t p = static_cast<int32_t>(session->Position());
        reply(0, &p, 1);
      } break;
      case 25: {                          // STATS: Entwurfszähler des gewählten Slots (u64 -> lo, hi)
        const auto& st = session->Statistics();
        const uint64_t v[13] = {st.cycles, st.drafted, st.accepted, st.lookup, st.lookup_accepted, st.lookup_cycles,
                                st.corpus, st.corpus_accepted, st.corpus_cycles, st.store, st.store_accepted,
                                st.store_cycles, st.dflash_cycles};
        int32_t d[26];
        for (int i = 0; i < 13; ++i) {
          d[2 * i] = static_cast<int32_t>(static_cast<uint32_t>(v[i] & 0xffffffffu));
          d[2 * i + 1] = static_cast<int32_t>(static_cast<uint32_t>(v[i] >> 32));
        }
        reply(0, d, 26);
      } break;
      case 26: {                          // LOOP (TOB-88): Looped Layers abfragen bzw. Adapterwerte setzen
        int32_t d[6];
        const auto li = model->LoopInfo();
        for (int i = 0; i < 5; ++i) d[i] = static_cast<int32_t>(li[i]);
        d[5] = 0;
        if (n > 0) {
          std::vector<float> f(static_cast<size_t>(n));
          std::memcpy(f.data(), in.data(), 4 * static_cast<size_t>(n));
          if (!model->SetLoopAdapter(f, &err)) {
            fprintf(stderr, "tobu-fnx: LOOP: %s\n", err.c_str());
            reply(-1, nullptr, 0);
            break;
          }
          d[5] = n;
          // Zustände und Snapshots unter den alten Werten gelten nicht mehr: alle Slots leeren (wie RESET).
          for (auto& S : sl) {
            S.session->Reset();
            S.session->ConfigureVision(nullptr);
            S.vision = false;
            S.sampler = make_sampler_for(S, {});
          }
          slots.clear();
        }
        reply(0, d, 6);
      } break;
      case 24: {
        // PERSIST_WAIT [timeout_ms [, drain_outcomes]] -> remaining, failed_total [, n_done, (seq_lo, seq_hi, st)...]
        const int32_t timeout_ms = (n >= 1 && in[0] >= 0) ? in[0] : 15000;
        const bool drain = (n >= 2 && in[1] != 0);
        std::unique_lock<std::mutex> g(wmu);
        if (timeout_ms > 0) {
          (void)wcv.wait_for(g, std::chrono::milliseconds(timeout_ms),
                             [&] { return persist_q.empty() && !persist_busy; });
        }
        out.push_back(static_cast<int32_t>(persist_q.size()) + (persist_busy ? 1 : 0));
        out.push_back(static_cast<int32_t>(std::min<uint64_t>(persist_failed, 0x7fffffffULL)));
        if (drain) {
          out.push_back(static_cast<int32_t>(persist_done.size()));
          for (const auto& dn : persist_done) {
            out.push_back(static_cast<int32_t>(static_cast<uint32_t>(dn.seq & 0xffffffffu)));
            out.push_back(static_cast<int32_t>(static_cast<uint32_t>(dn.seq >> 32)));
            out.push_back(dn.status);
          }
          persist_done.clear();
        }
        reply(0, out.data(), static_cast<int32_t>(out.size()));
      } break;
      case 27: {                          // EFFECTIVE_CONFIG: aufgeloeste Laufzeit-Konfiguration als UTF-8-JSON
        std::string j = model->EffectiveConfigJson();
        while (j.size() % 4 != 0) j.push_back(' ');
        reply_bytes(0, j.data(), j.size());
      } break;
      default:
        reply(-9, nullptr, 0);
    }
    if (cmd == 1 || cmd == 7 || cmd == 23) sl[cur].vision = false;           // RESET/LOAD: Layout ohne Bilder
    if (cmd == 20) sl[cur].vision = n >= 1 && in[0] > 0;
    if (encoder && sl[cur].vision && (cmd == 2 || cmd == 9 || cmd == 20))
      vision_used = std::chrono::steady_clock::now();   // nur Prefill mit Bildern hält den Turm warm
  }
  {  // Ende: Schreiber begrenzt abbrechen/abwarten (kein unbegrenztes Blockieren bei hängendem fsync)
    std::unique_lock<std::mutex> g(wmu);
    persist_stop.store(true, std::memory_order_release);
    wcv.notify_all();
    const bool drained = wcv.wait_for(
        g, std::chrono::milliseconds(shutdown_grace_ms),
        [&] { return !persist_busy && persist_q.empty(); });
    g.unlock();
    if (persist_worker.joinable()) {
      if (drained) {
        persist_worker.join();
      } else {
        fprintf(stderr, "tobu-fnx: PERSIST-Schreiber nach %ld ms noch aktiv – Beenden ohne Warten\n",
                shutdown_grace_ms);
        fflush(stderr);
        _exit(0);
      }
    }
  }
  return 0;
}
