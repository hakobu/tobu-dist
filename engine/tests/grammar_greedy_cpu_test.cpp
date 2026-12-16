// tobu (TOB-71): Greedy mit Grammatik ohne Maske = Wahl über die volle Maske. Ohne GPU und ohne Modell: kleines Vokabular,
// zufällige Läufe durch Werkzeug-Grammatik (auto/required), Denken und geschlossenes JSON-Schema, mit Gleichständen,
// Schriften-Sperre und Strafen. Verglichen wird mit Distribution(...).best_token(), dem Weg über die Maske.
//
//   cd editions/qwen38-flash-next-gfx1151/engine && clang++ -std=c++20 -O1 -Igufo/include -Igufo -Isrc -I. \
//     tests/grammar_greedy_cpu_test.cpp gufo/src/core/sampling.cpp gufo/src/core/sampling_logit_row.cpp \
//     gufo/src/core/json_constraint.cpp gufo/src/core/json_schema_lexeme.cpp gufo/src/core/json_schema_regex.cpp \
//     -o /tmp/grammar_greedy && /tmp/grammar_greedy
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/core/json_constraint.hpp"
#include "src/core/sampling.hpp"

namespace gs = gufo::sampling;
using JC = gs::JsonConstraint;

int main() {
  std::vector<std::string> pieces;
  for (int b = 1; b < 128; ++b) pieces.emplace_back(1, static_cast<char>(b));
  for (const char* p : {"<tool_call>", "</tool_call>", "\n<function=", "write", ">\n", "<parameter=", "path", "content", "</parameter>",
                        "\n</function>\n", "</think>", "{\"", "\":", "\", \"", "\"}", "[{", "}]", "true", "12", " the", "name", "\"name\"", "</", "\n\n", "é"})
    pieces.emplace_back(p);
  const auto stop_id = static_cast<std::uint32_t>(pieces.size());
  pieces.emplace_back("<eos>");
  pieces.emplace_back("");
  auto vocab = std::make_shared<const gs::ConstraintVocabulary>(
      static_cast<std::uint32_t>(pieces.size()),
      [&](std::uint32_t i) { return gs::ConstraintVocabulary::Piece{i == stop_id ? "" : pieces[i], i == stop_id}; });
  const auto schema = gufo::json::parse(
      R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"},"l":{"type":"array","items":{"type":"boolean"}}},"required":["name","n"],"additionalProperties":false})");
  const auto args = gufo::json::parse(
      R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"n":{"type":"integer"}},"required":["path","content"]})");
  auto tools = [&](bool required, bool think) {
    std::vector<JC::Tool> t{{"write", JC::ToolParameters(args, false, JC::ToolFormat::kQwen)}};
    auto s = JC::Syntax(JC::ToolFormat::kQwen);
    s.unknown_name_escape = true;
    auto g = JC::WithTools(nullptr, std::move(t), required, true, s);
    return think ? JC::WithReasoning(g, "</think>") : g;
  };
  struct Case { const char* name; std::shared_ptr<const JC> g; };
  const std::vector<Case> cases{{"Werkzeuge auto", tools(false, false)}, {"Werkzeuge required", tools(true, false)},
                                {"Werkzeuge auto mit Denken", tools(false, true)}, {"Schema", JC::Compile(schema, false, true)}};
  int fails = 0;
  std::mt19937 rng(71);
  for (const auto& c : cases) {
    auto tc = std::make_shared<gs::TokenConstraint>();
    tc->grammar = c.g;
    tc->vocabulary = vocab;
    long steps = 0, legal = 0, bad = 0, badmask = 0;
    for (int walk = 0; walk < 120; ++walk) {
      gs::SamplingConfig cfg;
      cfg.constraint = tc;
      if (walk % 3 == 1) {
        auto ban = std::make_shared<std::vector<std::uint8_t>>(pieces.size());
        for (auto& x : *ban) x = rng() % 6 == 0;
        (*ban)[stop_id] = 0;
        cfg.banned = ban;
      }
      if (walk % 5 == 2) cfg.presence_penalty = 0.7F;
      gs::SamplerState s(cfg, {});
      auto state = c.g->Start();
      for (int i = 0; i < 60; ++i) {
        std::vector<float> l(pieces.size());
        for (auto& x : l) x = static_cast<float>(static_cast<int>(rng() % 9)) * 0.5F;  // grob: viele Gleichstände
        if (walk % 2 == 0) {  // Grammatik-nahe Läufe: ein erlaubtes Token bevorzugen
          const auto m = tc->Allowed(state);
          const auto at = rng() % m->size();
          for (std::size_t k = 0; k < m->size(); ++k)
            if ((*m)[(at + k) % m->size()]) { l[(at + k) % m->size()] = 5.0F; break; }
        }
        const auto mask = vocab->Allowed(*c.g, state);
        for (std::size_t k = 0; k < mask.size(); ++k) badmask += (mask[k] != 0) != vocab->Allows(*c.g, state, static_cast<std::uint32_t>(k));
        auto copy = s;
        gs::TokenId want{}, got{};
        bool threw = false;
        try { want = s.Distribution(l).best_token(); } catch (const std::exception&) { threw = true; }
        try { got = copy.Sample(l); if (threw) ++bad; } catch (const std::exception&) { if (!threw) ++bad; break; }
        if (threw) break;
        bad += want != got;
        legal += s.CanSelectArgmax(got, true);
        ++steps;
        if (got == stop_id) break;
        s.Accept(got);
        state = vocab->Accept(*c.g, state, got);
      }
    }
    const bool ok = bad == 0 && badmask == 0 && steps > 300;
    fails += !ok;
    std::printf("%s %s: %ld Schritte, %ld ohne Maske wählbar, %ld anders, %ld Maskenplätze anders\n", ok ? "ok    " : "FEHLER", c.name,
                steps, legal, bad, badmask);
  }
  // Phasen-Prüfung ConstraintPermissive() für DFlash2 bei Werkzeug-Grammatik und JSON-Schema
  {
    auto tc_think = std::make_shared<gs::TokenConstraint>();
    tc_think->grammar = tools(false, true);
    tc_think->vocabulary = vocab;
    gs::SamplingConfig cfg;
    cfg.constraint = tc_think;
    gs::SamplerState s(cfg, {});
    const auto tok_of = [&](const char* txt) -> gs::TokenId {
      for (std::size_t i = 0; i < pieces.size(); ++i)
        if (pieces[i] == txt) return static_cast<gs::TokenId>(i);
      return 0;
    };
    bool ok = true;
    const auto pcheck = [&](const char* lbl, bool cond) {
      if (!cond) std::printf("  fail %s\n", lbl);
      ok = ok && cond;
    };
    pcheck("think", s.ConstraintPermissive());  // Start in <think>: Freitext erlaubt
    s.Accept(tok_of("</think>"));
    pcheck("prose", s.ConstraintPermissive());  // Freitext mit tools auto: erlaubt
    s.Accept(tok_of("<tool_call>"));
    pcheck("after_tool_call", !s.ConstraintPermissive());  // strukturell: erwartet \n<function=
    s.Accept(tok_of("\n<function="));
    pcheck("fn_name", !s.ConstraintPermissive());  // Funktionsname (strukturell, kein \n)
    s.Accept(tok_of("write"));
    s.Accept(tok_of(">\n"));
    pcheck("after_fn", !s.ConstraintPermissive());  // strukturell: erwartet <parameter=
    s.Accept(tok_of("<parameter="));
    s.Accept(tok_of("content"));
    s.Accept(tok_of(">\n"));
    pcheck("raw_param", s.ConstraintPermissive());  // Roh-Parameter content: Freitext erlaubt!
    auto tc_sc = std::make_shared<gs::TokenConstraint>();
    tc_sc->grammar = JC::Compile(schema, false, true);
    tc_sc->vocabulary = vocab;
    gs::SamplingConfig scfg;
    scfg.constraint = tc_sc;
    gs::SamplerState ss(scfg, {});
    pcheck("json_start", !ss.ConstraintPermissive());  // JSON-Start: nur '{' erlaubt
    ss.Accept(tok_of("{\""));
    ss.Accept(tok_of("name"));
    ss.Accept(tok_of("\":"));
    pcheck("json_val_open", !ss.ConstraintPermissive());  // erwartet '"'
    ss.Accept(tok_of("\""));
    pcheck("json_string", ss.ConstraintPermissive());   // JSON-String-Wert: Freitext erlaubt!
    fails += !ok;
    std::printf("%s ConstraintPermissive: Denken/Prosa/Roh-Parameter/JSON-String frei, Struktur-Tags blockiert\n",
                ok ? "ok    " : "FEHLER");
  }
  std::printf(fails ? "%d Fehler\n" : "alles gut\n", fails);
  return fails != 0;
}
