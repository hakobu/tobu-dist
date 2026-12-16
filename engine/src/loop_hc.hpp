// tobu (Experiment): Looped-Adapter im HF-Format ("gated_workspace", 4-Strom-Hyper-Connections) für
// Qwen3.8-Flash-Next. Copyright (c) 2026 hakobu, Apache-2.0. Eigener Code nach der Beschreibung des
// Adapter-Formats (safetensors-Kopf, Tensor-Namen, Rechenvorschrift); es wird nichts Fremdes ausgeführt.
//
// Gewählt über TOBU_FNX_LOOP_T (1–3, Standard 1 = aus, Weg unverändert) und TOBU_FNX_LOOP_CKPT (safetensors).
// Rechenvorschrift je Wiederholung p ≥ 1 (Slot p_idx = p − 1, rem_idx = T − 1 − p):
//   Eingang:  ns = gnorm_s(m), na = gnorm_a(h0), ŝ = ns · rms_stream(h0)
//             x = h0 + tanh(g_state) ⊙ (ŝ − h0) + g_mix ⊙ B_e·(A_e·[ns, na])
//   je Schicht i des Bereichs vor der Schicht: x += dk_i ⊙ x + g_i ⊙ B_i·(A_i·gnorm_i(m))
//   (m = Ausgang der vorigen Wiederholung, h0 = Eingang des Bereichs)
//   LoRA (rank 16, alpha 32) auf GDN qkv/z/a/b/out, QSA q/k/v/o, Router, Shared Expert gate/up/down,
//   je Wiederholung B ⊙ (1 + pass_delta[p_idx] + rem_delta[rem_idx]) · alpha/rank.
//   Coda: LoRA auf den 8 Schichten nach dem Bereich (ohne Wiederholungs-Gatter), nur bei T ≥ 2.
// GGUF-Reihenfolge: Die V-Köpfe der GDN-Schichten liegen im GGUF „gekachelt“ (Konverter, geprüft an dt_bias und
// A_log von Schicht 16): GGUF-Kopf p = j·nk + i ↔ HF-Kopf i·(nv/nk) + j. LoRA-B-Zeilen (V-Teil von qkv, z, a, b)
// und LoRA-A-Spalten von out werden beim Laden genauso umgestellt.
#ifndef TOBU_FNX_LOOP_HC_HPP_
#define TOBU_FNX_LOOP_HC_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace gufo::models::flash_next_iq::loop_hc {

struct Tensor {
  std::vector<std::uint64_t> shape;
  std::vector<float> data;
  [[nodiscard]] std::uint64_t Count() const noexcept {
    std::uint64_t n = 1;
    for (auto s : shape)
      n *= s;
    return n;
  }
};

/// Minimaler Leser für den safetensors-Kopf: Objekt aus Name → {dtype, shape, data_offsets}; nur F32.
class Reader {
 public:
  bool Load(const char* path, std::string* error) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr)
      return Fail(error, std::string("nicht lesbar: ") + path);
    std::vector<unsigned char> bytes;
    unsigned char buf[1 << 16];
    std::size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0)
      bytes.insert(bytes.end(), buf, buf + got);
    std::fclose(f);
    if (bytes.size() < 8)
      return Fail(error, "Datei zu kurz");
    std::uint64_t n = 0;
    std::memcpy(&n, bytes.data(), 8);
    if (n == 0 || n > bytes.size() - 8 || n > (64u << 20))
      return Fail(error, "Kopflänge ungültig");
    text_.assign(reinterpret_cast<const char*>(bytes.data()) + 8, n);
    const std::size_t base = 8 + n;
    pos_ = 0;
    if (!Expect('{'))
      return Fail(error, "Kopf ist kein Objekt");
    while (true) {
      Skip();
      if (Peek() == '}')
        break;
      std::string name;
      if (!String(&name) || !Expect(':'))
        return Fail(error, "Kopf: Name erwartet");
      if (name == "__metadata__") {
        if (!SkipValue())
          return Fail(error, "Kopf: __metadata__");
      } else {
        std::string dtype;
        std::vector<std::uint64_t> shape, offsets;
        if (!Expect('{'))
          return Fail(error, "Kopf: Eintrag " + name);
        while (true) {
          Skip();
          if (Peek() == '}') {
            ++pos_;
            break;
          }
          std::string key;
          if (!String(&key) || !Expect(':'))
            return Fail(error, "Kopf: Schlüssel in " + name);
          if (key == "dtype") {
            if (!String(&dtype))
              return Fail(error, "Kopf: dtype in " + name);
          } else if (key == "shape" || key == "data_offsets") {
            if (!Numbers(key == "shape" ? &shape : &offsets))
              return Fail(error, "Kopf: " + key + " in " + name);
          } else if (!SkipValue()) {
            return Fail(error, "Kopf: Wert in " + name);
          }
          Skip();
          if (Peek() == ',')
            ++pos_;
        }
        if ((dtype != "F32" && dtype != "BF16") || offsets.size() != 2 || offsets[1] < offsets[0])
          return Fail(error, "nur F32/BF16-Tensoren erwartet: " + name);
        Tensor t;
        t.shape = shape;
        const std::size_t elem_bytes = (dtype == "BF16") ? 2 : 4;
        if ((offsets[1] - offsets[0]) != t.Count() * elem_bytes || base + offsets[1] > bytes.size())
          return Fail(error, "Größe passt nicht: " + name);
        t.data.resize(t.Count());
        if (dtype == "F32") {
          std::memcpy(t.data.data(), bytes.data() + base + offsets[0], t.Count() * 4);
        } else {
          const unsigned char* src = bytes.data() + base + offsets[0];
          for (std::size_t i = 0; i < t.Count(); ++i) {
            const std::uint32_t bits =
                (static_cast<std::uint32_t>(src[2 * i]) | (static_cast<std::uint32_t>(src[2 * i + 1]) << 8)) << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, 4);
            t.data[i] = v;
          }
        }
        tensors_[name] = std::move(t);
      }
      Skip();
      if (Peek() == ',') {
        ++pos_;
        continue;
      }
      if (Peek() == '}')
        break;
      return Fail(error, "Kopf: , oder } erwartet");
    }
    return true;
  }
  [[nodiscard]] const Tensor* Find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
  }
  [[nodiscard]] std::size_t Size() const noexcept { return tensors_.size(); }

 private:
  static bool Fail(std::string* e, const std::string& m) {
    if (e != nullptr)
      *e = "Loop-Checkpoint: " + m;
    return false;
  }
  void Skip() {
    while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\n' || text_[pos_] == '\r' ||
                                   text_[pos_] == '\t'))
      ++pos_;
  }
  char Peek() {
    Skip();
    return pos_ < text_.size() ? text_[pos_] : '\0';
  }
  bool Expect(char c) {
    if (Peek() != c)
      return false;
    ++pos_;
    return true;
  }
  bool String(std::string* out) {
    if (Peek() != '"')
      return false;
    ++pos_;
    out->clear();
    while (pos_ < text_.size() && text_[pos_] != '"') {
      if (text_[pos_] == '\\') {
        if (++pos_ >= text_.size())
          return false;
      }
      out->push_back(text_[pos_++]);
    }
    if (pos_ >= text_.size())
      return false;
    ++pos_;
    return true;
  }
  bool Numbers(std::vector<std::uint64_t>* out) {
    if (!Expect('['))
      return false;
    out->clear();
    while (true) {
      Skip();
      if (Peek() == ']') {
        ++pos_;
        return true;
      }
      std::uint64_t v = 0;
      bool any = false;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        v = v * 10 + static_cast<std::uint64_t>(text_[pos_++] - '0');
        any = true;
      }
      if (!any)
        return false;
      out->push_back(v);
      Skip();
      if (Peek() == ',')
        ++pos_;
    }
  }
  bool SkipValue() {
    const char c = Peek();
    if (c == '"') {
      std::string s;
      return String(&s);
    }
    if (c == '{' || c == '[') {
      const char close = c == '{' ? '}' : ']';
      ++pos_;
      while (true) {
        if (Peek() == close) {
          ++pos_;
          return true;
        }
        if (c == '{') {
          std::string k;
          if (!String(&k) || !Expect(':'))
            return false;
        }
        if (!SkipValue())
          return false;
        if (Peek() == ',')
          ++pos_;
      }
    }
    while (pos_ < text_.size() && text_[pos_] != ',' && text_[pos_] != '}' && text_[pos_] != ']')
      ++pos_;
    return true;
  }
  std::string text_;
  std::size_t pos_{0};
  std::map<std::string, Tensor> tensors_;
};

/// Eine LoRA-Projektion: A [rank][in] (für alle Wiederholungen gleich), B_eff [out][rank] je Wiederholung.
struct LoraHost {
  std::uint32_t in{0}, out{0}, rank{0};
  std::vector<float> a;
  std::vector<std::vector<float>> b;  ///< [pass] (Coda: genau ein Eintrag)
};

/// Ziele je Schicht, in fester Reihenfolge (GDN: qkv z a b out; Attention: q k v o; FFN: router sg su down).
enum Target : int { kQkv, kZ, kA, kB, kSsmOut, kQ, kK, kV, kO, kRouter, kShGate, kShUp, kShDown, kTargets };

struct LayerHost {
  bool present{false};
  LoraHost t[kTargets];
};

struct MixerHost {
  bool present{true};
  std::vector<float> norm, a, b;           ///< norm [hc], a [rank][hc], b [hc][rank]
  std::vector<std::vector<float>> g, dk;   ///< [pass][hc]
};

struct AdapterHost {
  std::uint32_t passes{1};  ///< T
  std::uint32_t first{0}, end{0};
  std::uint32_t hc{0}, hidden{0}, entry_rank{0}, mixer_rank{0};
  bool v4_rms_match{false};  ///< Open-Channel v4: s_hat=rms_match(ns,a), delta=rms_match(delta,ref), tanh gates
  // Eingang
  std::vector<float> norm_s, norm_a, entry_as, entry_aa, entry_b;  ///< entry_as/aa [rank][hc], entry_b [hc][rank]
  std::vector<std::vector<float>> gs, gm;                          ///< [pass][hc], gs schon tanh
  std::vector<MixerHost> mixers;                                   ///< je Schicht im Bereich
  std::vector<LayerHost> core;                                     ///< je Schicht im Bereich
  std::vector<LayerHost> coda;                                     ///< Schichten end … end+coda-1
  std::uint64_t tag{0};
};

struct Dims {
  std::uint32_t hidden, hc, key_dim, value_dim, v_heads, k_heads, head_dim, q_rows, kv_rows, attn_q_dim, experts,
      shexp_ff;
};

inline std::uint64_t Fnv(const void* p, std::size_t n, std::uint64_t h) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n; ++i)
    h = (h ^ b[i]) * 1099511628211ULL;
  return h;
}

/// Umstellung HF (gruppiert) → GGUF (gekachelt) für `n = v_heads · hd` Elemente: Quelle des GGUF-Index p.
inline std::uint32_t VSource(std::uint32_t p, std::uint32_t hd, std::uint32_t nk, std::uint32_t nv) {
  const std::uint32_t per = nv / nk;
  const std::uint32_t head = p / hd, d = p % hd;
  const std::uint32_t j = head / nk, i = head % nk;
  return (i * per + j) * hd + d;
}

inline std::uint32_t Clamp(std::int64_t v, std::uint32_t slots) {
  if (v < 0)
    return 0;
  return static_cast<std::uint32_t>(std::min<std::int64_t>(v, slots - 1));
}

class Builder {
 public:
  Builder(const Reader& r, const Dims& d, std::uint32_t passes) : r_(r), d_(d), passes_(passes) {}

  std::optional<AdapterHost> Build(std::uint32_t first, std::uint32_t end, std::uint32_t coda_layers,
                                   const std::vector<bool>& linear, std::string* error) {
    AdapterHost a;
    a.passes = passes_;
    a.first = first;
    a.end = end;
    a.hc = d_.hc;
    a.hidden = d_.hidden;
    // Open-Channel v4 MLX sidecar format (Looped-Qwen4-35B-A3B mlx/default_t{2,3}/loop_adapter_mlx.safetensors):
    //   - transposed BF16 matrices (entry_a_t [2*hc, rank], entry_b_t [rank, hc], mixer.{lid}.mix_{a,b}_t)
    //   - zero-centered GroupedRMSNorm weights (1.0 + weight)
    //   - pre-folded per-pass tanh gates (pass.{p}.workspace_entry.{gs_tanh,gm_tanh}, pass.{p}.mixer.{lid}.{gamma_tanh,one_plus_dkappa_tanh})
    //   - sparse mixer_layers (e.g. L15,19,23,27) and zero layer LoRAs.
    if (const Tensor* ea_t = r_.Find("workspace_entry.entry_a_t"); ea_t != nullptr) {
      const Tensor* eb_t = r_.Find("workspace_entry.entry_b_t");
      if (!eb_t || ea_t->shape.size() != 2 || eb_t->shape.size() != 2 || ea_t->shape[0] != 2ull * d_.hc ||
          eb_t->shape[0] != ea_t->shape[1] || eb_t->shape[1] != d_.hc)
        return Fail(error, "v4 workspace_entry.entry_a_t/entry_b_t Form passt nicht");
      a.v4_rms_match = true;
      a.entry_rank = static_cast<std::uint32_t>(ea_t->shape[1]);
      a.entry_as.resize(std::size_t{a.entry_rank} * d_.hc);
      a.entry_aa.resize(std::size_t{a.entry_rank} * d_.hc);
      for (std::uint32_t j = 0; j < d_.hc; ++j)
        for (std::uint32_t k = 0; k < a.entry_rank; ++k) {
          a.entry_as[std::size_t{k} * d_.hc + j] = ea_t->data[std::size_t{j} * a.entry_rank + k];
          a.entry_aa[std::size_t{k} * d_.hc + j] = ea_t->data[std::size_t{d_.hc + j} * a.entry_rank + k];
        }
      a.entry_b.resize(std::size_t{d_.hc} * a.entry_rank);
      for (std::uint32_t k = 0; k < a.entry_rank; ++k)
        for (std::uint32_t o = 0; o < d_.hc; ++o)
          a.entry_b[std::size_t{o} * a.entry_rank + k] = eb_t->data[std::size_t{k} * d_.hc + o];
      if (!Vec("workspace_entry.norm_s.weight", d_.hc, &a.norm_s, error) ||
          !Vec("workspace_entry.norm_a.weight", d_.hc, &a.norm_a, error))
        return std::nullopt;
      for (auto& v : a.norm_s) v += 1.0f;
      for (auto& v : a.norm_a) v += 1.0f;
      for (std::uint32_t p = 1; p < passes_; ++p) {
        const std::string pre = "pass." + std::to_string(p) + ".workspace_entry.";
        std::vector<float> gs, gm;
        if (!Vec(pre + "gs_tanh", d_.hc, &gs, error))
          return std::nullopt;
        if (r_.Find(pre + "gm_tanh") != nullptr) {
          if (!Vec(pre + "gm_tanh", d_.hc, &gm, error))
            return std::nullopt;
        } else {
          if (!Vec(pre + "gm", d_.hc, &gm, error))
            return std::nullopt;
          for (auto& v : gm) v = std::tanh(v);
        }
        a.gs.push_back(std::move(gs));
        a.gm.push_back(std::move(gm));
      }
      const std::uint32_t width = end - first;
      for (std::uint32_t i = 0; i < width; ++i) {
        const std::uint32_t lid = first + i;
        const std::string mpre = "mixer." + std::to_string(lid) + ".";
        const Tensor* ma_t = r_.Find(mpre + "mix_a_t");
        MixerHost mx;
        if (ma_t == nullptr) {
          mx.present = false;
          a.mixers.push_back(std::move(mx));
          continue;
        }
        const Tensor* mb_t = r_.Find(mpre + "mix_b_t");
        if (!mb_t || ma_t->shape.size() != 2 || mb_t->shape.size() != 2 || ma_t->shape[0] != d_.hc ||
            mb_t->shape[0] != ma_t->shape[1] || mb_t->shape[1] != d_.hc)
          return Fail(error, mpre + "mix_a_t/mix_b_t Form passt nicht");
        const std::uint32_t mrank = static_cast<std::uint32_t>(ma_t->shape[1]);
        if (a.mixer_rank != 0 && a.mixer_rank != mrank)
          return Fail(error, mpre + "mixer_rank inkonsistent");
        a.mixer_rank = mrank;
        mx.present = true;
        mx.a.resize(std::size_t{mrank} * d_.hc);
        for (std::uint32_t j = 0; j < d_.hc; ++j)
          for (std::uint32_t k = 0; k < mrank; ++k)
            mx.a[std::size_t{k} * d_.hc + j] = ma_t->data[std::size_t{j} * mrank + k];
        mx.b.resize(std::size_t{d_.hc} * mrank);
        for (std::uint32_t k = 0; k < mrank; ++k)
          for (std::uint32_t o = 0; o < d_.hc; ++o)
            mx.b[std::size_t{o} * mrank + k] = mb_t->data[std::size_t{k} * d_.hc + o];
        if (!Vec(mpre + "norm.weight", d_.hc, &mx.norm, error))
          return std::nullopt;
        for (auto& v : mx.norm) v += 1.0f;
        for (std::uint32_t p = 1; p < passes_; ++p) {
          const std::string ppre = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
          std::vector<float> g, dk;
          if (r_.Find(ppre + "gamma_tanh") != nullptr) {
            if (!Vec(ppre + "gamma_tanh", d_.hc, &g, error))
              return std::nullopt;
          } else {
            if (!Vec(ppre + "gamma", d_.hc, &g, error))
              return std::nullopt;
            for (auto& v : g) v = std::tanh(v);
          }
          if (r_.Find(ppre + "one_plus_dkappa_tanh") != nullptr) {
            if (!Vec(ppre + "one_plus_dkappa_tanh", d_.hc, &dk, error))
              return std::nullopt;
            for (auto& v : dk) v -= 1.0f;
          } else {
            if (!Vec(ppre + "one_plus_dkappa", d_.hc, &dk, error))
              return std::nullopt;
            for (auto& v : dk) v = std::tanh(v - 1.0f);
          }
          mx.g.push_back(std::move(g));
          mx.dk.push_back(std::move(dk));
        }
        a.mixers.push_back(std::move(mx));
      }
      return a;
    }
    const Tensor* ea = r_.Find("workspace_entry.entry_a");
    const Tensor* eb = r_.Find("workspace_entry.entry_b");
    if (!ea || !eb || ea->shape.size() != 2 || ea->shape[1] != 2ull * d_.hc || eb->shape[0] != d_.hc)
      return Fail(error, "workspace_entry fehlt oder passt nicht (Modus gated_workspace, 4 Ströme erwartet)");
    a.entry_rank = static_cast<std::uint32_t>(ea->shape[0]);
    a.entry_as.resize(std::size_t{a.entry_rank} * d_.hc);
    a.entry_aa.resize(std::size_t{a.entry_rank} * d_.hc);
    for (std::uint32_t k = 0; k < a.entry_rank; ++k) {
      std::memcpy(&a.entry_as[std::size_t{k} * d_.hc], &ea->data[std::size_t{k} * 2 * d_.hc], d_.hc * 4);
      std::memcpy(&a.entry_aa[std::size_t{k} * d_.hc], &ea->data[std::size_t{k} * 2 * d_.hc + d_.hc], d_.hc * 4);
    }
    a.entry_b = eb->data;
    if (!Vec("workspace_entry.norm_s.weight", d_.hc, &a.norm_s, error) ||
        !Vec("workspace_entry.norm_a.weight", d_.hc, &a.norm_a, error))
      return std::nullopt;
    for (std::uint32_t p = 1; p < passes_; ++p) {
      std::vector<float> gs, gm;
      if (!Gate("workspace_entry.g_state", p, d_.hc, &gs, error) || !Gate("workspace_entry.g_mix", p, d_.hc, &gm, error))
        return std::nullopt;
      for (auto& v : gs)
        v = std::tanh(v);
      a.gs.push_back(std::move(gs));
      a.gm.push_back(std::move(gm));
    }
    const std::uint32_t width = end - first;
    for (std::uint32_t i = 0; i < width; ++i) {
      const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
      MixerHost mx;
      const Tensor* ma = r_.Find(m + "mix_a");
      const Tensor* mb = r_.Find(m + "mix_b");
      if (!ma || !mb || ma->shape.size() != 2 || ma->shape[1] != d_.hc)
        return Fail(error, m + "mix_a/mix_b fehlt");
      a.mixer_rank = static_cast<std::uint32_t>(ma->shape[0]);
      mx.a = ma->data;
      mx.b = mb->data;
      if (!Vec(m + "norm.weight", d_.hc, &mx.norm, error))
        return std::nullopt;
      for (std::uint32_t p = 1; p < passes_; ++p) {
        std::vector<float> g, dk;
        if (!Gate2(m + "gamma", m + "gamma_pass", m + "gamma_rem", p, &g, error) ||
            !Gate2(m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", p, &dk, error))
          return std::nullopt;
        mx.g.push_back(std::move(g));
        mx.dk.push_back(std::move(dk));
      }
      a.mixers.push_back(std::move(mx));
      LayerHost l;
      if (!Layer("core_steps." + std::to_string(i) + ".layer", linear[first + i], true, &l, error))
        return std::nullopt;
      a.core.push_back(std::move(l));
    }
    for (std::uint32_t j = 0; j < coda_layers && end + j < linear.size(); ++j) {
      LayerHost l;
      if (!Layer("coda." + std::to_string(j), linear[end + j], false, &l, error))
        return std::nullopt;
      a.coda.push_back(std::move(l));
    }
    return a;
  }

 private:
  static std::optional<AdapterHost> Fail(std::string* e, const std::string& m) {
    if (e != nullptr)
      *e = "Loop-Checkpoint: " + m;
    return std::nullopt;
  }
  bool Vec(const std::string& name, std::uint32_t n, std::vector<float>* out, std::string* error) const {
    const Tensor* t = r_.Find(name);
    if (!t || t->Count() != n) {
      Fail(error, name + " fehlt oder hat die falsche Länge");
      return false;
    }
    *out = t->data;
    return true;
  }
  /// base + pass[p_idx] + rem[rem_idx] (Slots begrenzt auf die Tabellenlänge).
  bool Gate2(const std::string& base, const std::string& pass, const std::string& rem, std::uint32_t p,
             std::vector<float>* out, std::string* error) const {
    const Tensor* b = r_.Find(base);
    const Tensor* tp = r_.Find(pass);
    const Tensor* tr = r_.Find(rem);
    if (!b) {
      Fail(error, base + " fehlt");
      return false;
    }
    *out = b->data;
    if (tp && tr && tp->shape.size() == 2 && tr->shape.size() == 2 && tp->shape[1] == b->Count() &&
        tr->shape[1] == b->Count()) {
      const std::uint32_t slots = static_cast<std::uint32_t>(tp->shape[0]);
      const std::uint32_t pi = Clamp(std::int64_t{p} - 1, slots);
      const std::uint32_t ri = Clamp(std::int64_t{passes_} - 1 - p, slots);
      for (std::size_t j = 0; j < out->size(); ++j)
        (*out)[j] += tp->data[pi * b->Count() + j] + tr->data[ri * b->Count() + j];
    }
    return true;
  }
  bool Gate(const std::string& stem, std::uint32_t p, std::uint32_t n, std::vector<float>* out,
            std::string* error) const {
    if (!Gate2(stem + "_base", stem + "_pass", stem + "_rem", p, out, error))
      return false;
    if (out->size() != n) {
      Fail(error, stem + ": Länge");
      return false;
    }
    return true;
  }
  /// Liest lora_a/lora_b (+ pass_delta/rem_delta) und faltet je Wiederholung. `perm_rows`/`perm_cols`:
  /// Umstellung auf die GGUF-V-Reihenfolge (head_dim, ab Zeile/Spalte offset).
  bool Lora(const std::string& key, std::uint32_t in, std::uint32_t out, bool per_pass, std::uint32_t perm_rows_hd,
            std::uint32_t perm_rows_off, std::uint32_t perm_cols_hd, LoraHost* l, std::string* error) const {
    const Tensor* ta = r_.Find(key + ".lora_a");
    const Tensor* tb = r_.Find(key + ".lora_b");
    if (!ta || !tb) {
      Fail(error, key + ".lora_a/b fehlt");
      return false;
    }
    if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[1] != in || tb->shape[0] != out ||
        tb->shape[1] != ta->shape[0]) {
      Fail(error, key + ": Form passt nicht zum Modell");
      return false;
    }
    const std::uint32_t rank = static_cast<std::uint32_t>(ta->shape[0]);
    l->in = in;
    l->out = out;
    l->rank = rank;
    l->a.resize(std::size_t{rank} * in);
    for (std::uint32_t k = 0; k < rank; ++k)
      for (std::uint32_t c = 0; c < in; ++c) {
        const std::uint32_t src = perm_cols_hd ? VSource(c, perm_cols_hd, d_.k_heads, d_.v_heads) : c;
        l->a[std::size_t{k} * in + c] = ta->data[std::size_t{k} * in + src];
      }
    const float scale = rank > 0 ? alpha_ / static_cast<float>(rank) : 0.0f;
    const Tensor* tp = r_.Find(key + ".pass_delta");
    const Tensor* tr = r_.Find(key + ".rem_delta");
    const std::uint32_t n_pass = per_pass ? passes_ - 1 : 1;
    for (std::uint32_t q = 0; q < n_pass; ++q) {
      std::vector<float> gate(rank, 1.0f);
      if (per_pass && tp && tr && tp->shape.size() == 2 && tp->shape[1] == rank) {
        const std::uint32_t slots = static_cast<std::uint32_t>(tp->shape[0]);
        const std::uint32_t p = q + 1;
        const std::uint32_t pi = Clamp(std::int64_t{p} - 1, slots);
        const std::uint32_t ri = Clamp(std::int64_t{passes_} - 1 - p, slots);
        for (std::uint32_t k = 0; k < rank; ++k)
          gate[k] += tp->data[pi * rank + k] + tr->data[ri * rank + k];
      }
      std::vector<float> b(std::size_t{out} * rank);
      for (std::uint32_t o = 0; o < out; ++o) {
        std::uint32_t src = o;
        if (perm_rows_hd && o >= perm_rows_off)
          src = perm_rows_off + VSource(o - perm_rows_off, perm_rows_hd, d_.k_heads, d_.v_heads);
        for (std::uint32_t k = 0; k < rank; ++k)
          b[std::size_t{o} * rank + k] = tb->data[std::size_t{src} * rank + k] * gate[k] * scale;
      }
      l->b.push_back(std::move(b));
    }
    return true;
  }
  bool Layer(const std::string& p, bool linear, bool per_pass, LayerHost* l, std::string* error) const {
    l->present = true;
    const auto& d = d_;
    const std::uint32_t hd = d.head_dim;
    bool ok = true;
    if (linear) {
      ok = Lora(p + ".linear_attn.in_proj_qkv", d.hidden, 2 * d.key_dim + d.value_dim, per_pass, hd, 2 * d.key_dim, 0,
                &l->t[kQkv], error) &&
           Lora(p + ".linear_attn.in_proj_z", d.hidden, d.value_dim, per_pass, hd, 0, 0, &l->t[kZ], error) &&
           Lora(p + ".linear_attn.in_proj_a", d.hidden, d.v_heads, per_pass, 1, 0, 0, &l->t[kA], error) &&
           Lora(p + ".linear_attn.in_proj_b", d.hidden, d.v_heads, per_pass, 1, 0, 0, &l->t[kB], error) &&
           Lora(p + ".linear_attn.out_proj", d.value_dim, d.hidden, per_pass, 0, 0, hd, &l->t[kSsmOut], error);
    } else {
      ok = Lora(p + ".self_attn.q_proj", d.hidden, d.q_rows, per_pass, 0, 0, 0, &l->t[kQ], error) &&
           Lora(p + ".self_attn.k_proj", d.hidden, d.kv_rows, per_pass, 0, 0, 0, &l->t[kK], error) &&
           Lora(p + ".self_attn.v_proj", d.hidden, d.kv_rows, per_pass, 0, 0, 0, &l->t[kV], error) &&
           Lora(p + ".self_attn.o_proj", d.attn_q_dim, d.hidden, per_pass, 0, 0, 0, &l->t[kO], error);
    }
    return ok &&
           Lora(p + ".mlp.gate", d.hidden, d.experts, per_pass, 0, 0, 0, &l->t[kRouter], error) &&
           Lora(p + ".mlp.shared_expert.gate_proj", d.hidden, d.shexp_ff, per_pass, 0, 0, 0, &l->t[kShGate], error) &&
           Lora(p + ".mlp.shared_expert.up_proj", d.hidden, d.shexp_ff, per_pass, 0, 0, 0, &l->t[kShUp], error) &&
           Lora(p + ".mlp.shared_expert.down_proj", d.shexp_ff, d.hidden, per_pass, 0, 0, 0, &l->t[kShDown], error);
  }

  const Reader& r_;
  Dims d_;
  std::uint32_t passes_;
  float alpha_{32.0f};

 public:
  void SetAlpha(float a) { alpha_ = a; }
};

}  // namespace gufo::models::flash_next_iq::loop_hc

#endif  // TOBU_FNX_LOOP_HC_HPP_
