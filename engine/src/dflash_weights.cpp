// tobu (TOB-71): siehe dflash_weights.hpp. Copyright (c) 2026 hakobu, Apache-2.0.
#include "dflash_weights.hpp"

#include <cmath>
#include <cstring>
#include <set>
#include <variant>

namespace gufo::models::flash_next_iq {
namespace {

using core::GgmlType;

/// IEEE-Halbwert ohne Compiler-Halbtyp (Host-Compiler ohne _Float16 möglich).
float Half(std::uint16_t h) {
  const std::uint32_t e = (h >> 10) & 31U, m = h & 1023U;
  float v = e == 0    ? std::ldexp(static_cast<float>(m), -24)
            : e == 31 ? (m != 0 ? NAN : INFINITY)
                      : std::ldexp(static_cast<float>(m + 1024), static_cast<int>(e) - 25);
  return (h & 0x8000U) != 0 ? -v : v;
}

struct Binder {
  const core::GgufReader& g;
  std::string* error;
  bool ok{true};
  std::set<std::string, std::less<>> seen;

  void Fail(const std::string& m) {
    if (ok && error != nullptr)
      *error = "DFlash2: " + m;
    ok = false;
  }
  std::uint32_t U32(const std::string& key) {
    const auto v = g.GetMetadataUint32(key);
    if (!v)
      Fail("Angabe " + key + " fehlt");
    return v.value_or(0);
  }
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows, std::uint64_t depth, bool matrix) {
    TensorRef t;
    const auto* info = g.FindTensor(name);
    if (info == nullptr) {
      Fail("Tensor " + name + " fehlt");
      return t;
    }
    seen.insert(name);
    const auto& d = info->dimensions;
    const auto dim = [&](std::size_t i) { return d.size() > i ? d[i] : std::uint64_t{1}; };
    if (d.size() > 3 || dim(0) != cols || dim(1) != rows || dim(2) != depth) {
      Fail("Tensor " + name + " hat [" + std::to_string(dim(0)) + ", " + std::to_string(dim(1)) + ", " +
           std::to_string(dim(2)) + "], erwartet [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
           std::to_string(depth) + "]");
      return t;
    }
    const auto matrix_block = [](GgmlType tp) noexcept -> std::uint64_t {
      switch (tp) {
        case GgmlType::kQ8_0:
        case GgmlType::kQ5_0:
          return 32;
        case GgmlType::kQ4_K:
        case GgmlType::kQ6_K:
          return 256;
        default:
          return 0;
      }
    };
    const std::uint64_t mblk = matrix_block(info->type);
    if (!(matrix ? mblk != 0
                 : info->type == GgmlType::kF32 || info->type == GgmlType::kF16) ||
        (matrix && cols % mblk != 0)) {
      Fail("Tensor " + name + " hat Format " + std::string(core::ToString(info->type)) +
           (matrix ? ", erwartet Q8_0/Q6_K/Q5_0/Q4_K (passend ausgerichtet)" : ", erwartet F32/F16"));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = depth;
    t.name = info->name;
    if (info->data == nullptr || info->size_bytes < t.SizeBytes()) {
      Fail("Tensor " + name + " ist abgeschnitten");
      return TensorRef{};
    }
    return t;
  }
};

}  // namespace

std::optional<DflashWeights> DflashWeights::Bind(const core::GgufReader& g, const Config& c, std::string* error_msg) {
  Binder b{g, error_msg, true, {}};
  if (g.GetMetadataString("general.architecture") != "dflash") {
    b.Fail("general.architecture ist nicht dflash");
    return std::nullopt;
  }
  DflashWeights w;
  const std::string p = "dflash.";
  const std::uint32_t layers = b.U32(p + "block_count");
  w.hidden = b.U32(p + "embedding_length");
  w.ffn = b.U32(p + "feed_forward_length");
  w.heads = b.U32(p + "attention.head_count");
  w.kv_heads = b.U32(p + "attention.head_count_kv");
  w.head_dim = b.U32(p + "attention.key_length");
  w.block = b.U32(p + "block_size");
  w.window = b.U32(p + "attention.sliding_window");
  w.rank = b.U32(p + "selector_rank");
  w.top_k = b.U32(p + "selector_top_k");
  w.conv_kernel = b.U32(p + "conv_kernel_size");
  w.conv_group = b.U32(p + "conv_group_size");
  w.mask_token = static_cast<std::int32_t>(b.U32("tokenizer.ggml.mask_token_id"));
  const auto eps = g.GetMetadataFloat32(p + "attention.layer_norm_rms_epsilon");
  if (!eps)
    b.Fail("Angabe attention.layer_norm_rms_epsilon fehlt");
  w.rms_eps = eps.value_or(1e-6F);
  const auto theta = g.GetMetadataFloat32(p + "rope.freq_base");
  if (!theta)
    b.Fail("Angabe rope.freq_base fehlt");
  w.rope_theta = theta.value_or(1e4F);
  if (const auto* m = g.FindMetadata(p + "target_layers")) {
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&m->value))
      w.taps.assign(u->begin(), u->end());
    else if (const auto* s = std::get_if<std::vector<std::int64_t>>(&m->value))
      for (const auto v : *s)
        w.taps.push_back(v < 0 ? c.num_layers : static_cast<std::uint32_t>(v));
  }
  if (!b.ok)
    return std::nullopt;
  // Was dieser Pilot nicht rechnet, darf nicht still falsch entworfen werden.
  w.causal = g.GetMetadataBool(p + "attention.causal").value_or(false);
  if (const auto s = g.GetMetadataString(p + "rope.scaling.type"); s && *s != "none")
    b.Fail("rope.scaling.type " + std::string(*s) + " wird nicht unterstützt");
  if (const auto ls = g.GetMetadataFloat32(p + "logit_scale")) {
    if (!std::isfinite(*ls) || *ls <= 0.0F)
      b.Fail("dflash.logit_scale ist ungültig");
    w.logit_scale = *ls;
  }
  for (const char* key : {"final_logit_softcapping", "embedding_scale", "attention.scale",
                          "attention.value_scale"})
    if (g.FindMetadata(p + key) != nullptr)
      b.Fail(std::string("Angabe dflash.") + key + " wird nicht unterstützt");
  if (const auto d = g.GetMetadataUint32(p + "rope.dimension_count"); d && *d != w.head_dim)
    b.Fail("rope.dimension_count passt nicht zur Kopfbreite");
  if (w.hidden != c.hidden_size || layers == 0 || layers > 16 || w.taps.empty() || w.taps.size() > 16 ||
      w.block != 8 || w.heads == 0 || w.kv_heads == 0 || w.heads % w.kv_heads != 0 || w.head_dim % 2 != 0 ||
      w.head_dim > 256 || w.head_dim == 0 || w.window < 16 || w.window > 65536 || w.conv_kernel != 2 || w.conv_group == 0 ||
      w.hidden % w.conv_group != 0 || w.rank == 0 || w.rank % 32 != 0 || w.top_k != 16 || w.mask_token < 0 ||
      static_cast<std::uint32_t>(w.mask_token) >= c.vocab_size || !(w.rms_eps > 0) || !(w.rope_theta > 1))
    b.Fail("Angaben liegen außerhalb dessen, was der Pilot rechnet");
  for (const auto t : w.taps)
    if (t == 0 || t + 1 >= c.num_layers)
      b.Fail("target_layers außerhalb der Zielschichten");
  if (!b.ok)
    return std::nullopt;
  const std::uint64_t h = w.hidden, qd = std::uint64_t{w.heads} * w.head_dim, kd = std::uint64_t{w.kv_heads} * w.head_dim;
  const std::uint64_t proj = 2ULL * w.conv_kernel * (h / w.conv_group);
  w.fc = b.Get("fc.weight", h * w.taps.size(), h, 1, true);
  if (b.ok) {
    const std::uint64_t fc_blk =
        (w.fc.type == GgmlType::kQ4_K || w.fc.type == GgmlType::kQ6_K) ? 256ULL : 32ULL;
    if (h % fc_blk != 0)
      b.Fail("fc.weight: Spaltenbreite je Tap nicht durch Blockgroesse teilbar");
  }
  w.fc_norm = b.Get("enc.output_norm.weight", h, 1, 1, false);
  w.output_norm = b.Get("output_norm.weight", h, 1, 1, false);
  w.selector_prev = b.Get("selector_predecessor.weight", w.rank, c.vocab_size, 1, true);
  w.selector_next = b.Get("selector_successor.weight", w.rank, c.vocab_size, 1, true);
  if (b.ok) {
    const auto cpu_ok = [](GgmlType tp) {
      return tp == GgmlType::kQ8_0 || tp == GgmlType::kQ4_K;
    };
    if (!cpu_ok(w.selector_prev.type) || !cpu_ok(w.selector_next.type))
      b.Fail("selector_predecessor/successor muessen Q8_0 oder Q4_K sein");
  }
  w.selector_hidden = b.Get("selector_hidden.weight", h, w.rank, 1, true);
  for (std::uint32_t i = 0; i < layers; ++i) {
    const std::string n = "blk." + std::to_string(i) + ".";
    DflashLayer l;
    l.attn_norm = b.Get(n + "attn_norm.weight", h, 1, 1, false);
    l.q = b.Get(n + "attn_q.weight", h, qd, 1, true);
    l.k = b.Get(n + "attn_k.weight", h, kd, 1, true);
    l.v = b.Get(n + "attn_v.weight", h, kd, 1, true);
    l.out = b.Get(n + "attn_output.weight", qd, h, 1, true);
    l.q_norm = b.Get(n + "attn_q_norm.weight", w.head_dim, 1, 1, false);
    l.k_norm = b.Get(n + "attn_k_norm.weight", w.head_dim, 1, 1, false);
    l.ffn_norm = b.Get(n + "ffn_norm.weight", h, 1, 1, false);
    l.gate = b.Get(n + "ffn_gate.weight", h, w.ffn, 1, true);
    l.up = b.Get(n + "ffn_up.weight", h, w.ffn, 1, true);
    l.down = b.Get(n + "ffn_down.weight", w.ffn, h, 1, true);
    l.attn_conv_base = b.Get(n + "attn_conv_base", h, w.conv_kernel, 2, false);
    l.attn_conv_proj = b.Get(n + "attn_conv_proj.weight", h, proj, 1, true);
    l.ffn_conv_base = b.Get(n + "ffn_conv_base", h, w.conv_kernel, 2, false);
    l.ffn_conv_proj = b.Get(n + "ffn_conv_proj.weight", h, proj, 1, true);
    w.layers.push_back(l);
  }
  for (const auto& t : g.GetTensors())
    if (!b.seen.contains(t.name))
      b.Fail("unbekannter Tensor " + std::string(t.name));
  if (!b.ok)
    return std::nullopt;
  // Summarize dominant GPU matrix format for startup / metrics observability.
  {
    bool first = true;
    GgmlType common = GgmlType::kQ8_0;
    bool mixed = false;
    auto note = [&](GgmlType tp) {
      if (first) {
        common = tp;
        first = false;
      } else if (tp != common) {
        mixed = true;
      }
    };
    note(w.fc.type);
    note(w.selector_hidden.type);
    for (const auto& l : w.layers) {
      for (const auto& t : {l.q, l.k, l.v, l.out, l.gate, l.up, l.down, l.attn_conv_proj, l.ffn_conv_proj})
        note(t.type);
    }
    w.weight_format = mixed ? "mixed" : std::string(core::ToString(common));
  }
  return w;
}

void DflashReadRow(const TensorRef& t, std::uint64_t row, std::span<float> out) {
  const auto* src = static_cast<const std::uint8_t*>(t.data) + t.RowBytes() * row;
  const std::size_t n = t.cols;
  if (t.type == GgmlType::kF32) {
    std::memcpy(out.data(), src, n * sizeof(float));
  } else if (t.type == GgmlType::kF16) {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t v;
      std::memcpy(&v, src + 2 * i, 2);
      out[i] = Half(v);
    }
  } else if (t.type == GgmlType::kQ4_K) {
    // GGML Q4_K: 256 elements / 144 bytes (fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128]).
    for (std::size_t i = 0; i < n; i += 256, src += 144) {
      std::uint16_t dh, dmh;
      std::memcpy(&dh, src, 2);
      std::memcpy(&dmh, src + 2, 2);
      const float d = Half(dh);
      const float dmin = Half(dmh);
      const std::uint8_t* sc = src + 4;
      const std::uint8_t* q = src + 16;
      const auto get_scale_min = [&](int j, std::uint8_t& s_out, std::uint8_t& m_out) {
        if (j < 4) {
          s_out = sc[j] & 63U;
          m_out = sc[j + 4] & 63U;
        } else {
          s_out = static_cast<std::uint8_t>((sc[j + 4] & 0x0FU) | ((sc[j - 4] >> 6) << 4));
          m_out = static_cast<std::uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
        }
      };
      std::size_t idx = i;
      int is = 0;
      for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc1, m1, sc2, m2;
        get_scale_min(is + 0, sc1, m1);
        get_scale_min(is + 1, sc2, m2);
        const float d1 = d * static_cast<float>(sc1);
        const float min1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(sc2);
        const float min2 = dmin * static_cast<float>(m2);
        for (int l = 0; l < 32; ++l)
          out[idx++] = d1 * static_cast<float>(q[l] & 0x0FU) - min1;
        for (int l = 0; l < 32; ++l)
          out[idx++] = d2 * static_cast<float>(q[l] >> 4) - min2;
        q += 32;
        is += 2;
      }
    }
  } else {  // Q8_0: F16-Faktor + 32 int8 je Block
    for (std::size_t i = 0; i < n; i += 32, src += 34) {
      std::uint16_t v;
      std::memcpy(&v, src, 2);
      const float f = Half(v);
      for (std::size_t k = 0; k < 32; ++k)
        out[i + k] = f * static_cast<float>(static_cast<std::int8_t>(src[2 + k]));
    }
  }
}

}  // namespace gufo::models::flash_next_iq
