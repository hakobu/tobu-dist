// tobu (TOB-71): DFlash2-Entwurfsmodell aus einer GGUF binden (Architektur "dflash", Tensornamen wie llama.cpp).
// Copyright (c) 2026 hakobu, Apache-2.0; siehe THIRD_PARTY.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "config.hpp"
#include "weights.hpp"

namespace gufo::models::flash_next_iq {

struct DflashLayer {
  TensorRef attn_norm, q, k, v, out, q_norm, k_norm, ffn_norm, gate, up, down;
  TensorRef attn_conv_base, attn_conv_proj, ffn_conv_base, ffn_conv_proj;
};

struct DflashWeights {
  std::uint32_t hidden{0}, ffn{0}, heads{0}, kv_heads{0}, head_dim{0}, block{0}, window{0}, rank{0}, top_k{0};
  std::uint32_t conv_kernel{0}, conv_group{0};
  std::int32_t mask_token{-1};
  bool causal{false};
  float rms_eps{1e-6F}, rope_theta{1e4F}, logit_scale{1.0F};
  std::vector<std::uint32_t> taps;  ///< Werte aus dflash.target_layers
  std::string weight_format;        ///< Hauptformat der GPU-Matrizen (z. B. Q4_K, Q8_0, mixed)
  TensorRef fc, fc_norm, output_norm, selector_prev, selector_next, selector_hidden;
  std::vector<DflashLayer> layers;

  /// Strikt: jede unbekannte Angabe (Skalierung, weiterer Tensor, anderes Format) ist ein Fehler statt falscher Entwürfe.
  [[nodiscard]] static std::optional<DflashWeights> Bind(const core::GgufReader& reader, const Config& trunk,
                                                         std::string* error_msg);
};

/// Zeile `row` einer Q8_0-, Q4_K-, F16- oder F32-Matrix als F32 (Nachbar-Tabellen der Auswahl, Faltungs-Grundkerne).
void DflashReadRow(const TensorRef& t, std::uint64_t row, std::span<float> out);

}  // namespace gufo::models::flash_next_iq
