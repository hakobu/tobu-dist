// tobu-nemochonk: zero-dependency GGUF v3 mmap loader + NemoChonk config & tensor binding.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "quant.hpp"

namespace tobu::nemo {

struct TensorView {
  std::string name;
  GgmlType type{GgmlType::F32};
  uint32_t n_dims{0};
  uint64_t ne[4]{1, 1, 1, 1};
  uint64_t offset{0};        // relative to tensor data base
  const uint8_t* data{nullptr};

  bool empty() const noexcept { return data == nullptr; }
  uint64_t cols() const noexcept { return ne[0]; }
  uint64_t rows() const noexcept { return n_dims >= 2 ? ne[1] : 1; }
  uint64_t experts() const noexcept { return n_dims >= 3 ? ne[2] : 1; }
  uint64_t dim3() const noexcept { return n_dims >= 4 ? ne[3] : 1; }
  size_t row_bytes() const noexcept { return RowBytes(type, cols()); }
  size_t nbytes() const noexcept { return row_bytes() * rows() * experts() * dim3(); }
};

struct GgufValue {
  uint32_t vtype{0};
  uint64_t u64{0};
  int64_t  i64{0};
  double   f64{0.0};
  bool     b{false};
  std::string str;
  std::vector<int64_t> i64_arr;
  std::vector<uint64_t> u64_arr;
  std::vector<float> f32_arr;
};

class GgufFile {
 public:
  GgufFile() = default;
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  bool Open(const std::string& path, std::string* err = nullptr);
  void Close();

  const GgufValue* FindKv(const std::string& key) const;
  const TensorView* FindTensor(const std::string& name) const;
  const std::vector<TensorView>& Tensors() const { return tensors_; }
  const std::vector<uint8_t>& TokenLatinMask() const { return token_latin_; }
  size_t FileSize() const { return file_size_; }
  const uint8_t* Base() const { return base_; }

  bool GetU32(const std::string& key, uint32_t& out) const;
  bool GetF32(const std::string& key, float& out) const;
  bool GetBool(const std::string& key, bool& out) const;
  bool GetStr(const std::string& key, std::string& out) const;
  bool GetI32Array(const std::string& key, std::vector<int32_t>& out, uint32_t expected_len) const;
  bool GetF32Array(const std::string& key, std::vector<float>& out, uint32_t expected_len) const;

 private:
  int fd_{-1};
  uint8_t* base_{nullptr};
  size_t file_size_{0};
  uint64_t data_offset_{0};
  std::unordered_map<std::string, GgufValue> kv_;
  std::vector<TensorView> tensors_;
  std::unordered_map<std::string, size_t> tensor_idx_;
  std::vector<uint8_t> token_latin_;
};

struct NemoConfig {
  uint32_t block_count{0};       // 41 (40 trunk + 1 MTP)
  uint32_t n_layer{0};           // 40 trunk layers
  uint32_t n_layer_nextn{0};     // 1 MTP layer (blk.40)
  uint32_t n_embd{0};            // 3072
  uint32_t n_vocab{0};           // 262144
  uint32_t context_length{0};    // 1048576

  float rms_eps{1e-5f};
  float ln_eps{1e-6f};
  float relu_clamp{16.0f};

  // 3-stream wide residual (Hyper-Connections)
  uint32_t hc_mult{3};

  // MQA + DSA attention
  uint32_t n_head{16};
  uint32_t head_dim{256};
  uint32_t indexer_n_head{4};
  uint32_t indexer_head_dim{128};
  uint32_t indexer_top_k{2048};

  // GDP (Gated DeltaProduct) linear attention
  uint32_t ssm_conv_kernel{4};
  uint32_t ssm_n_group{24};
  uint32_t ssm_state_size{128};     // d_k = 128
  uint32_t ssm_inner_size{1536};    // h * d_v = 24 * 64
  uint32_t ssm_v_head_dim{64};      // 64
  uint32_t ssm_householder{3};      // r = 3
  float    ssm_decay_min{0.0f};     // < 0 clamps g

  // Latent MXFP4 MoE
  uint32_t n_expert{512};
  uint32_t n_expert_used{10};
  uint32_t n_expert_shared{1};
  uint32_t moe_latent_size{768};
  float    expert_weights_scale{3.16f};
  bool     expert_weights_norm{true};
  bool     router_bias_on_logits{false}; // false => "score" space (Nano default)

  // Per-layer shape arrays (size = block_count)
  std::vector<int32_t> n_head_kv;     // 0 => GDP recurrent, 1 => MQA+DSA
  std::vector<int32_t> n_ff;          // 12288 for dense layers, 0 otherwise
  std::vector<int32_t> n_ff_exp;      // 4096 for MoE layers, 0 otherwise

  // BOS/EOS token IDs (optional from GGUF metadata)
  int32_t bos_token_id{1};
  int32_t eos_token_id{2};

  bool IsRecurrent(uint32_t il) const noexcept { return n_head_kv[il] == 0; }
  bool HasFfn(uint32_t il) const noexcept { return n_ff[il] > 0 || n_ff_exp[il] > 0; }
  bool HasMoe(uint32_t il) const noexcept { return n_ff_exp[il] > 0; }
  uint32_t GdpChannels() const noexcept {
    // q: h*d, k: h*d*r, v: h*v*r
    return ssm_n_group * (ssm_state_size + ssm_householder * (ssm_state_size + ssm_v_head_dim));
  }
  uint32_t NumAttnLayers() const noexcept {
    uint32_t c = 0;
    for (uint32_t i = 0; i < block_count; ++i) if (!IsRecurrent(i)) ++c;
    return c;
  }
  uint32_t NumGdpLayers() const noexcept {
    uint32_t c = 0;
    for (uint32_t i = 0; i < n_layer; ++i) if (IsRecurrent(i)) ++c;
    return c;
  }

  static std::optional<NemoConfig> FromGguf(const GgufFile& f, std::string* err = nullptr);
};

struct NemoLayerTensors {
  bool is_recr{false};
  bool is_draft{false};
  bool has_ffn{false};
  bool has_moe{false};

  TensorView attn_norm;
  // Trunk HC (empty for draft)
  TensorView hc_attn_read, hc_attn_write, hc_attn_mix;
  TensorView hc_ffn_read, hc_ffn_write, hc_ffn_mix;
  TensorView hc_moe_read;

  // Draft MTP (only blk.40)
  TensorView nextn_enorm, nextn_hnorm, nextn_eh_proj, nextn_shared_head_norm;

  // GDP (if is_recr)
  TensorView wq, wk, wv, wo, wg;
  TensorView ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm;

  // MQA + DSA (if !is_recr; reuses wq, wk, wv, wo)
  TensorView idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
  TensorView idx_attn_q_b, idx_attn_k, idx_proj;

  // FFN
  TensorView ffn_norm;
  // Dense FFN (if has_ffn && !has_moe)
  TensorView ffn_up, ffn_down;
  // Latent MXFP4 MoE (if has_moe)
  TensorView ffn_pre_exp_norm;
  TensorView ffn_gate_inp, ffn_exp_probs_b;
  TensorView ffn_latent_down, ffn_latent_up, ffn_routed_norm;
  TensorView ffn_up_exps, ffn_down_exps;
  TensorView ffn_up_shexp, ffn_down_shexp;
};

struct NemoWeights {
  NemoConfig cfg;
  TensorView token_embd;
  TensorView output;
  TensorView output_norm;
  TensorView hc_head_read;
  std::vector<NemoLayerTensors> layers;

  static std::optional<NemoWeights> Bind(const GgufFile& f, std::string* err = nullptr);
};

}  // namespace tobu::nemo
