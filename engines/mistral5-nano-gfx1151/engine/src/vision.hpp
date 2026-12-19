// tobu-nemochonk: Native HIP Pixtral vision encoder for Mistral 5 Nano (mmproj-BF16.gguf).
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tobu::nemo {

struct VisionConfig {
  int image_size{1540};
  int preproc_image_size{1540};
  int patch_size{14};
  int spatial_merge_size{2};
  int n_embd{2048};
  int n_ff{6144};
  int n_layer{30};
  int n_head{16};
  int projection_dim{3072};
  float rms_eps{1e-5f};
  float rope_freq_base{10000.0f};
  float image_mean[3]{0.48145467042922974f, 0.45782750844955444f, 0.40821072459220886f};
  float image_std[3]{0.2686295509338379f, 0.2613025903701782f, 0.27577710151672363f};
};

class NemoVisionEncoder {
 public:
  NemoVisionEncoder() = default;
  ~NemoVisionEncoder();
  NemoVisionEncoder(const NemoVisionEncoder&) = delete;
  NemoVisionEncoder& operator=(const NemoVisionEncoder&) = delete;

  bool Load(const std::string& mmproj_path, hipStream_t stream, hipblasHandle_t blas,
            std::string* err = nullptr);
  void Unload();

  bool IsLoaded() const noexcept { return loaded_; }
  const VisionConfig& Config() const noexcept { return cfg_; }
  size_t WeightBytesGpu() const noexcept { return weight_bytes_; }

  // Decode encoded image bytes (PNG/JPEG/BMP/GIF), preprocess with exact Pixtral OpenCV bicubic,
  // run 30-layer ViT + 2x2 merger + GELU projector + [IMG_BREAK] interleaving.
  // Returns out_bf16 [out_n_vis * projection_dim] ready for direct injection into NemoEngine.
  bool EncodeImageBytes(const uint8_t* data, size_t len,
                        std::vector<uint16_t>& out_bf16,
                        int& out_n_vis, int& out_w, int& out_h,
                        std::string* err = nullptr);

  // Encode from already-decoded RGB uint8 pixels [H, W, 3]
  bool EncodeRgb(const uint8_t* rgb, int w, int h,
                 std::vector<uint16_t>& out_bf16,
                 int& out_n_vis, int& out_w, int& out_h,
                 std::string* err = nullptr);

 private:
  struct VisLayer {
    const float* ln1{nullptr};
    const float* ln2{nullptr};
    const uint16_t* wq{nullptr};
    const uint16_t* wk{nullptr};
    const uint16_t* wv{nullptr};
    const uint16_t* wo{nullptr};
    const uint16_t* wgate{nullptr};
    const uint16_t* wup{nullptr};
    const uint16_t* wdown{nullptr};
  };

  bool EnsureScratch(int n_patches, int n_merged, int n_vis, std::string* err);

  bool loaded_{false};
  VisionConfig cfg_{};
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  size_t weight_bytes_{0};
  std::vector<void*> owned_allocs_;

  // Top-level GPU weights
  const float*    w_patch_f32_{nullptr};   // [2048, 588] F32
  const float*    w_pre_ln_{nullptr};      // [2048] F32
  const float*    w_mm_norm_{nullptr};     // [2048] F32
  const float*    w_mm_merger_{nullptr};   // [2048, 8192] F32
  const uint16_t* w_mm_1_{nullptr};        // [3072, 2048] BF16
  const uint16_t* w_mm_2_{nullptr};        // [3072, 3072] BF16
  const float*    w_img_break_{nullptr};   // [3072] F32
  std::vector<VisLayer> layers_;

  // Dynamic activation scratch (resized on demand, freed in Unload)
  int cap_patches_{0};
  int cap_merged_{0};
  int cap_vis_{0};
  float*    d_patch_in_{nullptr};   // [n_patches, 588]
  float*    d_x_{nullptr};          // [n_patches, 2048]
  float*    d_norm_{nullptr};       // [n_patches, 2048]
  float*    d_q_{nullptr};          // [n_patches, 2048]
  float*    d_k_{nullptr};          // [n_patches, 2048]
  float*    d_v_{nullptr};          // [n_patches, 2048]
  float*    d_attn_{nullptr};       // [n_patches, 2048]
  float*    d_ff_gate_{nullptr};    // [n_patches, 6144]
  float*    d_ff_up_{nullptr};      // [n_patches, 6144]
  uint16_t* d_bf16_in_{nullptr};    // [n_patches, 6144]
  float*    d_merged_in_{nullptr};  // [n_merged, 8192]
  float*    d_merged_h_{nullptr};   // [n_merged, 3072]
  float*    d_proj_out_{nullptr};   // [n_merged, 3072]
  uint16_t* d_vis_bf16_{nullptr};   // [n_vis, 3072]
};

}  // namespace tobu::nemo
