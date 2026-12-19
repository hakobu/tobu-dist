// tobu-nemochonk: Native HIP Pixtral vision encoder matching llama.cpp mtmd (pixtral.cpp).
#include "vision.hpp"

#include <hip/hip_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "gguf.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

namespace tobu::nemo {

namespace {

__device__ __forceinline__ uint16_t v_f32_to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float v_warp_sum32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__global__ void k_vis_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = v_f32_to_bf16(src[i]);
}

__global__ void __launch_bounds__(256)
k_vis_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
              int n_tokens, int dim, float eps) {
  int t = blockIdx.x;
  if (t >= n_tokens) return;
  int tid = threadIdx.x;
  const float* xt = x + static_cast<size_t>(t) * dim;
  float* ot = out + static_cast<size_t>(t) * dim;

  float ss = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    float v = xt[i];
    ss += v * v;
  }
  __shared__ float sm[8];
  float ws = v_warp_sum32(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ws;
  __syncthreads();
  if (tid < 8) {
    float v = sm[tid];
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = sm[0];
  for (int i = tid; i < dim; i += 256) {
    ot[i] = xt[i] * inv * w[i];
  }
}

__global__ void k_vis_add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void k_vis_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                             uint16_t* __restrict__ out_bf16, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    float y = (g / (1.0f + __expf(-g))) * up[i];
    out_bf16[i] = v_f32_to_bf16(y);
  }
}

// Exact ggml_gelu (tanh approximation) + BF16 cast
__global__ void k_vis_gelu_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst_bf16, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = src[i];
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoef = 0.044715f;
    float y = 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
    dst_bf16[i] = v_f32_to_bf16(y);
  }
}

// Pixtral 2D interleaved-frequency RoPE on Q and K ([n_patches, n_head, d_head=128]).
// Matches mtmd_graph::build_rope_2d(..., interleave_freq=true):
//   dims [0, 64)   rotate adjacent pairs (2j, 2j+1) with pos_h and freq = base^(-2*(2j)/128)
//   dims [64, 128) rotate adjacent pairs (64+2j, 64+2j+1) with pos_w and freq = base^(-2*(2j+1)/128)
__global__ void __launch_bounds__(256)
k_vis_rope_2d(float* __restrict__ q, float* __restrict__ k,
              int n_patches, int w_p, int n_head, int d_head, float freq_base) {
  int p = blockIdx.x;
  int h = blockIdx.y;
  int j = threadIdx.x;  // 0 .. d_head/2 - 1 (0..63)
  int half_pairs = d_head >> 2;  // 32
  if (p >= n_patches || h >= n_head || j >= (d_head >> 1)) return;

  int pos_h = p / w_p;
  int pos_w = p % w_p;
  bool is_w = (j >= half_pairs);
  int pair_idx = is_w ? (j - half_pairs) : j;
  float exp_idx = is_w ? static_cast<float>(2 * pair_idx + 1) : static_cast<float>(2 * pair_idx);
  float inv_freq = powf(freq_base, -2.0f * exp_idx / static_cast<float>(d_head));
  float theta = static_cast<float>(is_w ? pos_w : pos_h) * inv_freq;
  float c = cosf(theta);
  float s = sinf(theta);

  size_t off = (static_cast<size_t>(p) * n_head + h) * d_head + 2 * j;
  float q0 = q[off], q1 = q[off + 1];
  q[off]     = q0 * c - q1 * s;
  q[off + 1] = q0 * s + q1 * c;

  float k0 = k[off], k1 = k[off + 1];
  k[off]     = k0 * c - k1 * s;
  k[off + 1] = k0 * s + k1 * c;
}

// Bidirectional Online-Softmax FlashAttention for ViT (d_head=128, 1 wave32 per query token, 4 queries/block).
// Zero O(N^2) scratch memory, coalesced FP16-staged K/V loads in LDS!
__global__ void __launch_bounds__(128)
k_vis_attn_f32(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
               float* __restrict__ O, int n_pos, int n_head, float scale) {
  constexpr int D = 128;
  constexpr int TK = 32;  // 32 keys staged per tile -> 32*128*4*2 = 32 KB LDS
  int tid  = threadIdx.x;
  int wave = tid >> 5;    // 0..3 -> 4 query tokens per block
  int lane = tid & 31;    // 0..31 -> 4 dims per lane (D=128)
  int h    = blockIdx.y;
  int qt   = blockIdx.x * 4 + wave;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (qt < n_pos) {
    const float* qp = Q + (static_cast<size_t>(qt) * n_head + h) * D + lane * 4;
    float4 q4 = *reinterpret_cast<const float4*>(qp);
    q0 = q4.x * scale; q1 = q4.y * scale; q2 = q4.z * scale; q3 = q4.w * scale;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  __shared__ float sh_k[TK][D];
  __shared__ float sh_v[TK][D];

  for (int k0 = 0; k0 < n_pos; k0 += TK) {
    int tk = min(TK, n_pos - k0);
    // Cooperative load K and V [tk, 128] using float4 (128 threads * 4 floats = 512 floats/step -> 8 steps)
    for (int idx = tid; idx < tk * (D / 4); idx += 128) {
      int kl = idx / (D / 4);
      int d4 = (idx % (D / 4)) * 4;
      size_t off = (static_cast<size_t>(k0 + kl) * n_head + h) * D + d4;
      float4 kv = *reinterpret_cast<const float4*>(K + off);
      float4 vv = *reinterpret_cast<const float4*>(V + off);
      *reinterpret_cast<float4*>(&sh_k[kl][d4]) = kv;
      *reinterpret_cast<float4*>(&sh_v[kl][d4]) = vv;
    }
    __syncthreads();

    if (qt < n_pos) {
      for (int kl = 0; kl < tk; ++kl) {
        float4 k4 = *reinterpret_cast<const float4*>(&sh_k[kl][lane * 4]);
        float dot = v_warp_sum32(q0 * k4.x + q1 * k4.y + q2 * k4.z + q3 * k4.w);
        float new_max = fmaxf(m_max, dot);
        float e_old = (l_sum == 0.0f) ? 0.0f : __expf(m_max - new_max);
        float e_cur = __expf(dot - new_max);
        float4 v4 = *reinterpret_cast<const float4*>(&sh_v[kl][lane * 4]);
        o0 = o0 * e_old + e_cur * v4.x;
        o1 = o1 * e_old + e_cur * v4.y;
        o2 = o2 * e_old + e_cur * v4.z;
        o3 = o3 * e_old + e_cur * v4.w;
        l_sum = l_sum * e_old + e_cur;
        m_max = new_max;
      }
    }
    __syncthreads();
  }

  if (qt < n_pos) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = O + (static_cast<size_t>(qt) * n_head + h) * D + lane * 4;
    float4 out4{o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
    *reinterpret_cast<float4*>(op) = out4;
  }
}

// Exact Pixtral 2x2 spatial patch unfold matching pixtral.cpp:41-52:
//   merged[my * p_x + mx, c * 4 + dy * 2 + dx] = X[(my * 2 + dy) * w_p + (mx * 2 + dx), c]
__global__ void __launch_bounds__(256)
k_vis_spatial_merge_2x2(const float* __restrict__ X, float* __restrict__ merged,
                        int w_p, int p_x, int p_y, int n_embd) {
  int m = blockIdx.x;   // 0 .. p_x * p_y - 1
  int p_total = p_x * p_y;
  if (m >= p_total) return;
  int my = m / p_x;
  int mx = m % p_x;
  int out_dim = n_embd * 4;
  float* dst = merged + static_cast<size_t>(m) * out_dim;

  for (int c = threadIdx.x; c < n_embd; c += 256) {
    int r00 = (my * 2 + 0) * w_p + (mx * 2 + 0);
    int r01 = (my * 2 + 0) * w_p + (mx * 2 + 1);
    int r10 = (my * 2 + 1) * w_p + (mx * 2 + 0);
    int r11 = (my * 2 + 1) * w_p + (mx * 2 + 1);
    dst[c * 4 + 0] = X[static_cast<size_t>(r00) * n_embd + c];
    dst[c * 4 + 1] = X[static_cast<size_t>(r01) * n_embd + c];
    dst[c * 4 + 2] = X[static_cast<size_t>(r10) * n_embd + c];
    dst[c * 4 + 3] = X[static_cast<size_t>(r11) * n_embd + c];
  }
}

// Interleave [IMG_BREAK] embedding after each of the first (p_y - 1) rows and pack to BF16!
__global__ void __launch_bounds__(256)
k_vis_pack_img_break_bf16(const float* __restrict__ proj, const float* __restrict__ img_break,
                          uint16_t* __restrict__ out_bf16, int p_x, int p_y, int proj_dim) {
  int tok = blockIdx.x;
  int n_vis = p_x * p_y + p_y - 1;
  if (tok >= n_vis) return;
  int row_stride = p_x + 1;
  int r = tok / row_stride;
  int c = tok % row_stride;
  const float* src = (c == p_x) ? img_break : (proj + static_cast<size_t>(r * p_x + c) * proj_dim);
  uint16_t* dst = out_bf16 + static_cast<size_t>(tok) * proj_dim;
  for (int i = threadIdx.x; i < proj_dim; i += 256) {
    dst[i] = v_f32_to_bf16(src[i]);
  }
}

void* VisAlloc(std::vector<void*>& list, size_t bytes) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  hipError_t e = hipMalloc(&p, bytes);
  if (e != hipSuccess) {
    (void)hipGetLastError();
    hipError_t e2 = hipMallocManaged(&p, bytes, hipMemAttachGlobal);
    if (e2 != hipSuccess) {
      std::fprintf(stderr, "[tobu-nemochonk] VisAlloc(%zu MiB) failed: hipMalloc=%d(%s) hipMallocManaged=%d(%s)\n",
                   bytes >> 20, int(e), hipGetErrorString(e), int(e2), hipGetErrorString(e2));
      return nullptr;
    }
    (void)hipMemAdvise(p, bytes, hipMemAdviseSetCoarseGrain, 0);
  }
  list.push_back(p);
  return p;
}

// Exact mtmd_image_preprocessor_longest_edge::get_target_size + calc_size_preserved_ratio
void ComputePixtralTargetSize(int src_w, int src_h, const VisionConfig& cfg, int& out_w, int& out_h) {
  int w = src_w;
  int h = src_h;
  const int longest_edge = cfg.preproc_image_size;
  const int align = cfg.patch_size * cfg.spatial_merge_size;  // 28
  const int n_tok_side = (longest_edge + align - 1) / align;  // 55
  const int64_t max_pixels = static_cast<int64_t>(n_tok_side) * n_tok_side * align * align;

  const double ratio = static_cast<double>(std::max(w, h)) / static_cast<double>(longest_edge);
  if (ratio > 1.0) {
    w = std::max(1, static_cast<int>(std::nearbyint(w / ratio)));
    h = std::max(1, static_cast<int>(std::nearbyint(h / ratio)));
  }

  auto ceil_f  = [&](double x) { return static_cast<int>(std::ceil(x / align)) * align; };
  auto floor_f = [&](double x) { return static_cast<int>(std::floor(x / align)) * align; };

  int le = std::min(longest_edge, std::max(w, h));
  double scale = std::min(static_cast<double>(le) / w, static_cast<double>(le) / h);
  int w_bar = std::max(align, ceil_f(w * scale));
  int h_bar = std::max(align, ceil_f(h * scale));

  if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
    double beta = std::sqrt(static_cast<double>(h) * w / static_cast<double>(max_pixels));
    h_bar = std::max(align, floor_f(h / beta));
    w_bar = std::max(align, floor_f(w / beta));
  }
  // Cap each edge at longest_edge aligned down
  int max_aligned = (longest_edge / align) * align;
  w_bar = std::max(align, std::min(w_bar, max_aligned));
  h_bar = std::max(align, std::min(h_bar, max_aligned));
  out_w = w_bar;
  out_h = h_bar;
}

// Exact cv2.INTER_CUBIC on float32 pixels without clipping (matching mtmd_image_f32::resize_bicubic_opencv)
void ResizeBicubicOpencvAndNorm(const uint8_t* rgb, int src_w, int src_h,
                                int dst_w, int dst_h, const VisionConfig& cfg,
                                std::vector<float>& out_chw) {
  out_chw.resize(static_cast<size_t>(3) * dst_h * dst_w);
  auto inv_std0 = 1.0f / cfg.image_std[0];
  auto inv_std1 = 1.0f / cfg.image_std[1];
  auto inv_std2 = 1.0f / cfg.image_std[2];
  const float m0 = cfg.image_mean[0], m1 = cfg.image_mean[1], m2 = cfg.image_mean[2];

  const size_t plane = static_cast<size_t>(dst_h) * dst_w;
  if (src_w == dst_w && src_h == dst_h) {
    for (size_t i = 0; i < plane; ++i) {
      out_chw[0 * plane + i] = (rgb[i * 3 + 0] / 255.0f - m0) * inv_std0;
      out_chw[1 * plane + i] = (rgb[i * 3 + 1] / 255.0f - m1) * inv_std1;
      out_chw[2 * plane + i] = (rgb[i * 3 + 2] / 255.0f - m2) * inv_std2;
    }
    return;
  }

  struct Filter {
    int idx[4];
    float w[4];
  };
  auto build_filters = [](int in_n, int out_n) {
    std::vector<Filter> res(out_n);
    const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
    constexpr float a = -0.75f;
    for (int i = 0; i < out_n; ++i) {
      const float pos = static_cast<float>((i + 0.5) * scale - 0.5);
      const int base = static_cast<int>(std::floor(pos));
      const float x = pos - static_cast<float>(base);
      const float y = 1.0f - x;
      auto& f = res[i];
      for (int j = 0; j < 4; ++j) {
        f.idx[j] = std::max(0, std::min(base + j - 1, in_n - 1));
      }
      f.w[0] = a * x * y * y;
      f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
      f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
      f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
    }
    return res;
  };

  auto cols = build_filters(src_w, dst_w);
  auto rows = build_filters(src_h, dst_h);

  // Separable 2-pass bicubic (10x faster than 4x4 nested loop, mathematically identical!)
  std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
  for (int y = 0; y < src_h; ++y) {
    const uint8_t* src_row = rgb + static_cast<size_t>(y) * src_w * 3;
    float* dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const auto& cf = cols[x];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const uint8_t* p = src_row + cf.idx[i] * 3;
        float w = cf.w[i];
        r += p[0] * w;
        g += p[1] * w;
        b += p[2] * w;
      }
      dst_row[x * 3 + 0] = r;
      dst_row[x * 3 + 1] = g;
      dst_row[x * 3 + 2] = b;
    }
  }

  for (int y = 0; y < dst_h; ++y) {
    const auto& rf = rows[y];
    const float* r0 = tmp.data() + static_cast<size_t>(rf.idx[0]) * dst_w * 3;
    const float* r1 = tmp.data() + static_cast<size_t>(rf.idx[1]) * dst_w * 3;
    const float* r2 = tmp.data() + static_cast<size_t>(rf.idx[2]) * dst_w * 3;
    const float* r3 = tmp.data() + static_cast<size_t>(rf.idx[3]) * dst_w * 3;
    const float w0 = rf.w[0], w1 = rf.w[1], w2 = rf.w[2], w3 = rf.w[3];
    size_t row_off = static_cast<size_t>(y) * dst_w;
    for (int x = 0; x < dst_w; ++x) {
      int x3 = x * 3;
      float vr = (r0[x3 + 0] * w0 + r1[x3 + 0] * w1 + r2[x3 + 0] * w2 + r3[x3 + 0] * w3) / 255.0f;
      float vg = (r0[x3 + 1] * w0 + r1[x3 + 1] * w1 + r2[x3 + 1] * w2 + r3[x3 + 1] * w3) / 255.0f;
      float vb = (r0[x3 + 2] * w0 + r1[x3 + 2] * w1 + r2[x3 + 2] * w2 + r3[x3 + 2] * w3) / 255.0f;
      out_chw[0 * plane + row_off + x] = (vr - m0) * inv_std0;
      out_chw[1 * plane + row_off + x] = (vg - m1) * inv_std1;
      out_chw[2 * plane + row_off + x] = (vb - m2) * inv_std2;
    }
  }
}

void RunBf16Gemm(hipblasHandle_t blas, hipStream_t stream,
                 const uint16_t* w_bf16, const uint16_t* x_bf16, float* out_f32,
                 int M, int N, int K) {
  (void)hipblasSetStream(blas, stream);
  const float alpha = 1.0f;
  const float beta  = 0.0f;
  (void)hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                      M, N, K,
                      &alpha,
                      w_bf16, HIP_R_16BF, K,
                      x_bf16, HIP_R_16BF, K,
                      &beta,
                      out_f32, HIP_R_32F, M,
                      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
}

void RunF32Gemm(hipblasHandle_t blas, hipStream_t stream,
                const float* w_f32, const float* x_f32, float* out_f32,
                int M, int N, int K) {
  (void)hipblasSetStream(blas, stream);
  const float alpha = 1.0f;
  const float beta  = 0.0f;
  (void)hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                     M, N, K,
                     &alpha,
                     w_f32, K,
                     x_f32, K,
                     &beta,
                     out_f32, M);
}

}  // namespace

NemoVisionEncoder::~NemoVisionEncoder() { Unload(); }

void NemoVisionEncoder::Unload() {
  for (void* p : owned_allocs_) {
    if (p) (void)hipFree(p);
  }
  owned_allocs_.clear();
  auto free_sc = [](auto*& ptr) {
    if (ptr) { (void)hipFree(ptr); ptr = nullptr; }
  };
  free_sc(d_patch_in_);
  free_sc(d_x_);
  free_sc(d_norm_);
  free_sc(d_q_);
  free_sc(d_k_);
  free_sc(d_v_);
  free_sc(d_attn_);
  free_sc(d_ff_gate_);
  free_sc(d_ff_up_);
  free_sc(d_bf16_in_);
  free_sc(d_merged_in_);
  free_sc(d_merged_h_);
  free_sc(d_proj_out_);
  free_sc(d_vis_bf16_);
  cap_patches_ = cap_merged_ = cap_vis_ = 0;
  layers_.clear();
  weight_bytes_ = 0;
  loaded_ = false;
}

bool NemoVisionEncoder::Load(const std::string& mmproj_path, hipStream_t stream, hipblasHandle_t blas,
                             std::string* err) {
  Unload();
  stream_ = stream;
  blas_   = blas;

  GgufFile gf;
  if (!gf.Open(mmproj_path, err)) return false;

  std::string proj_type;
  gf.GetStr("clip.projector_type", proj_type);
  if (!proj_type.empty() && proj_type != "pixtral") {
    if (err) *err = "unsupported mmproj projector_type: " + proj_type + " (expected pixtral)";
    return false;
  }

  uint32_t u = 0;
  float f = 0.0f;
  if (gf.GetU32("clip.vision.image_size", u)) cfg_.image_size = static_cast<int>(u);
  if (gf.GetU32("clip.vision.preproc_image_size", u)) cfg_.preproc_image_size = static_cast<int>(u);
  else cfg_.preproc_image_size = cfg_.image_size;
  if (gf.GetU32("clip.vision.patch_size", u)) cfg_.patch_size = static_cast<int>(u);
  if (gf.GetU32("clip.vision.spatial_merge_size", u)) cfg_.spatial_merge_size = static_cast<int>(u);
  if (gf.GetU32("clip.vision.embedding_length", u)) cfg_.n_embd = static_cast<int>(u);
  if (gf.GetU32("clip.vision.feed_forward_length", u)) cfg_.n_ff = static_cast<int>(u);
  if (gf.GetU32("clip.vision.block_count", u)) cfg_.n_layer = static_cast<int>(u);
  if (gf.GetU32("clip.vision.attention.head_count", u)) cfg_.n_head = static_cast<int>(u);
  if (gf.GetU32("clip.vision.projection_dim", u)) cfg_.projection_dim = static_cast<int>(u);
  if (gf.GetF32("clip.vision.attention.layer_norm_epsilon", f)) cfg_.rms_eps = f;
  if (gf.GetF32("clip.rope.freq_base", f)) cfg_.rope_freq_base = f;
  std::vector<float> arr;
  if (gf.GetF32Array("clip.vision.image_mean", arr, 3)) {
    for (int i = 0; i < 3; ++i) cfg_.image_mean[i] = arr[i];
  }
  if (gf.GetF32Array("clip.vision.image_std", arr, 3)) {
    for (int i = 0; i < 3; ++i) cfg_.image_std[i] = arr[i];
  }

  if (cfg_.n_embd / cfg_.n_head != 128 || cfg_.spatial_merge_size != 2) {
    if (err) *err = "unexpected Pixtral geometry (expected d_head=128, spatial_merge_size=2)";
    return false;
  }

  // Two-pass single-slab GPU weight upload: avoids 277 separate ROCr hipMalloc calls & pool overhead.
  struct UploadItem {
    std::string name;
    bool as_f32{false};
    const void** dst_ptr{nullptr};
    const TensorView* tv{nullptr};
    size_t n_elems{0};
    size_t offset{0};
    size_t nbytes{0};
  };
  std::vector<UploadItem> items;
  items.reserve(16 + static_cast<size_t>(cfg_.n_layer) * 9);
  auto add_f32 = [&](std::string name, const float*& dst) {
    items.push_back({std::move(name), true, reinterpret_cast<const void**>(&dst), nullptr, 0, 0, 0});
  };
  auto add_bf16 = [&](std::string name, const uint16_t*& dst) {
    items.push_back({std::move(name), false, reinterpret_cast<const void**>(&dst), nullptr, 0, 0, 0});
  };

  add_f32("v.patch_embd.weight", w_patch_f32_);
  add_f32("v.pre_ln.weight", w_pre_ln_);
  add_f32("mm.input_norm.weight", w_mm_norm_);
  add_f32("mm.patch_merger.weight", w_mm_merger_);
  add_bf16("mm.1.weight", w_mm_1_);
  add_bf16("mm.2.weight", w_mm_2_);
  add_f32("v.token_embd.img_break", w_img_break_);

  layers_.resize(static_cast<size_t>(cfg_.n_layer));
  for (int il = 0; il < cfg_.n_layer; ++il) {
    auto& l = layers_[static_cast<size_t>(il)];
    std::string pfx = "v.blk." + std::to_string(il) + ".";
    add_f32(pfx + "ln1.weight", l.ln1);
    add_f32(pfx + "ln2.weight", l.ln2);
    add_bf16(pfx + "attn_q.weight", l.wq);
    add_bf16(pfx + "attn_k.weight", l.wk);
    add_bf16(pfx + "attn_v.weight", l.wv);
    add_bf16(pfx + "attn_out.weight", l.wo);
    add_bf16(pfx + "ffn_gate.weight", l.wgate);
    add_bf16(pfx + "ffn_up.weight", l.wup);
    add_bf16(pfx + "ffn_down.weight", l.wdown);
  }

  size_t total_slab = 0;
  for (auto& it : items) {
    const TensorView* tv = gf.FindTensor(it.name);
    if (!tv) {
      if (err) *err = "missing mmproj tensor: " + it.name;
      Unload();
      return false;
    }
    size_t n_elems = 1;
    for (uint32_t d = 0; d < tv->n_dims; ++d) n_elems *= tv->ne[d];
    it.tv = tv;
    it.n_elems = n_elems;
    it.nbytes = n_elems * (it.as_f32 ? sizeof(float) : sizeof(uint16_t));
    total_slab = (total_slab + 255u) & ~size_t(255u);
    it.offset = total_slab;
    total_slab += it.nbytes;
  }

  uint8_t* slab = static_cast<uint8_t*>(VisAlloc(owned_allocs_, total_slab));
  if (!slab) {
    if (err) *err = "OOM allocating vision weight slab (" + std::to_string(total_slab >> 20) + " MiB)";
    Unload();
    return false;
  }

  std::vector<float> tmp_f32;
  std::vector<uint16_t> tmp_bf16;
  for (auto& it : items) {
    uint8_t* dst = slab + it.offset;
    const TensorView* tv = it.tv;
    if (it.as_f32) {
      if (tv->type == GgmlType::F32) {
        if (hipMemcpy(dst, tv->data, it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else if (tv->type == GgmlType::BF16) {
        tmp_f32.resize(it.n_elems);
        const auto* s = reinterpret_cast<const uint16_t*>(tv->data);
        for (size_t i = 0; i < it.n_elems; ++i) tmp_f32[i] = Bf16ToF32(s[i]);
        if (hipMemcpy(dst, tmp_f32.data(), it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else if (tv->type == GgmlType::F16) {
        tmp_f32.resize(it.n_elems);
        const auto* s = reinterpret_cast<const uint16_t*>(tv->data);
        for (size_t i = 0; i < it.n_elems; ++i) tmp_f32[i] = F16ToF32(s[i]);
        if (hipMemcpy(dst, tmp_f32.data(), it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else {
        if (err) *err = "unsupported dtype for " + it.name;
        Unload();
        return false;
      }
    } else {
      if (tv->type == GgmlType::BF16) {
        if (hipMemcpy(dst, tv->data, it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else if (tv->type == GgmlType::F32) {
        tmp_bf16.resize(it.n_elems);
        const auto* s = reinterpret_cast<const float*>(tv->data);
        for (size_t i = 0; i < it.n_elems; ++i) {
          uint32_t u32; std::memcpy(&u32, &s[i], 4);
          u32 += 0x7FFFu + ((u32 >> 16) & 1u);
          tmp_bf16[i] = static_cast<uint16_t>(u32 >> 16);
        }
        if (hipMemcpy(dst, tmp_bf16.data(), it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else if (tv->type == GgmlType::F16) {
        tmp_bf16.resize(it.n_elems);
        const auto* s = reinterpret_cast<const uint16_t*>(tv->data);
        for (size_t i = 0; i < it.n_elems; ++i) {
          float fv = F16ToF32(s[i]);
          uint32_t u32; std::memcpy(&u32, &fv, 4);
          u32 += 0x7FFFu + ((u32 >> 16) & 1u);
          tmp_bf16[i] = static_cast<uint16_t>(u32 >> 16);
        }
        if (hipMemcpy(dst, tmp_bf16.data(), it.nbytes, hipMemcpyHostToDevice) != hipSuccess) { Unload(); return false; }
      } else {
        if (err) *err = "unsupported dtype for " + it.name;
        Unload();
        return false;
      }
    }
    *it.dst_ptr = dst;
  }
  weight_bytes_ = total_slab;
  gf.Close();

  loaded_ = true;
  std::fprintf(stderr,
               "[tobu-nemochonk] Vision mmproj loaded (%s): Pixtral %d layers, dim=%d, ff=%d, proj=%d, patch=%d, merge=%d, max_edge=%d, weights=%.2f GiB\n",
               mmproj_path.c_str(), cfg_.n_layer, cfg_.n_embd, cfg_.n_ff, cfg_.projection_dim,
               cfg_.patch_size, cfg_.spatial_merge_size, cfg_.preproc_image_size,
               static_cast<double>(weight_bytes_) / (1024.0 * 1024.0 * 1024.0));
  return true;
}

bool NemoVisionEncoder::EnsureScratch(int n_patches, int n_merged, int n_vis, std::string* err) {
  auto realloc_buf = [&](auto*& ptr, size_t elems) -> bool {
    if (ptr) { (void)hipFree(ptr); ptr = nullptr; }
    size_t nb = elems * sizeof(*ptr);
    void* p = nullptr;
    if (hipMalloc(&p, nb) != hipSuccess) {
      (void)hipGetLastError();
      if (hipMallocManaged(&p, nb, hipMemAttachGlobal) != hipSuccess) {
        if (err) *err = "OOM allocating vision scratch";
        return false;
      }
      (void)hipMemAdvise(p, nb, hipMemAdviseSetCoarseGrain, 0);
    }
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
    return true;
  };

  if (n_patches > cap_patches_) {
    int np = std::max(n_patches, 1024);
    int patch_k = 3 * cfg_.patch_size * cfg_.patch_size;
    if (!realloc_buf(d_patch_in_, static_cast<size_t>(np) * patch_k) ||
        !realloc_buf(d_x_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_norm_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_q_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_k_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_v_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_attn_, static_cast<size_t>(np) * cfg_.n_embd) ||
        !realloc_buf(d_ff_gate_, static_cast<size_t>(np) * cfg_.n_ff) ||
        !realloc_buf(d_ff_up_, static_cast<size_t>(np) * cfg_.n_ff) ||
        !realloc_buf(d_bf16_in_, static_cast<size_t>(np) * std::max(cfg_.n_ff, cfg_.projection_dim))) {
      return false;
    }
    cap_patches_ = np;
  }
  if (n_merged > cap_merged_) {
    int nm = std::max(n_merged, 256);
    if (!realloc_buf(d_merged_in_, static_cast<size_t>(nm) * cfg_.n_embd * 4) ||
        !realloc_buf(d_merged_h_, static_cast<size_t>(nm) * cfg_.projection_dim) ||
        !realloc_buf(d_proj_out_, static_cast<size_t>(nm) * cfg_.projection_dim)) {
      return false;
    }
    cap_merged_ = nm;
  }
  if (n_vis > cap_vis_) {
    int nv = std::max(n_vis, 256);
    if (!realloc_buf(d_vis_bf16_, static_cast<size_t>(nv) * cfg_.projection_dim)) {
      return false;
    }
    cap_vis_ = nv;
  }
  return true;
}

bool NemoVisionEncoder::EncodeImageBytes(const uint8_t* data, size_t len,
                                         std::vector<uint16_t>& out_bf16,
                                         int& out_n_vis, int& out_w, int& out_h,
                                         std::string* err) {
  if (!loaded_) {
    if (err) *err = "vision encoder not loaded";
    return false;
  }
  if (!data || len == 0 || len > (64u << 20)) {
    if (err) *err = "invalid image payload size";
    return false;
  }
  int w = 0, h = 0, ch = 0;
  // Decode as RGBA so transparent PNGs composite cleanly over white (like Pillow/mtmd)
  unsigned char* rgba = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &ch, 4);
  if (!rgba || w <= 0 || h <= 0) {
    if (rgba) stbi_image_free(rgba);
    if (err) *err = std::string("stb_image decode failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
    return false;
  }
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
    unsigned a = rgba[i * 4 + 3];
    if (a == 255) {
      rgb[i * 3 + 0] = rgba[i * 4 + 0];
      rgb[i * 3 + 1] = rgba[i * 4 + 1];
      rgb[i * 3 + 2] = rgba[i * 4 + 2];
    } else {
      unsigned inv = 255 - a;
      rgb[i * 3 + 0] = static_cast<uint8_t>((rgba[i * 4 + 0] * a + 255 * inv + 127) / 255);
      rgb[i * 3 + 1] = static_cast<uint8_t>((rgba[i * 4 + 1] * a + 255 * inv + 127) / 255);
      rgb[i * 3 + 2] = static_cast<uint8_t>((rgba[i * 4 + 2] * a + 255 * inv + 127) / 255);
    }
  }
  stbi_image_free(rgba);
  return EncodeRgb(rgb.data(), w, h, out_bf16, out_n_vis, out_w, out_h, err);
}

bool NemoVisionEncoder::EncodeRgb(const uint8_t* rgb, int w, int h,
                                  std::vector<uint16_t>& out_bf16,
                                  int& out_n_vis, int& out_w, int& out_h,
                                  std::string* err) {
  if (!loaded_) {
    if (err) *err = "vision encoder not loaded";
    return false;
  }
  int dst_w = 0, dst_h = 0;
  ComputePixtralTargetSize(w, h, cfg_, dst_w, dst_h);
  out_w = dst_w;
  out_h = dst_h;

  std::vector<float> chw;
  ResizeBicubicOpencvAndNorm(rgb, w, h, dst_w, dst_h, cfg_, chw);

  const int ps = cfg_.patch_size;  // 14
  const int w_p = dst_w / ps;
  const int h_p = dst_h / ps;
  const int n_patches = w_p * h_p;
  const int p_x = w_p / cfg_.spatial_merge_size;
  const int p_y = h_p / cfg_.spatial_merge_size;
  const int n_merged = p_x * p_y;
  const int n_vis = n_merged + p_y - 1;
  const int patch_k = 3 * ps * ps;  // 588
  out_n_vis = n_vis;

  if (!EnsureScratch(n_patches, n_merged, n_vis, err)) return false;

  // Pack [n_patches, 3*14*14] on host (exact ggml_conv_2d im2col order: [c, ky, kx])
  std::vector<float> patch_in(static_cast<size_t>(n_patches) * patch_k);
  const size_t plane = static_cast<size_t>(dst_h) * dst_w;
  for (int py = 0; py < h_p; ++py) {
    for (int px = 0; px < w_p; ++px) {
      float* dst = patch_in.data() + static_cast<size_t>(py * w_p + px) * patch_k;
      for (int c = 0; c < 3; ++c) {
        const float* pl = chw.data() + c * plane;
        for (int ky = 0; ky < ps; ++ky) {
          const float* row = pl + static_cast<size_t>(py * ps + ky) * dst_w + px * ps;
          std::memcpy(dst + (c * ps + ky) * ps, row, static_cast<size_t>(ps) * sizeof(float));
        }
      }
    }
  }

  // 1) Upload patches & Patch Conv2D GEMM: W_patch [2048, 588] @ X [588, n_patches] -> d_x_ [n_patches, 2048]
  if (hipMemcpyAsync(d_patch_in_, patch_in.data(), patch_in.size() * sizeof(float),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (err) *err = "hipMemcpyAsync patch_in failed";
    return false;
  }
  RunF32Gemm(blas_, stream_, w_patch_f32_, d_patch_in_, d_x_, cfg_.n_embd, n_patches, patch_k);

  // 2) Pre-RMSNorm
  hipLaunchKernelGGL(k_vis_rmsnorm, dim3(n_patches), dim3(256), 0, stream_,
                     d_x_, w_pre_ln_, d_x_, n_patches, cfg_.n_embd, cfg_.rms_eps);

  const int d_head = cfg_.n_embd / cfg_.n_head;  // 128
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_head));
  const size_t n_xe = static_cast<size_t>(n_patches) * cfg_.n_embd;
  const size_t n_xff = static_cast<size_t>(n_patches) * cfg_.n_ff;

  // 3) 30 Pixtral ViT blocks
  for (int il = 0; il < cfg_.n_layer; ++il) {
    const auto& l = layers_[static_cast<size_t>(il)];

    hipLaunchKernelGGL(k_vis_rmsnorm, dim3(n_patches), dim3(256), 0, stream_,
                       d_x_, l.ln1, d_norm_, n_patches, cfg_.n_embd, cfg_.rms_eps);
    hipLaunchKernelGGL(k_vis_f32_to_bf16, dim3((n_xe + 255) / 256), dim3(256), 0, stream_,
                       d_norm_, d_bf16_in_, n_xe);

    RunBf16Gemm(blas_, stream_, l.wq, d_bf16_in_, d_q_, cfg_.n_embd, n_patches, cfg_.n_embd);
    RunBf16Gemm(blas_, stream_, l.wk, d_bf16_in_, d_k_, cfg_.n_embd, n_patches, cfg_.n_embd);
    RunBf16Gemm(blas_, stream_, l.wv, d_bf16_in_, d_v_, cfg_.n_embd, n_patches, cfg_.n_embd);

    hipLaunchKernelGGL(k_vis_rope_2d, dim3(n_patches, cfg_.n_head), dim3(d_head / 2), 0, stream_,
                       d_q_, d_k_, n_patches, w_p, cfg_.n_head, d_head, cfg_.rope_freq_base);

    hipLaunchKernelGGL(k_vis_attn_f32, dim3((n_patches + 3) / 4, cfg_.n_head), dim3(128), 0, stream_,
                       d_q_, d_k_, d_v_, d_attn_, n_patches, cfg_.n_head, attn_scale);

    hipLaunchKernelGGL(k_vis_f32_to_bf16, dim3((n_xe + 255) / 256), dim3(256), 0, stream_,
                       d_attn_, d_bf16_in_, n_xe);
    RunBf16Gemm(blas_, stream_, l.wo, d_bf16_in_, d_norm_, cfg_.n_embd, n_patches, cfg_.n_embd);
    hipLaunchKernelGGL(k_vis_add_inplace, dim3((n_xe + 255) / 256), dim3(256), 0, stream_,
                       d_x_, d_norm_, n_xe);

    // FFN (SwiGLU)
    hipLaunchKernelGGL(k_vis_rmsnorm, dim3(n_patches), dim3(256), 0, stream_,
                       d_x_, l.ln2, d_norm_, n_patches, cfg_.n_embd, cfg_.rms_eps);
    hipLaunchKernelGGL(k_vis_f32_to_bf16, dim3((n_xe + 255) / 256), dim3(256), 0, stream_,
                       d_norm_, d_bf16_in_, n_xe);
    RunBf16Gemm(blas_, stream_, l.wgate, d_bf16_in_, d_ff_gate_, cfg_.n_ff, n_patches, cfg_.n_embd);
    RunBf16Gemm(blas_, stream_, l.wup,   d_bf16_in_, d_ff_up_,   cfg_.n_ff, n_patches, cfg_.n_embd);
    hipLaunchKernelGGL(k_vis_swiglu, dim3((n_xff + 255) / 256), dim3(256), 0, stream_,
                       d_ff_gate_, d_ff_up_, d_bf16_in_, n_xff);
    RunBf16Gemm(blas_, stream_, l.wdown, d_bf16_in_, d_norm_, cfg_.n_embd, n_patches, cfg_.n_ff);
    hipLaunchKernelGGL(k_vis_add_inplace, dim3((n_xe + 255) / 256), dim3(256), 0, stream_,
                       d_x_, d_norm_, n_xe);
  }

  // 4) Spatial 2x2 patch merger: mm.input_norm -> unfold [n_merged, 8192] -> mm.patch_merger [2048, 8192]
  hipLaunchKernelGGL(k_vis_rmsnorm, dim3(n_patches), dim3(256), 0, stream_,
                     d_x_, w_mm_norm_, d_norm_, n_patches, cfg_.n_embd, cfg_.rms_eps);
  hipLaunchKernelGGL(k_vis_spatial_merge_2x2, dim3(n_merged), dim3(256), 0, stream_,
                     d_norm_, d_merged_in_, w_p, p_x, p_y, cfg_.n_embd);
  RunF32Gemm(blas_, stream_, w_mm_merger_, d_merged_in_, d_x_, cfg_.n_embd, n_merged, cfg_.n_embd * 4);

  // 5) Multimodal projector: mm.1 [3072, 2048] -> GELU -> mm.2 [3072, 3072]
  const size_t n_me = static_cast<size_t>(n_merged) * cfg_.n_embd;
  const size_t n_mp = static_cast<size_t>(n_merged) * cfg_.projection_dim;
  hipLaunchKernelGGL(k_vis_f32_to_bf16, dim3((n_me + 255) / 256), dim3(256), 0, stream_,
                     d_x_, d_bf16_in_, n_me);
  RunBf16Gemm(blas_, stream_, w_mm_1_, d_bf16_in_, d_merged_h_, cfg_.projection_dim, n_merged, cfg_.n_embd);
  hipLaunchKernelGGL(k_vis_gelu_bf16, dim3((n_mp + 255) / 256), dim3(256), 0, stream_,
                     d_merged_h_, d_bf16_in_, n_mp);
  RunBf16Gemm(blas_, stream_, w_mm_2_, d_bf16_in_, d_proj_out_, cfg_.projection_dim, n_merged, cfg_.projection_dim);

  // 6) Interleave [IMG_BREAK] after each of the first (p_y - 1) rows and pack to BF16
  hipLaunchKernelGGL(k_vis_pack_img_break_bf16, dim3(n_vis), dim3(256), 0, stream_,
                     d_proj_out_, w_img_break_, d_vis_bf16_, p_x, p_y, cfg_.projection_dim);

  out_bf16.resize(static_cast<size_t>(n_vis) * cfg_.projection_dim);
  if (hipMemcpyAsync(out_bf16.data(), d_vis_bf16_, out_bf16.size() * sizeof(uint16_t),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess) {
    if (err) *err = "hipMemcpyAsync vision output failed";
    return false;
  }
  return true;
}

}  // namespace tobu::nemo
