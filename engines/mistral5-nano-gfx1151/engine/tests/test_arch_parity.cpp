// Isolated cross-architecture (gfx1151 vs gfx1201) kernel parity test with identical inputs.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels.hpp"

using namespace tobu::nemo;

struct DiffStats {
  double max_abs{0.0};
  int    max_idx{0};
  int    n_diff{0};
  int    n_total{0};
  bool   zero_ulp{true};
};

static DiffStats CompareF32(const std::vector<float>& a, const std::vector<float>& b) {
  DiffStats s;
  s.n_total = static_cast<int>(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      s.zero_ulp = false;
      ++s.n_diff;
    }
    double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > s.max_abs) {
      s.max_abs = d;
      s.max_idx = static_cast<int>(i);
    }
  }
  return s;
}

static void PrintResult(const char* name, const DiffStats& s) {
  std::printf("  %-34s : zero_ulp=%-5s max_abs=%.6e diff_elems=%d/%d (idx=%d)\n",
              name, s.zero_ulp ? "TRUE" : "FALSE", s.max_abs, s.n_diff, s.n_total, s.max_idx);
}

static uint16_t F32ToBf16Host(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static uint16_t F32ToF16Host(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 2) {
    std::fprintf(stderr, "Need 2 HIP devices (found %d)\n", ndev);
    return 1;
  }
  int dev_igpu = -1, dev_r9700 = -1;
  for (int d = 0; d < ndev; ++d) {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, d);
    std::string arch(p.gcnArchName);
    std::printf("Device %d: %s (%s)\n", d, p.name, p.gcnArchName);
    if (arch.find("gfx1151") != std::string::npos) dev_igpu = d;
    if (arch.find("gfx1201") != std::string::npos) dev_r9700 = d;
  }
  if (dev_igpu < 0 || dev_r9700 < 0) {
    std::fprintf(stderr, "Could not find both gfx1151 and gfx1201\n");
    return 1;
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::printf("\n=== Isolated Kernel Parity: gfx1151 (dev %d) vs gfx1201 (dev %d) ===\n", dev_igpu, dev_r9700);

  // 1) k_gemm_planar_q8_wmma (d_wmma_i8, n=31, M=512, K=3072)
  {
    const int M = 512, N = 31, K = 3072;
    std::vector<uint16_t> h_w_bf16(M * K);
    std::vector<float> h_x(N * K);
    for (auto& v : h_w_bf16) v = F32ToBf16Host(dist(rng));
    for (auto& v : h_x) v = dist(rng);

    std::vector<float> out[2];
    for (int di = 0; di < 2; ++di) {
      int dev = (di == 0) ? dev_igpu : dev_r9700;
      hipSetDevice(dev);
      hipStream_t s; hipStreamCreate(&s);
      uint16_t* d_wb; float* d_x; float* d_o;
      int8_t* d_wi; uint16_t* d_ws; int8_t* d_xi; float* d_xs;
      int stride = K + 128;
      hipMalloc(&d_wb, M * K * 2);
      hipMalloc(&d_x, N * K * 4);
      hipMalloc(&d_o, N * M * 4);
      hipMalloc(&d_wi, static_cast<size_t>(M) * stride);
      hipMalloc(&d_ws, static_cast<size_t>(M / 32) * (K / 32) * 32 * 2);
      hipMalloc(&d_xi, N * K);
      hipMalloc(&d_xs, N * (K / 32) * 4);
      hipMemcpy(d_wb, h_w_bf16.data(), M * K * 2, hipMemcpyHostToDevice);
      hipMemcpy(d_x, h_x.data(), N * K * 4, hipMemcpyHostToDevice);
      PlanarQ8 pq{d_wi, d_ws, stride};
      PlanarActQ8 px{d_xi, d_xs};
      LaunchRepackBf16ToPlanarQ8(d_wb, pq, M, K, s);
      LaunchQuantizePlanarQ8(d_x, px, N, K, s);
      LaunchLinearPlanarQ8(pq, px, d_o, M, N, K, s, false, 16.0f);
      hipStreamSynchronize(s);
      out[di].resize(N * M);
      hipMemcpy(out[di].data(), d_o, N * M * 4, hipMemcpyDeviceToHost);
      hipFree(d_wb); hipFree(d_x); hipFree(d_o); hipFree(d_wi); hipFree(d_ws); hipFree(d_xi); hipFree(d_xs);
      hipStreamDestroy(s);
    }
    PrintResult("1. k_gemm_planar_q8_wmma (n=31)", CompareF32(out[0], out[1]));
  }

  // 2) k_gemm_bf16_tile_product (wmma_bf16, n=128, M=512, K=3072)
  {
    const int M = 512, N = 128, K = 3072;
    std::vector<uint16_t> h_w_bf16(M * K);
    std::vector<float> h_x(N * K);
    for (auto& v : h_w_bf16) v = F32ToBf16Host(dist(rng));
    for (auto& v : h_x) v = dist(rng);

    std::vector<float> out[2];
    for (int di = 0; di < 2; ++di) {
      int dev = (di == 0) ? dev_igpu : dev_r9700;
      hipSetDevice(dev);
      hipStream_t s; hipStreamCreate(&s);
      uint16_t* d_wb; float* d_x; float* d_o;
      int8_t* d_wi; uint16_t* d_ws; uint16_t* d_xp; uint16_t* d_wp;
      int stride = K + 128;
      hipMalloc(&d_wb, M * K * 2);
      hipMalloc(&d_x, N * K * 4);
      hipMalloc(&d_o, N * M * 4);
      hipMalloc(&d_wi, static_cast<size_t>(M) * stride);
      hipMalloc(&d_ws, static_cast<size_t>(M / 32) * (K / 32) * 32 * 2);
      hipMalloc(&d_xp, N * K * 2);
      hipMalloc(&d_wp, M * K * 2);
      hipMemcpy(d_wb, h_w_bf16.data(), M * K * 2, hipMemcpyHostToDevice);
      hipMemcpy(d_x, h_x.data(), N * K * 4, hipMemcpyHostToDevice);
      PlanarQ8 pq{d_wi, d_ws, stride};
      LaunchRepackBf16ToPlanarQ8(d_wb, pq, M, K, s);
      LaunchPackF32ToBf16Panel(d_x, d_xp, N, K, s);
      LaunchExpandPlanarQ8ToBf16Panel(pq, d_wp, M, K, s);
      LaunchGemmBf16TileProduct(d_xp, d_wp, d_o, N, M, K, false, 16.0f, s);
      hipStreamSynchronize(s);
      out[di].resize(N * M);
      hipMemcpy(out[di].data(), d_o, N * M * 4, hipMemcpyDeviceToHost);
      hipFree(d_wb); hipFree(d_x); hipFree(d_o); hipFree(d_wi); hipFree(d_ws); hipFree(d_xp); hipFree(d_wp);
      hipStreamDestroy(s);
    }
    PrintResult("2. k_gemm_bf16_tile_product (n=128)", CompareF32(out[0], out[1]));
  }

  // 3) k_mqa_attn_gather128 (d_wmma_f16, n=31, H=16, D=256)
  {
    const int N = 31, H = 16, D = 256;
    std::vector<float> h_q(N * H * D);
    std::vector<uint16_t> h_k(N * D), h_v(N * D);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_k) v = F32ToF16Host(dist(rng));
    for (auto& v : h_v) v = F32ToF16Host(dist(rng));

    std::vector<float> out[2];
    for (int di = 0; di < 2; ++di) {
      int dev = (di == 0) ? dev_igpu : dev_r9700;
      hipSetDevice(dev);
      hipStream_t s; hipStreamCreate(&s);
      float* d_q; uint16_t* d_k; uint16_t* d_v; float* d_o;
      hipMalloc(&d_q, h_q.size() * 4);
      hipMalloc(&d_k, h_k.size() * 2);
      hipMalloc(&d_v, h_v.size() * 2);
      hipMalloc(&d_o, h_q.size() * 4);
      hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice);
      hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice);
      LaunchMqaAttention(d_q, d_k, d_v, nullptr, d_o, nullptr, N, 0, N, 2048, H, D, s, TreeFork{}, nullptr, N);
      hipStreamSynchronize(s);
      out[di].resize(h_q.size());
      hipMemcpy(out[di].data(), d_o, h_q.size() * 4, hipMemcpyDeviceToHost);
      hipFree(d_q); hipFree(d_k); hipFree(d_v); hipFree(d_o);
      hipStreamDestroy(s);
    }
    PrintResult("3. k_mqa_attn_gather128 (n=31)", CompareF32(out[0], out[1]));
  }

  // 4) k_gdp_fused_prefill_8lane (n=31, h=24, d=128, v=64, r=3)
  {
    const int N = 31, H = 24, D = 128, V = 64, R = 3;
    const int C = H * (D + D * R + V * R);
    std::vector<float> h_q(N * H * D), h_k(N * H * D * R), h_v(N * H * V * R), h_g(N * H * V);
    std::vector<float> h_a(N * H), h_b(N * H * R), h_cw(4 * C), h_sa(H), h_dt(H), h_sn(V);
    for (auto& v : h_q) v = dist(rng) * 0.5f;
    for (auto& v : h_k) v = dist(rng) * 0.5f;
    for (auto& v : h_v) v = dist(rng) * 0.5f;
    for (auto& v : h_g) v = dist(rng) * 0.5f;
    for (auto& v : h_a) v = dist(rng) * 0.5f;
    for (auto& v : h_b) v = dist(rng) * 0.5f;
    for (auto& v : h_cw) v = dist(rng) * 0.25f;
    for (auto& v : h_sa) v = -0.1f;
    for (auto& v : h_dt) v = 0.0f;
    for (auto& v : h_sn) v = 1.0f;

    std::vector<float> out[2];
    for (int di = 0; di < 2; ++di) {
      int dev = (di == 0) ? dev_igpu : dev_r9700;
      hipSetDevice(dev);
      hipStream_t s; hipStreamCreate(&s);
      float *dq, *dk, *dv, *dg, *da, *db, *dcw, *dsa, *ddt, *dsn, *dcs, *dst, *dout;
      hipMalloc(&dq, h_q.size() * 4); hipMalloc(&dk, h_k.size() * 4); hipMalloc(&dv, h_v.size() * 4);
      hipMalloc(&dg, h_g.size() * 4); hipMalloc(&da, h_a.size() * 4); hipMalloc(&db, h_b.size() * 4);
      hipMalloc(&dcw, h_cw.size() * 4); hipMalloc(&dsa, h_sa.size() * 4); hipMalloc(&ddt, h_dt.size() * 4);
      hipMalloc(&dsn, h_sn.size() * 4);
      hipMalloc(&dcs, 3 * C * 4); hipMemset(dcs, 0, 3 * C * 4);
      hipMalloc(&dst, H * V * D * 4); hipMemset(dst, 0, H * V * D * 4);
      hipMalloc(&dout, N * H * V * 4);
      hipMemcpy(dq, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dk, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dv, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dg, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(da, h_a.data(), h_a.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(db, h_b.data(), h_b.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dcw, h_cw.data(), h_cw.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dsa, h_sa.data(), h_sa.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(ddt, h_dt.data(), h_dt.size() * 4, hipMemcpyHostToDevice);
      hipMemcpy(dsn, h_sn.data(), h_sn.size() * 4, hipMemcpyHostToDevice);
      LaunchGdpFusedPrefill8Lane(dq, dk, dv, dg, false, da, db, dcw, dsa, ddt, dsn, 0.0f, 1e-6f,
                                 dcs, dst, dout, nullptr, N, H, s);
      hipStreamSynchronize(s);
      out[di].resize(N * H * V);
      hipMemcpy(out[di].data(), dout, N * H * V * 4, hipMemcpyDeviceToHost);
      hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dg); hipFree(da); hipFree(db);
      hipFree(dcw); hipFree(dsa); hipFree(ddt); hipFree(dsn); hipFree(dcs); hipFree(dst); hipFree(dout);
      hipStreamDestroy(s);
    }
    PrintResult("4. k_gdp_fused_prefill_8lane (n=31)", CompareF32(out[0], out[1]));
  }

  return 0;
}
