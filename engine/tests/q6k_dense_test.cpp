// TOB-87: Q6_K on the HIP side, checked against the CPU reference dequant
// (gufo ggml_dequant: Q6Value / DequantizeRow) on small matrices. The Unsloth
// UD 3.1 IQ3_XXS model stores token_embd, output and the dense trunk
// (attention, SSM in/out, shared expert gate/up) as Q6_K.
//
//  1. EmbedTokens (token_embd lookup, new in TOB-87): every element bit for
//     bit equal to the CPU dequant, for every stream copy. Q8_0 and IQ4_XS
//     (today's token_embd formats) as bitwise controls.
//  2. Decode GEMV (fniq_mmq_dense_vec_preq, Q6_K): against a CPU dot of the
//     dequantized weights with the decoded Q8_1 activations (the kernel's own
//     input), plus row independence: each row of an 8-row call equals the
//     1-row call bit for bit (decode and verification agree).
//  3. Prefill F16 GEMM (DenseF16Gemm, Q6_K): against a CPU dot with the F16
//     activations, over the tile plans the trunk shapes take.
//  4. Prefill MMQ GEMM (fniq_mmq_dense, Q6_K; wide K over the F16 route's
//     limit, e.g. ssm_out): against the float reference, loose.
//
// tobu_fnx_q6k_dense_test [--quick]   (exit 0 = every check passed)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include "kernels/rocm/kernels.hpp"
#include "kernels/rocm/mmq/fniq_mmq.h"

namespace q = gufo::models::flash_next_iq::rocm;
namespace core = gufo::core;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + 4096), "hipMalloc");
  CheckHip(hipMemset(device, 0, host.size() * sizeof(T) + 4096), "hipMemset");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

struct Format {
  core::GgmlType ggml;
  q::WeightType hip;
  const char* name;
  std::size_t block;        ///< elements per block
  std::size_t bytes;        ///< bytes per block
  std::size_t d_offset;     ///< f16 scale position within the block
};
constexpr Format kQ6K{core::GgmlType::kQ6_K, q::WeightType::kQ6_K, "Q6_K",
                      256, 210, 208};
constexpr Format kQ80{core::GgmlType::kQ8_0, q::WeightType::kQ8_0, "Q8_0", 32,
                      34, 0};
constexpr Format kIQ4XS{core::GgmlType::kIQ4_XS, q::WeightType::kIQ4_XS,
                        "IQ4_XS", 256, 136, 0};

/// Rows of random blocks: every byte random (Q6_K: codes and int8 scales),
/// then a model-like F16 super-scale so weights stay near 0.02.
std::vector<std::uint8_t> MakePacked(const Format& f, std::size_t rows,
                                     std::size_t k, std::uint32_t seed) {
  std::vector<std::uint8_t> packed(rows * (k / f.block) * f.bytes);
  for (std::size_t i = 0; i < packed.size(); i += 4) {
    const std::uint32_t r = NextRandom(&seed);
    std::memcpy(packed.data() + i, &r,
                std::min<std::size_t>(4, packed.size() - i));
  }
  // Q6_K |w| ~ d * 64 * 32, Q8_0 ~ d * 64, IQ4_XS ~ d * 16 * 60.
  const float base = f.ggml == core::GgmlType::kQ6_K   ? 1e-5F
                     : f.ggml == core::GgmlType::kQ8_0 ? 1.5e-3F
                                                       : 2e-5F;
  for (std::size_t b = 0; b < packed.size(); b += f.bytes) {
    const __half dh = __float2half(base * (1.0F + Uniform(&seed, 0.5F)));
    std::memcpy(packed.data() + b + f.d_offset, &dh, 2);
  }
  return packed;
}

std::vector<float> Dequantize(const Format& f,
                              const std::vector<std::uint8_t>& packed,
                              std::size_t rows, std::size_t k) {
  std::vector<float> out(rows * k);
  const std::size_t row_bytes = k / f.block * f.bytes;
  for (std::size_t r = 0; r < rows; ++r) {
    if (!gufo::quant::DequantizeRow(f.ggml, packed.data() + r * row_bytes,
                                    out.data() + r * k, k))
      throw std::runtime_error("CPU dequant failed");
  }
  return out;
}

std::vector<float> RandomActivations(std::size_t n, std::uint32_t seed) {
  std::vector<float> x(n);
  for (auto& v : x)
    v = Uniform(&seed, 1.0F);
  return x;
}

bool Report(const std::string& name, bool ok, const std::string& detail) {
  std::cout << (ok ? "ok      " : "FAILED  ") << name << "  " << detail
            << '\n';
  return ok;
}

// ---------------------------------------------------------------------------
// 1. Embedding lookup: bitwise.
bool CheckEmbed(const Format& f, std::uint32_t hidden, std::uint32_t vocab,
                std::uint32_t n_tokens, std::uint32_t streams) {
  const auto packed = MakePacked(f, vocab, hidden, 0x9E3779B9U ^ hidden);
  const auto ref = Dequantize(f, packed, vocab, hidden);
  std::vector<std::int32_t> tokens(n_tokens);
  std::uint32_t seed = 12345U + n_tokens;
  for (auto& t : tokens)
    t = static_cast<std::int32_t>(NextRandom(&seed) % vocab);
  tokens.back() = static_cast<std::int32_t>(vocab - 1);  // last row: no tail
  auto* table = Upload(packed);
  auto* dtokens = Upload(tokens);
  float* res = nullptr;
  const std::size_t count = std::size_t{n_tokens} * streams * hidden;
  CheckHip(hipMalloc(&res, count * sizeof(float)), "hipMalloc");
  q::EmbedTokens(table, f.hip, dtokens, res, n_tokens, hidden, streams,
                 nullptr);
  CheckHip(hipDeviceSynchronize(), "embed");
  const auto got = Download(res, count);
  std::size_t diffs = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* want = ref.data() + std::size_t(tokens[t]) * hidden;
    for (std::uint32_t s = 0; s < streams; ++s) {
      const float* have = got.data() + (std::size_t(t) * streams + s) * hidden;
      diffs += std::memcmp(want, have, hidden * sizeof(float)) != 0
                   ? [&] {
                       std::size_t d = 0;
                       for (std::uint32_t i = 0; i < hidden; ++i)
                         d += std::memcmp(want + i, have + i, 4) != 0;
                       return d;
                     }()
                   : 0;
    }
  }
  CheckHip(hipFree(table), "free");
  CheckHip(hipFree(dtokens), "free");
  CheckHip(hipFree(res), "free");
  return Report(std::string("embed ") + f.name + " h=" +
                    std::to_string(hidden) + " T=" + std::to_string(n_tokens) +
                    " S=" + std::to_string(streams),
                diffs == 0,
                std::to_string(diffs) + " of " + std::to_string(count) +
                    " elements differ");
}

// ---------------------------------------------------------------------------
// Decoded block_q8_1 rows (fniq_mmq_quantize_q8_1's layout: per row
// PAD(K, 512) / 32 blocks of {half d, half sum, int8 qs[32]}).
std::vector<float> DecodeQ8_1(const std::vector<std::uint8_t>& blocks,
                              std::size_t n, std::size_t k) {
  const std::size_t per_row = (k + 511) / 512 * 512 / 32;
  std::vector<float> out(n * k);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t b = 0; b < k / 32; ++b) {
      const std::uint8_t* blk = blocks.data() + (r * per_row + b) * 36;
      __half dh;
      std::memcpy(&dh, blk, 2);
      const float d = __half2float(dh);
      for (std::size_t j = 0; j < 32; ++j)
        out[r * k + b * 32 + j] =
            d * static_cast<float>(static_cast<std::int8_t>(blk[4 + j]));
    }
  }
  return out;
}

/// max over outputs of |got - ref| / (sum_k |w x| + tiny), and the relative
/// RMS error.
struct ErrorStats {
  double worst_bound = 0;
  double rms_num = 0, rms_den = 0;
  void Add(double got, double ref, double abs_sum) {
    worst_bound = std::max(worst_bound, std::fabs(got - ref) / (abs_sum + 1e-30));
    rms_num += (got - ref) * (got - ref);
    rms_den += ref * ref;
  }
  [[nodiscard]] double Rms() const { return std::sqrt(rms_num / rms_den); }
};

std::string Fmt(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2e", v);
  return buf;
}

// 2. Decode GEMV.
bool CheckGemv(std::uint32_t m, std::uint32_t k) {
  const auto packed = MakePacked(kQ6K, m, k, 0xA5A5A5A5U ^ m ^ (k << 8));
  const auto w = Dequantize(kQ6K, packed, m, k);
  constexpr std::uint32_t kRows = 8;
  const auto x = RandomActivations(std::size_t{kRows} * k, 777U + k);
  auto* dw = Upload(packed);
  auto* dx = Upload(x);
  const std::size_t qbytes = fniq_mmq_q8_1_bytes(kRows, static_cast<int>(k));
  if (qbytes != kRows * ((k + 511) / 512 * 512 / 32) * 36)
    return Report("gemv layout", false, "unexpected Q8_1 size");
  void* xq = nullptr;
  CheckHip(hipMalloc(&xq, qbytes + 4096), "hipMalloc");
  float* out8 = nullptr;
  float* out1 = nullptr;
  CheckHip(hipMalloc(&out8, std::size_t{kRows} * m * sizeof(float)),
           "hipMalloc");
  CheckHip(hipMalloc(&out1, std::size_t{m} * sizeof(float)), "hipMalloc");
  bool launched =
      fniq_mmq_quantize_q8_1(dx, xq, kRows, static_cast<int>(k), nullptr) == 0;
  launched = launched &&
             fniq_mmq_dense_vec_preq(static_cast<int>(q::WeightType::kQ6_K),
                                     dw, xq, out8, static_cast<int>(m), kRows,
                                     static_cast<int>(k), nullptr) == 0;
  CheckHip(hipDeviceSynchronize(), "gemv");
  const auto quantized =
      Download(static_cast<const std::uint8_t*>(xq), qbytes);
  const auto got8 = Download(out8, std::size_t{kRows} * m);
  // Row independence: each row alone, through the same quantized input.
  std::size_t row_diffs = 0;
  for (std::uint32_t r = 0; r < kRows && launched; ++r) {
    const auto* row_q =
        static_cast<const std::uint8_t*>(xq) + qbytes / kRows * r;
    launched = fniq_mmq_dense_vec_preq(static_cast<int>(q::WeightType::kQ6_K),
                                       dw, row_q, out1, static_cast<int>(m), 1,
                                       static_cast<int>(k), nullptr) == 0;
    CheckHip(hipDeviceSynchronize(), "gemv row");
    const auto got1 = Download(out1, m);
    row_diffs += std::memcmp(got1.data(), got8.data() + std::size_t{r} * m,
                             m * sizeof(float)) != 0;
  }
  const auto xd = DecodeQ8_1(quantized, kRows, k);
  ErrorStats q8ref, fref;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    for (std::uint32_t i = 0; i < m; ++i) {
      double dot_q = 0, dot_f = 0, abs_q = 0, abs_f = 0;
      for (std::uint32_t j = 0; j < k; ++j) {
        const double wv = w[std::size_t{i} * k + j];
        dot_q += wv * xd[std::size_t{r} * k + j];
        abs_q += std::fabs(wv * xd[std::size_t{r} * k + j]);
        dot_f += wv * x[std::size_t{r} * k + j];
        abs_f += std::fabs(wv * x[std::size_t{r} * k + j]);
      }
      q8ref.Add(got8[std::size_t{r} * m + i], dot_q, abs_q);
      fref.Add(got8[std::size_t{r} * m + i], dot_f, abs_f);
    }
  }
  CheckHip(hipFree(dw), "free");
  CheckHip(hipFree(dx), "free");
  CheckHip(hipFree(xq), "free");
  CheckHip(hipFree(out8), "free");
  CheckHip(hipFree(out1), "free");
  // Against its own Q8_1 input only fp32 summation separates the two; against
  // the float activations the Q8_1 rounding (|e| <= amax/254 per element).
  const bool ok = launched && row_diffs == 0 && q8ref.worst_bound < 1e-4 &&
                  q8ref.Rms() < 1e-5 && fref.Rms() < 2e-2;
  return Report("gemv Q6_K m=" + std::to_string(m) + " k=" + std::to_string(k),
                ok,
                "vs Q8_1 input: bound " + Fmt(q8ref.worst_bound) + " rms " +
                    Fmt(q8ref.Rms()) + "; vs f32: rms " + Fmt(fref.Rms()) +
                    "; rows differing 1 vs 8: " + std::to_string(row_diffs) +
                    (launched ? "" : "; LAUNCH FAILED"));
}

/// Up to `samples` outputs (all when fewer): CPU dot over `xr` (the
/// activations the kernel effectively reads).
template<class Fn>
ErrorStats SampleCompare(const std::vector<float>& w,
                         const std::vector<float>& xr,
                         const std::vector<float>& got, std::size_t batch,
                         std::size_t m, std::size_t k, std::size_t samples,
                         Fn&& note) {
  ErrorStats e;
  std::uint32_t seed = 0xC0FFEEU;
  const std::size_t total = batch * m;
  const bool all = total <= samples;
  for (std::size_t s = 0; s < (all ? total : samples); ++s) {
    const std::size_t idx = all ? s : NextRandom(&seed) % total;
    const std::size_t t = idx / m, i = idx % m;
    double dot = 0, abs = 0;
    for (std::size_t j = 0; j < k; ++j) {
      const double p = double(w[i * k + j]) * xr[t * k + j];
      dot += p;
      abs += std::fabs(p);
    }
    e.Add(got[t * m + i], dot, abs);
  }
  note(all);
  return e;
}

// 3. Prefill F16 GEMM.
bool CheckF16Gemm(std::size_t batch, std::size_t m, std::size_t k,
                  std::size_t samples) {
  const auto packed = MakePacked(kQ6K, m, k, 0x5EED0000U ^ m ^ (k << 4));
  const auto w = Dequantize(kQ6K, packed, m, k);
  const auto x = RandomActivations(batch * k, 4242U + batch);
  std::vector<__half> xh(x.size());
  std::vector<float> xr(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    xh[i] = __float2half(x[i]);
    xr[i] = __half2float(xh[i]);
  }
  auto* dw = Upload(packed);
  auto* dx = Upload(xh);
  float* out = nullptr;
  CheckHip(hipMalloc(&out, batch * m * sizeof(float)), "hipMalloc");
  const bool launched = q::DenseF16Gemm(dw, dx, out, batch, m, k, nullptr, 0,
                                        q::WeightType::kQ6_K);
  CheckHip(hipDeviceSynchronize(), "f16 gemm");
  const auto got = Download(out, batch * m);
  bool all = false;
  const auto e = SampleCompare(w, xr, got, batch, m, k, samples,
                               [&](bool a) { all = a; });
  CheckHip(hipFree(dw), "free");
  CheckHip(hipFree(dx), "free");
  CheckHip(hipFree(out), "free");
  // The kernel feeds F16 weights to the matrix cores: Q6_K values need up to
  // 25 significant bits, so each product carries <= 2^-11 relative rounding.
  const bool ok = launched && e.worst_bound < 2e-3 && e.Rms() < 1e-3;
  return Report("f16 gemm Q6_K T=" + std::to_string(batch) +
                    " m=" + std::to_string(m) + " k=" + std::to_string(k),
                ok,
                std::string(all ? "all" : "sampled") + " outputs: bound " +
                    Fmt(e.worst_bound) + " rms " + Fmt(e.Rms()) +
                    (launched ? "" : "; LAUNCH REJECTED"));
}

// 4. Prefill MMQ GEMM.
bool CheckMmq(std::size_t batch, std::size_t m, std::size_t k,
              std::size_t samples) {
  const auto packed = MakePacked(kQ6K, m, k, 0xBADC0DEU ^ m ^ (k << 4));
  const auto w = Dequantize(kQ6K, packed, m, k);
  const auto x = RandomActivations(batch * k, 999U + batch);
  auto* dw = Upload(packed);
  auto* dx = Upload(x);
  float* out = nullptr;
  CheckHip(hipMalloc(&out, batch * m * sizeof(float)), "hipMalloc");
  const bool launched =
      fniq_mmq_dense(static_cast<int>(q::WeightType::kQ6_K), dw, dx, out,
                     static_cast<int>(m), static_cast<int>(batch),
                     static_cast<int>(k), nullptr) == 0;
  CheckHip(hipDeviceSynchronize(), "mmq gemm");
  const auto got = Download(out, batch * m);
  bool all = false;
  const auto e = SampleCompare(w, x, got, batch, m, k, samples,
                               [&](bool a) { all = a; });
  CheckHip(hipFree(dw), "free");
  CheckHip(hipFree(dx), "free");
  CheckHip(hipFree(out), "free");
  const bool ok = launched && e.Rms() < 2e-2;
  return Report("mmq gemm Q6_K T=" + std::to_string(batch) +
                    " m=" + std::to_string(m) + " k=" + std::to_string(k),
                ok,
                std::string(all ? "all" : "sampled") + " outputs vs f32: rms " +
                    Fmt(e.Rms()) + (launched ? "" : "; LAUNCH FAILED"));
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  try {
    if (fniq_mmq_init(0) != 0)
      throw std::runtime_error("fniq_mmq_init failed");
    bool ok = true;
    // 1. token_embd lookup: model hidden 2560, four HC streams (trunk) and
    //    one (MTP); a short ragged-free row too.
    ok = CheckEmbed(kQ6K, 2560, 300, 37, 4) && ok;
    ok = CheckEmbed(kQ6K, 2560, 300, 5, 1) && ok;
    ok = CheckEmbed(kQ6K, 256, 64, 64, 2) && ok;
    ok = CheckEmbed(kQ80, 2560, 300, 37, 4) && ok;   // control
    ok = CheckEmbed(kIQ4XS, 2560, 300, 37, 4) && ok; // control
    // 2. Decode GEMV: hidden-wide inputs (attention/SSM in, shared expert
    //    gate/up) and the 6144-wide SSM/attention output.
    ok = CheckGemv(512, 2560) && ok;
    ok = CheckGemv(256, 6144) && ok;
    if (!quick)
      ok = CheckGemv(1024, 2560) && ok;
    // 3. F16 GEMM tile plans: narrow (m <= 512), wide, below 96 tokens, and
    //    the attention output (T >= 1024, m 2560, k 6144).
    ok = CheckF16Gemm(300, 512, 2560, 1u << 30) && ok;
    ok = CheckF16Gemm(300, 1024, 2560, 1u << 30) && ok;
    ok = CheckF16Gemm(64, 768, 2560, 1u << 30) && ok;
    if (!quick) {
      ok = CheckF16Gemm(1024, 2560, 6144, 20000) && ok;
      ok = CheckF16Gemm(1100, 2560, 2560, 20000) && ok;
    }
    // 4. MMQ GEMM (wide K beyond the F16 route's 2560 limit).
    ok = CheckMmq(300, 512, 6144, 40000) && ok;
    if (!quick)
      ok = CheckMmq(200, 1024, 2560, 40000) && ok;
    std::cout << (ok ? "Q6_K test: all checks passed\n"
                     : "Q6_K test: FAILED\n");
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "Q6_K test: " << error.what() << '\n';
    return 1;
  }
}
