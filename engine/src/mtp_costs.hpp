// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace gufo::models::flash_next_iq {

// gfx1151, pinned Flash-Next Q4 target/Q8 MTP, 2026-09-20. Milliseconds per
// cohort, including catch-up, recursive proposals and target verification.
// Rows are widths 1..8 (width 1 is headless MTP catch-up plus ordinary decode).
// Reproduce with qwen38_flash_next_gpu_probe --cost-audit 0. Allocation and C1
// graph capture are warmed outside the measurement; each row is the median
// of three complete cycles. Use --depth N to audit one depth. See benchmarks.
// C1/d0 was remeasured with invariant MTP cache projections for issue #300.
inline constexpr float kMtpCycleMilliseconds[3][5][8] = {
    {
        // Context 0 (C1 recalibrated for optimized UD-IQ3_XXS on gfx1151, 2026-12-03)
        {34.0F, 38.8F, 43.5F, 47.0F, 51.5F, 56.0F, 60.5F, 65.0F},         // C1
        {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F, 145.8F},     // C2
        {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F, 234.3F},   // C4
        {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F, 325.8F},  // C6
        {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F, 411.1F},  // C8
    },
    {
        // Context 4096
        {35.0F, 39.9F, 44.8F, 48.5F, 53.2F, 57.9F, 62.6F, 67.3F},         // C1
        {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},     // C2
        {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},   // C4
        {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},  // C6
        {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},  // C8
    },
    {
        // Context 32768
        {36.0F, 41.0F, 46.0F, 49.8F, 54.6F, 59.4F, 64.2F, 69.0F},         // C1
        {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},      // C2
        {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},    // C4
        {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},   // C6
        {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F, 490.9F},  // C8
    },
};

// C1 sampled-prefix head, same weights, 2026-10-23. Fixed token histories at
// depths 0/4096/32768, median of three warmed complete cycles on ROCm 7.2.3;
// matched ROCm 10.1 cycles agree within 2%. Full-head and concurrent costs
// above remain separate: pricing the smaller head as a full projection
// unnecessarily shortens profitable draft chains. See the model's ROCM.md.
// Full target-row transfers also retain the original curve in the engine.
inline constexpr float kMtpSampledSubsetMilliseconds[3][8] = {
    {34.4F, 42.3F, 47.1F, 53.1F, 59.3F, 64.5F, 72.0F, 78.9F},
    {35.1F, 42.9F, 48.7F, 54.8F, 60.8F, 66.5F, 74.3F, 81.5F},
    {35.2F, 42.9F, 48.9F, 55.1F, 60.9F, 66.5F, 74.4F, 81.5F},
};

// gfx1151 Qwen4-35B-A3B UD-Q4_K_XL / UD-IQ3_XXS + Q8_0 MTP: 40 layers,
// 256x512 MoE (higher cross-token expert sharing -> flatter w=2..8 slope).
inline constexpr float kMtpCycleMillisecondsQwen4[3][8] = {
    {18.6F, 21.0F, 22.8F, 24.6F, 26.5F, 28.5F, 30.5F, 32.5F},  // Context 0
    {19.2F, 21.7F, 23.6F, 25.5F, 27.5F, 29.6F, 31.7F, 33.8F},  // Context 4096
    {20.0F, 22.6F, 24.6F, 26.6F, 28.7F, 30.9F, 33.1F, 35.3F},  // Context 32768
};
inline constexpr float kMtpSampledSubsetMillisecondsQwen4[3][8] = {
    {21.0F, 24.2F, 26.8F, 29.5F, 32.3F, 35.2F, 38.2F, 41.3F},  // Context 0
    {21.6F, 24.9F, 27.6F, 30.4F, 33.3F, 36.3F, 39.4F, 42.6F},  // Context 4096
    {22.4F, 25.8F, 28.6F, 31.5F, 34.5F, 37.6F, 40.8F, 44.1F},  // Context 32768
};

// Seeded sampled policy uses fixed configured capacity for reproducibility;
// greedy batch policy uses these curves to bootstrap each physical occupancy,
// and a greedy or unseeded sampled request uses the row for the requests
// decoding with it (MtpPolicyConcurrency).
// Intermediate capacities use the next measured cohort. Context costs
// interpolate, then extrapolate the measured QSA slope to the native limit.
[[nodiscard]] inline std::array<float, 8> MtpCycleCosts(
    std::uint32_t context, std::uint32_t concurrency,
    bool sampled_subset = false, bool qwen4_35b = false) noexcept {
  const auto cohort = concurrency <= 1   ? 0
                      : concurrency <= 2 ? 1
                      : concurrency <= 4 ? 2
                      : concurrency <= 6 ? 3
                                         : 4;
  const auto interval = context <= 4096 ? 0 : 1;
  const std::uint32_t max_ctx = qwen4_35b ? 1048576U : 262144U;
  const float fraction =
      interval == 0
          ? static_cast<float>(context) / 4096.0F
          : static_cast<float>(std::min(context, max_ctx) - 4096) / 28672.0F;
  const auto* low_row =
      qwen4_35b
          ? (sampled_subset ? kMtpSampledSubsetMillisecondsQwen4[interval]
                            : kMtpCycleMillisecondsQwen4[interval])
      : (sampled_subset && cohort == 0)
          ? kMtpSampledSubsetMilliseconds[interval]
          : kMtpCycleMilliseconds[interval][cohort];
  const auto* high_row =
      qwen4_35b
          ? (sampled_subset ? kMtpSampledSubsetMillisecondsQwen4[interval + 1]
                            : kMtpCycleMillisecondsQwen4[interval + 1])
      : (sampled_subset && cohort == 0)
          ? kMtpSampledSubsetMilliseconds[interval + 1]
          : kMtpCycleMilliseconds[interval + 1][cohort];
  const float cohort_scale =
      (qwen4_35b && cohort > 0)
          ? (cohort == 1 ? 1.18F : cohort == 2 ? 1.42F : cohort == 3 ? 1.65F : 1.90F)
          : 1.0F;
  std::array<float, 8> costs{};
  for (std::size_t i = 0; i < costs.size(); ++i) {
    const auto low = low_row[i] * cohort_scale;
    const auto high = high_row[i] * cohort_scale;
    costs[i] = low + fraction * std::max(high - low, 0.0F);
    if (fraction > 1.0F && i != 0) {
      // Independently extrapolated noisy slopes can cross at long contexts.
      // Preserve at least the last measured marginal cost of another draft.
      const auto marginal = high - (high_row[i - 1] * cohort_scale);
      costs[i] = std::max(costs[i], costs[i - 1] + marginal);
    }
  }
  return costs;
}

}  // namespace gufo::models::flash_next_iq

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
