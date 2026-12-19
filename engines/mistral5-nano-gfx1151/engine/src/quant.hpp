// tobu-nemochonk: exact GGML quant block definitions (MXFP4, Q8_0, Q8_1, BF16, F16)
// and CPU reference helpers for host parity tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tobu::nemo {

enum class GgmlType : uint32_t {
  F32    = 0,
  F16    = 1,
  Q4_0   = 2,
  Q8_0   = 8,
  Q8_1   = 9,
  Q6_K   = 14,
  IQ4_NL = 20,
  BF16   = 30,
  MXFP4  = 39,
};

constexpr int kQkMxfp4 = 32;
constexpr int kQkIq4Nl = 32;
constexpr int kQkQ8_0  = 32;
constexpr int kQkQ8_1  = 32;
constexpr int kQkQ6_K  = 256;

// Exact GGML kvalues_iq4nl[16] (ggml-common.h)
inline constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Exact GGML E2M1 MXFP4 table (doubled integer values: value = 0.5 * kValuesMxfp4[nibble] * e8m0_scale).
// Matches llama.cpp ggml-common.h: kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
inline constexpr int8_t kValuesMxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

#pragma pack(push, 1)
struct BlockMxfp4 {
  uint8_t e;          // UE8M0 shared exponent (scale = 2^(e - 127), divided by 2 for kValuesMxfp4 -> e8m0_to_fp32_half)
  uint8_t qs[16];     // 32 4-bit E2M1 elements: low nibbles = [0..15], high nibbles = [16..31]
};
static_assert(sizeof(BlockMxfp4) == 17, "BlockMxfp4 must be 17 bytes");

struct BlockQ8_0 {
  uint16_t d;         // IEEE-754 FP16 scale
  int8_t   qs[32];    // 32 int8 quantized values
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ8_1 {
  uint16_t d;         // FP16 scale
  uint16_t s;         // FP16 weighted sum (d * sum(qs))
  int8_t   qs[32];    // 32 int8 values
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

struct BlockIq4Nl {
  uint16_t d;         // FP16 scale (signed max-preserving)
  uint8_t  qs[16];    // 32 4-bit LUT indices: low nibbles = [0..15], high nibbles = [16..31]
};
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl must be 18 bytes");

struct BlockQ6_K {
  uint8_t  ql[128];   // low 4 bits of 256 6-bit quants
  uint8_t  qh[64];    // high 2 bits of 256 6-bit quants
  int8_t   scales[16];// 16 signed 8-bit sub-block scales (16 elements each)
  uint16_t d;         // FP16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");
#pragma pack(pop)

// Exact ggml_e8m0_to_fp32_half (matches llama.cpp ggml-common.h):
// converts UE8M0 byte e to 0.5 * 2^(e - 127) = 2^(e - 128), with subnormal handling for e < 2.
inline float E8m0ToFp32Half(uint8_t x) {
  uint32_t bits;
  if (x < 2) {
    bits = 0x00200000u << x;
  } else {
    bits = static_cast<uint32_t>(x - 1) << 23;
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline float Bf16ToF32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t F32ToBf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float F16ToF32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t F32ToF16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 1u : 0u));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline size_t RowBytes(GgmlType type, uint64_t cols) {
  switch (type) {
    case GgmlType::F32:   return cols * 4;
    case GgmlType::F16:   return cols * 2;
    case GgmlType::BF16:  return cols * 2;
    case GgmlType::Q8_0:  return (cols / kQkQ8_0) * sizeof(BlockQ8_0);
    case GgmlType::Q8_1:  return (cols / kQkQ8_1) * sizeof(BlockQ8_1);
    case GgmlType::Q6_K:   return (cols / kQkQ6_K) * sizeof(BlockQ6_K);
    case GgmlType::IQ4_NL: return (cols / kQkIq4Nl) * sizeof(BlockIq4Nl);
    case GgmlType::MXFP4:  return (cols / kQkMxfp4) * sizeof(BlockMxfp4);
    default:               return 0;
  }
}

inline const char* TypeName(GgmlType type) {
  switch (type) {
    case GgmlType::F32:    return "F32";
    case GgmlType::F16:    return "F16";
    case GgmlType::BF16:   return "BF16";
    case GgmlType::Q8_0:   return "Q8_0";
    case GgmlType::Q8_1:   return "Q8_1";
    case GgmlType::Q6_K:   return "Q6_K";
    case GgmlType::IQ4_NL: return "IQ4_NL";
    case GgmlType::MXFP4:  return "MXFP4";
    default:              return "UNKNOWN";
  }
}

inline void DequantizeMxfp4Block(const BlockMxfp4& blk, float out[32]) {
  const float d = E8m0ToFp32Half(blk.e);
  for (int j = 0; j < 16; ++j) {
    out[j]      = static_cast<float>(kValuesMxfp4[blk.qs[j] & 0x0Fu]) * d;
    out[j + 16] = static_cast<float>(kValuesMxfp4[blk.qs[j] >> 4])    * d;
  }
}

inline void QuantizeQ8_0Block(const float in[32], BlockQ8_0& blk) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    amax = std::max(amax, std::fabs(in[i]));
  }
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  blk.d = F32ToF16(d);
  for (int i = 0; i < 32; ++i) {
    int v = static_cast<int>(std::lrintf(in[i] * id));
    v = std::max(-127, std::min(127, v));
    blk.qs[i] = static_cast<int8_t>(v);
  }
}

inline void DequantizeQ8_0Block(const BlockQ8_0& blk, float out[32]) {
  const float d = F16ToF32(blk.d);
  for (int i = 0; i < 32; ++i) {
    out[i] = static_cast<float>(blk.qs[i]) * d;
  }
}

}  // namespace tobu::nemo
