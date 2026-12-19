#pragma once
// 8-row mask-sorted Union QSA FlashAttention prefill kernel for gfx1151.
// Adapted from Crucible (jaedync/crucible-strix-halo, v0.49.0, commit 6ba3a5246520aad8269f58202a041bceb212e949,
// engine/layers/kernels/prefill_qsa_union.h & qsa_union_lds.h), Apache-2.0.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace gufo::models::flash_next_iq::rocm {

// Required scratch bytes for LaunchQsaUnion8Attention(n_tokens):
//   ((n_tokens + 7) / 8) * (4112 + 1) * sizeof(int)  (~8.04 MiB for n_tokens=4096).
std::size_t QsaUnion8ScratchBytes(std::uint32_t n_tokens);

// Runs 8-row mask-sorted Union QSA FlashAttention for Qwen4 sparse prefill
// (heads == 16, kv_heads == 2, d == 256, ratio == 4, mask != nullptr).
// `scratch` must be 16-byte aligned and have >= QsaUnion8ScratchBytes(n_tokens) bytes.
// Returns false if geometry/capacity is unsupported so caller can fall back to WmmaCausalAttention.
bool LaunchQsaUnion8Attention(
    const float* q, const float* gate,
    const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, void* scratch, std::size_t scratch_bytes,
    std::uint32_t n_tokens, std::uint32_t start_pos,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, hipStream_t stream);

}  // namespace gufo::models::flash_next_iq::rocm
