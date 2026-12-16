// Parts from llama.cpp/ggml (MIT, The ggml authors) über flash-next-iq-gufo-extension 9ce08ce (MIT); see THIRD_PARTY.md.
// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
extern "C" {
int fniq_mmq_init(int device);

// Frees the scratch arena of a stream about to be destroyed (waits for its queued work).
void fniq_mmq_release_stream(hipStream_t stream);

void fniq_mmq_set_routed_max_expert_rows(int rows);

void fniq_mmq_set_routed_tile_cols(int cols);

int fniq_mmq_routed_tile_cols_for_counts(const unsigned int *counts,
                                        int n_experts);

int fniq_mmq_q8_0_dense(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    hipStream_t  stream);

/* Tiled MMQ GEMM for wide dense batches of the K-quant/Q5_0 projections
 * (Q6_K trunk attention and shared experts, Q4_K/Q5_0 MTP sidecar):
 * out[N][M] = X[N][K] * W[M][K]^T. X is quantized to Q8_1 internally. */
int fniq_mmq_dense(int weight_type, const void* W, const float* X_f32,
                   float* out_f32, int M, int N, int K, hipStream_t stream);

int fniq_mmq_q4_K_moe_pair_unique(const void* W_a, const void* W_b,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_a, float* out_b, int M, int K,
                                 int n_tokens, int n_experts, int n_expert_used,
                                 hipStream_t stream);

// Routed vector projection for GGML Q4_K/Q5_K/Q5_1/Q8_0 and IQ3_S/IQ4_NL/
// IQ4_XS. Optional paired
// weights use the same shape, routing and quantized input; both outputs are
// [n_tokens][n_expert_used][M]. W_b and out_b must be supplied together.
int fniq_mmq_moe_vec(int weight_type, const void* W, const float* X_f32,
                    const int32_t* ids, float* out, int M, int K, int n_tokens,
                    int n_experts, int n_expert_used, hipStream_t stream,
                    const void* W_b = nullptr, float* out_b = nullptr);

// Q4_K/Q5_K/Q8_0/IQ3_S/IQ4_NL/IQ4_XS gate/up for 1–8 tokens, with the SwiGLU
// result in out.
// Q4_K, IQ3_S and IQ4_XS also accept up to 64 independent rows, grouped by
// expert.
int fniq_mmq_moe_gated_vec(int weight_type, const void* gate, const void* up,
                          const float* x, const int32_t* ids, float* out, int m,
                          int k, int tokens, int experts, int experts_used,
                          hipStream_t stream);

// fniq_mmq_moe_gated_vec over x already in fniq_mmq_quantize_q8_1's layout.
int fniq_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                               const void* up, const void* x_q8,
                               const int32_t* ids, float* out, int m, int k,
                               int tokens, int experts, int experts_used,
                               hipStream_t stream);

size_t fniq_mmq_q8_1_bytes(int N, int K);

int fniq_mmq_quantize_q8_1(const float* X_f32, void* X_q8, int N, int K,
                          hipStream_t stream);

// Exact decode arithmetic for 1–8 rows, or up to 32 ungated rows.
// Wide projections (M >= 8192, K = 2560) accept up to 48 ungated rows.
// The 320×10240 HC projection also accepts larger multiples of eight.
// Only N output rows are written.
int fniq_mmq_q8_0_dense_vec_preq(const void* W_q8_0, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream);

// 1–8 rows over a dense Q6_K matrix (the logits head), x in
// fniq_mmq_quantize_q8_1's layout. Each row's arithmetic is independent of N.
int fniq_mmq_dense_vec_preq(int weight_type, const void* W, const void* X_q8,
                           float* out_f32, int M, int N, int K,
                           hipStream_t stream);

// Fused gate + up + SwiGLU for 1–8 rows over dense Q6_K matrices (shared experts).
int fniq_mmq_dense_gated_vec_preq(int weight_type, const void* W_gate,
                                 const void* W_up, const void* X_q8,
                                 float* out_f32, int M, int N, int K,
                                 hipStream_t stream);

int fniq_mmq_build_ids_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, hipStream_t stream);

int fniq_mmq_q8_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q4_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q5_1_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q5_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q6_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_iq3_s_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_iq4_nl_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_iq4_xs_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_iq3_xxs_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_iq2_s_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q5_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int fniq_mmq_q2_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

}
