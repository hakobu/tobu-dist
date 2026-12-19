# Changelog

## v0.9.3 — Bit-exact Qwen4 prefill MALL & kernel optimizations (+5.6–6.4 % vs v0.9.2, +11.6–13.3 % vs v0.9.1) (2026-12-19)

- **Seven bit-exact `gfx1151` prefill optimizations in `engine/src/kernels/rocm/kernels.hip.cpp` (zero VGPR spills, zero decode regression):**
  - **`HcMixF16` non-temporal `xn` load (`NtLoad4Half`):** streams the 67 MiB single-use `xn` input past the 32 MiB Infinity Cache (MALL), pinning the 16.8 MiB `mixed_half` output hot in MALL for downstream `ssm_in` and `UnquantF16` router/alpha_beta projections (−47 ms direct + −200 ms cascading MALL-pinning win on `ctx-32k`).
  - **`HcCombineMoeF16Kernel` (`n_tokens >= 96, used == 8, hidden <= 2048`):** unrolled 8-expert prefetch, vectorized non-temporal loads (`expert_out`, `shared_out`, `prior_out`, `res`) + contiguous `NtStoreF4(res)`, hoisted `gamma[4]`, and disjoint per-chunk `inject_shared[c]` (−184 ms on `ctx-32k`, ~190 GB/s LPDDR5X ceiling).
  - **`HcCombineVec4StreamedKernel<2>` (`kDefer=true, kInject=true, hidden <= 2048`):** chunk-outer `(hidden_chunk, stream)` loop eliminates 4× redundant `block_out` reloads, shrinks LDS from 16 KiB to 384 B (`VGPR=82, occ=16`), and uses disjoint per-chunk `inject_shared[c]` (−35 ms on `ctx-32k`, ~185 GB/s).
  - **`AttentionF16Gemm` (`attn_qkv`, `n_tokens >= 1024 && row_tiles == 36`):** full row-group `kRowGroup=36` keeps each 512 KiB 128-token activation slab L2-resident across all 36 head tiles (−129 ms on `ctx-32k`, −633 ms on `ctx-100k`).
  - **`HcDownF16Gemm` (`rank % 128 == 0`):** switches to `W8A8BlockedWmmaGEMMKernel<128, 64, 2, 4, 2, true, true>`, lowering VGPRs `215 → 148` (`occ 7 → 9`), eliminating the 40 %-idle tail wave (128 vs 64 WGs on 40 CUs), and keeping the 557 KiB weight matrix L2-resident (−33 ms on `ctx-32k`).
  - **`SelectScoreMultiQKernel<4>` (`n_tokens >= 4`):** reuses 256 B block keys in registers across 4 queries (`VGPR=165, occ=9, lds=0`, −35 ms on `ctx-32k`).
  - **`RoutedPairF16Kernel`:** 16-byte aligned `uint4` epilogue stores (`kPairStride=72`, −11 ms on `ctx-32k`).
- **Verification & receipts:**
  - Added [`results/2026-12-qwen4-35b-a3b/q4-v093-prefill-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v093-prefill-receipt.json) with side-by-side `v0.9.2` vs `v0.9.3` measurements at **120 W profile** (~137–141 W sustained prefill) across `cold-4k`, `ctx-8k`, `ctx-32k`, and `ctx-100k` (`chunk=4096` exact, `--fast chunk=16384`, AR, MTP, and DFlash2+MTP): **11/11 pairs bit-identical SHA-256**, `cold-4k` `3,483 → 3,701 tok/s` (+6.3 %), `ctx-8k` `3,340 → 3,527 tok/s` (+5.6 %), `ctx-32k` `3,236 → 3,425 tok/s` (+5.8 %), `ctx-100k` `2,999 → 3,191 tok/s` (+6.4 %). Default `exact` (`chunk=4096`) now beats `v0.9.2` `--fast` (`chunk=16384`) at every context length.
  - Reproducible binary built in `tobu-build:gfx1151` (ICU 74, verified bit-identical across two clean builds).

## v0.9.2 — Bit-exact Qwen4 prefill kernels (+4.9–7.0 %) (2026-12-19)

- **Bit-exact `gfx1151` prefill optimizations (+4.9–7.0 % across 4k–100k contexts, zero decode regression):**
  - **`HcMixF16Gemm` full row-tile grouping (`kRowGroup=32` for `hidden=2048`):** keeps each 128-token slab's 2 MiB contiguous `xn` resident in L2/Infinity Cache across all 32 row tiles.
  - **`MtpBody` wide prefill path (`n >= 96`, opt-out via `TOBU_FNX_MTP_WIDE=0`):** routes MTP prefill projections, `HcMix`, and fused attention through the wide prefill kernels during prompt ingestion while preserving 100 % bit-identical verified greedy output.
  - **`HcDownF16Gemm` & narrow `W8A8Gemm` (`128×128` row-first tiles):** switches `rank % 128 == 0` / `m <= 512, m % 128 == 0, tiled >= 1024` to `W8A8BlockedWmmaGEMMKernel<128, 128, 2, 4, 2, kHcDown, true>`, halving activation reloads and sharing each 128-token slab back-to-back in L2.
  - **`HcCombineVec4Kernel` / `HcCombineMoeF16Kernel`:** added `__launch_bounds__(256)`, `__restrict__` qualifiers, and coalesced 64-bit `uint2` F16 stores.
- **Verification & receipts:**
  - Added [`results/2026-12-qwen4-35b-a3b/q4-v092-prefill-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v092-prefill-receipt.json) with side-by-side `v0.9.1` vs `v0.9.2` measurements at 120 W (~132–140 W sustained prefill) across `cold-4k`, `ctx-8k`, `ctx-32k`, and `ctx-100k` (`chunk=4096` exact, `--fast chunk=16384`, AR, MTP, and DFlash2+MTP): **11/11 pairs bit-identical SHA-256**, `ctx-32k` `3,052 → 3,235 tok/s` exact (`3,185 → 3,396 tok/s` `--fast`), `ctx-100k` `2,859 → 3,014 tok/s` exact (`2,982 → 3,150 tok/s` `--fast`).
  - Reproducible binary built in `tobu-build:gfx1151` (ICU 74, verified bit-for-bit across two clean builds).

## v0.9.1 — Qwen4 `--fast` preset (2026-12-18)

- **Opt-in `--fast` preset (`./tobu serve start --fast` / `TOBU_Q4_FAST=1`):**
  - Keeps `exact` as default (`TOBU_FNX_PREFILL_CHUNK=4096`, `TOBU_FNX_DFLASH_SAMPLED_CUT=0.65`).
  - When enabled (`--fast` or `TOBU_Q4_FAST=1`), defaults `TOBU_FNX_PREFILL_CHUNK=16384` (+5.4–6.8 % long-context prefill at 85 W, 100 % bit-identical greedy SHA-256; +2.90 GiB shared GTT scratch + 132 MiB/slot, PLE remains GPU-resident) and `TOBU_FNX_DFLASH_SAMPLED_CUT=0.25` (deeper DFlash2 chains for unseeded sampled decode, preserving the exact target distribution via an F_{i-1}-measurable stopping time).
  - Engine defaults wired in `engine/src/engine.cpp` (`PrefillChunkTokens`) and `engine/src/kernels/rocm/dflash.cpp` (`Dflash::Create`); CLI/container wiring in `tobu`, `scripts/serve.sh`, and `scripts/run-fnx.sh`.
- **Verification & receipts:**
  - Added `results/2026-12-qwen4-35b-a3b/q4-fast-preset-receipt.json` with 85 W greedy & unseeded sampled benchmarks, 120 W side-by-side comparison, formal F_{i-1}-measurable proof + empirical N=600/arm chi-square verification (`p = 0.10–0.78`), and `--memory 131072,524288` GTT deltas.
  - `server/run_tests.sh --quick`: 16/16 passed.
  - Binary rebuilt in the published `tobu-build:gfx1151` image (ICU 74).

## v0.9.0 — Qwen4-35B-A3B edition (2026-12-16)

- Initial Qwen4-35B-A3B (`UD-Q4_K_XL`) edition for AMD Strix Halo (`gfx1151`): `tobu-q4-35b` engine, DFlash2 `auto` + official Unsloth Dec-7 MTP + MoE-aware SuffixDecoding, OpenAI/Anthropic server, installer, and reproducible benchmark receipts.

## v0.8.0 — Qwen3.8-Flash-Next initial export (2026-11-23)

- Initial public `tobu-dist` release for Qwen3.8-Flash-Next (`UD-IQ4_XS`) on AMD Strix Halo (`gfx1151`).
