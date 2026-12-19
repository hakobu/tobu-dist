# Changelog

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
