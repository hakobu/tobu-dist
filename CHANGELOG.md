# Changelog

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
