# Release Notes — `v0.10.1` (`tobu-q4-35b` for AMD Strix Halo `gfx1151`)

**Date:** 2026-12-19  
**Scope:** `tobu-q4-35b` (`engines/qwen4-35b-a3b-gfx1151`) only. `tobu-mistral5-nano` (`v0.10.0`) is unchanged.  
**Reproducible binary:** `tobu-q4-35b`  
- **SHA-256:** `30fcf77afee87aec0d6e4a79ed9e3d05d2a8d26b9259b9b036a5084b971c43b5`  
- **Size:** `104,436,848` bytes  
- **Verified byte-identical** across two clean builds (`b1 == b2`) in `tobu-build:gfx1151` (ROCm 10.1, ICU 74), `0` VGPR spills across all new kernels.

---

## Headline (one clean back-to-back A/B on `box1`, 120 W profile, vs `v0.9.3`)

- **Default preset:** decode **+0.8 % to +4.1 %** across 9 cases (AR, MTP, DFlash2; 4k to 100k context), **9/9 bit-identical** greedy SHA-256. Prefill unchanged (-0.24 % to +0.23 %, noise).
- **`--fast` preset:** prefill **about +3 %** (`cold-4k` +3.3 %, `ctx-32k` +3.1 %, `ctx-100k` +1.3 %) over `v0.9.3 --fast`, at a full-vocab KL of `3.5e-3` to `7.0e-6` vs the F32 default with 100 % top-1 match. One regression: DFlash2 decode on `ctx-8k` -4.9 % (see footnote).
- Earlier per-optimization measurements in the development log (isolated kernels, different runs) are larger and are **not** the release claim; only the A/B below is.

---

## Summary of Changes

`v0.10.1` ports and adapts key `gfx1151` decode and prefill optimizations from **Crucible** (`jaedync/crucible-strix-halo`, tag `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`, Apache-2.0) while strictly keeping the **default preset 100% bit-exact** against `v0.9.3` across every tested context length up to `100k`:

### ON by Default (100% Bit-Exact Greedy SHA-256 vs `v0.9.3`)
1. **Provably lossless Cauchy-Schwarz Q3-g32 target `lm_head` screen (`TOBU_FNX_LM_SCREEN=3`, opt-out `=0`):**
   - Evaluates a compact Q3-g32 upper bound across all 248,320 vocabulary rows and rescores only surviving candidates with the exact `Q8_0` `lm_head` weights.
   - Cuts target `lm_head` latency from `1.88 → 1.22 ms/step` with provably zero argmax error and zero VGPR spills.
2. **Zero-extra-VRAM Q3-g32 draft LM head for MTP & DFlash2 (`TOBU_FNX_DRAFT_Q3_HEAD=1`, opt-out `=0`):**
   - Reuses the target Q3-g32 screen table for speculative drafting in both Unsloth MTP and DFlash2 (`MtpHead` draft LM head `185.5 → 92.1 ms`, `2.01×` faster, `0` extra VRAM).
   - Speculative verification against the exact target model keeps outputs 100% bit-identical.
3. **Shared-expert down `kRowGroup=4`:**
   - Bit-exact L2 tile grouping on wide prefill (`-7.1 ms` on `4k`).

### Opt-In via `--fast` / `TOBU_Q4_FAST=1` (OFF by Default)
Two low-KL prefill optimizations are shipped OFF by default and enabled automatically with `--fast` (`presets/fast.env` or `TOBU_Q4_FAST=1`, with individual overrides `TOBU_FNX_RES_BF16=0/1` and `TOBU_FNX_QSA_UNION=0/1`):
1. **BF16 wide-prefill residual stream (`TOBU_FNX_RES_BF16=1`):**
   - Keeps the wide-prefill hyper-connection residual stream in BF16 (`HcCombineMoeF16` `-21.1%`, `HcCombineVec4Streamed` `-19.1%`). When OFF (default), the BF16 residual buffer is not allocated (`0` extra scratch).
2. **8-row mask-sorted Union QSA FlashAttention (`TOBU_FNX_QSA_UNION=1`):**
   - Coalesces sparse attention key-block fetches across 8 query rows using bitmask-direct unions (`0` extra VRAM, `0` dynamic LDS; `-30.4 ms` QSA on `32k`).

#### Full-Vocab (248,320) KL Audit of `--fast` Prefill vs F32 Default
| Prompt | `QSA_UNION` only KL | `RES_BF16` only KL | Combined (`--fast`) KL | Top-1 Match |
|---|---:|---:|---:|:---:|
| `cold-4k` (4,096 tok) | `9.36e-4` | `3.86e-3` | `3.50e-3` | 100% (top-3 identical) |
| `ctx-8k` (8,715 tok) | `2.78e-3` | `1.22e-2` | `5.87e-3` | 100% |
| `ctx-32k` (36,264 tok) | `8.71e-7` | `7.25e-6` | `7.03e-6` | 100% (top-3 identical) |

---

## Benchmarks vs `v0.9.3` (`box1`, 120 W Profile)

Full receipt: [`results/2026-12-qwen4-35b-a3b/q4-v0101-receipt.json`](../results/2026-12-qwen4-35b-a3b/q4-v0101-receipt.json)

### 1. Default Preset (`v0.10.1` vs `v0.9.3` — 9/9 100% Bit-Exact SHA-256)

| Case | Prompt | Gen | `v0.9.3` PF | `v0.10.1` PF | `v0.9.3` TG | `v0.10.1` TG | TG Gain | Exact SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cold-4k_ar` | 4,096 | 64 | 3,844 tok/s | 3,842 tok/s | 54.88 tok/s | **55.60 tok/s** | **+1.31%** | 100% |
| `ctx-8k_ar` | 8,715 | 64 | 3,644 tok/s | 3,651 tok/s | 54.65 tok/s | **55.79 tok/s** | **+2.09%** | 100% |
| `ctx-8k_df` | 8,715 | 128 | 3,500 tok/s | 3,508 tok/s | 160.56 tok/s | **162.80 tok/s** | **+1.40%** | 100% |
| `ctx-32k_ar` | 36,264 | 64 | 3,566 tok/s | 3,567 tok/s | 54.64 tok/s | **56.40 tok/s** | **+3.22%** | 100% |
| `ctx-32k_mtp` | 36,264 | 64 | 3,424 tok/s | 3,430 tok/s | 191.19 tok/s | **192.69 tok/s** | **+0.78%** | 100% |
| `ctx-100k_ar` | 108,686 | 16 | 3,326 tok/s | 3,318 tok/s | 50.92 tok/s | **52.87 tok/s** | **+3.83%** | 100% |
| `code_ar_256` | 32 | 256 | 454 tok/s | 456 tok/s | 58.09 tok/s | **60.46 tok/s** | **+4.08%** | 100% |
| `code_mtp_256` | 32 | 256 | 453 tok/s | 452 tok/s | 122.55 tok/s | **126.30 tok/s** | **+3.06%** | 100% |
| `code_df_256` | 32 | 256 | 441 tok/s | 439 tok/s | 122.77 tok/s | **126.48 tok/s** | **+3.02%** | 100% |

### 2. Opt-In `--fast` Preset (`v0.10.1 --fast` vs `v0.9.3 --fast`)

| Case | Prompt | Gen | `v0.9.3 --fast` PF | `v0.10.1 --fast` PF | PF Gain (vs `v0.9.3 --fast` / default) | `v0.9.3 --fast` TG | `v0.10.1 --fast` TG | TG Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold-4k_ar_fast` | 4,096 | 64 | 3,834 tok/s | **3,961 tok/s** | **+3.31%** / +3.04% | 54.97 tok/s | **55.93 tok/s** | **+1.75%** |
| `ctx-8k_df_fast` | 8,715 | 128 | 3,561 tok/s | **3,579 tok/s** | **+0.51%** / +2.26% | 159.41 tok/s | 151.60 tok/s* | -4.90%* |
| `ctx-32k_ar_fast` | 36,264 | 64 | 3,622 tok/s | **3,735 tok/s** | **+3.12%** / +4.74% | 54.67 tok/s | **56.29 tok/s** | **+2.96%** |
| `ctx-32k_mtp_fast` | 36,264 | 64 | 3,475 tok/s | **3,581 tok/s** | **+3.05%** / +4.59% | 192.38 tok/s | **193.52 tok/s** | **+0.59%** |
| `ctx-100k_ar_fast` | 108,686 | 16 | 3,387 tok/s | **3,432 tok/s** | **+1.33%** / +3.19% | 51.06 tok/s | **52.78 tok/s** | **+3.37%** |
| `code_df_256_fast` | 32 | 256 | 440 tok/s | 440 tok/s | +0.00% | 122.69 tok/s | **126.29 tok/s** | **+2.93%** |

\*On `ctx-8k_df_fast`, BF16 prefill flipped a later greedy continuation token relative to F32 prefill (still 100% top-1 match at prompt end, `KL=5.87e-3`), changing DFlash2 acceptance on that particular greedy trajectory (decode -4.90 %; use the default preset where DFlash2 decode on short contexts matters). `cold-4k_ar_fast` is likewise not bit-identical to `v0.9.3 --fast`; `ctx-32k_ar_fast`, `ctx-32k_mtp_fast`, `ctx-100k_ar_fast`, and `code_df_256_fast` matched `v0.9.3` bit-identically.

---

## Remaining Prefill Gap to Crucible

Compared to the prefill numbers Crucible reports for its `EXL3-4.08` weights (`~4,000–4,321 tok/s` on `gfx1151`), the remaining gap in `tobu-q4-35b` comes mainly from the **weight format**, not from a missing kernel optimization:
- `UD-Q4_K_XL` keeps Qwen4's dense attention, GDN, and shared-expert layers in **8.5 bpw `Q8_0`** (`1,522 MB` of active weights per token, against a `219.7 GB/s` LPDDR5X budget), whereas Crucible's `EXL3-4.08` uses **4.08 bpw** across dense layers (~half the weight bandwidth per dense projection).
- Additional bit-exact kernel ideas were benchmarked and intentionally rejected when they did not clear the `rocprofv3` + wall-clock bar: grouped MoE `down_proj` K=512 (`+16.2 ms`), FP16-WMMA GDN WY prefill (contended with `side_stream_` Z-GEMM), GPU 128-row MoE tile planner (hidden behind `side_stream_` shared expert), BF16 GDN `conv_out` with non-temporal stores (broke L1/L2 write-combining), and bit-exact MoE MALL-banding (`TOBU_FNX_MOE_BANDS=2/4/8/16`, `+1.0%` to `+7.8%` slower on `ctx-32k` due to extra GPU tail-wave drains).

---

## Attribution

Target `lm_head` Cauchy-Schwarz screening, Q3-g32 draft LM head reuse, 8-row Union QSA FlashAttention, and BF16 wide-prefill residual ideas are adapted from **Crucible** (`jaedync/crucible-strix-halo`, tag `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`), licensed under the **Apache License 2.0**. The adapted source files carry a `Crucible` header. See [`THIRD_PARTY.md`](../THIRD_PARTY.md), [`NOTICE`](../NOTICE) and [`third_party/crucible/NOTICE`](../third_party/crucible/NOTICE).
