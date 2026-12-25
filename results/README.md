# Where every number in the README comes from

## Mistral 5 Nano edition (`results/2026-12-mistral5-nano/`)

Machine: **Bosgame M5 (AMD Ryzen AI Max+ 395, Radeon 8060S / `gfx1151`, 128 GB unified memory)** in the **120 W power
profile** ("box1"; cross-check on a second box, "box2", in the ~85 W default profile). Model:
`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `5b23cecc…`, `MXFP4`, exact Q8_0 non-experts, greedy, single request,
reproducible release binary `tobu-mistral5-nano` sha256 `fc4869be7f6e96a38d27ad5f3c5d31d959d4c261c38b450153d3af0432cb3451`.

| README value | file | prompt & settings |
|---|---|---|
| Prefill **2,422 / 2,353 / 2,250 tok/s** (4K / 16K / 32K tokens) | `2026-12-mistral5-nano/nano-v0100-box1-120w-receipt.json` (`progression_box1_120w`, final stage; `box1_120w_reproducible_binary.synthetic_suites`) | `pf-4k`, `pf-16k`, `pf-32k`, 120 W |
| Decode **77.1 tok/s** short, **69.4 / 62.1 / 64.3 tok/s** after 4K / 16K / 32K | same file, `draft: 3` rows | `short-64` (64-token prompt, 160 out), `pf-*` (160 / 64 / 160 out), default `--draft 3`, greedy, 28/28 SHA-256 identical across `d=0/2/3/5` |
| Second box, 85 W: decode 77.4 tok/s short, prefill 2,171 tok/s at 4K | same file, `box2_85w_d3_verification` | ~85 W default profile |
| llama.cpp baseline: `pp4096` **544.77 tok/s**, `tg128` **34.21 tok/s** → tobu **4.4×** prefill (2,422 / 544.77), **2.3×** decode (77.1 / 34.21) | measured by the engine developer on box1 (120 W) with llama.cpp `b13450`, Vulkan backend, `llama-bench -p 4096 -n 128`, same GGUF file; reported in the engine development log, raw `llama-bench` output not committed | single request, same box, same model file |

**`v0.10.3` against `v0.10.2`** (release notes and README, binary `8fa16bc4…`): `nano-v0103-ab.json`, written by `bench/nano_ab.py`
(every run with prompt length, seed, power and clock); `nano-v0103-exact.json`, bit check of the sampling cutoff and the column storage with a
test build of the same sources; `nano-v0103-kl-5stream.json`, both versions against the BF16 reference.

**`v0.11.0`, Strix Halo + Radeon AI PRO R9700** (release notes, guide and README, binary `cc35cd38…`): `nano-v0110-ab.json`, `v0.10.3` on one halo against halo plus
card, written by `bench/nano_ab.py` (every run with power of both chips); `nano-v0110-proof.json`, without the card = `v0.10.3`, writing with = without
the card, distance of reading with the card; `nano-v0110-quality.json`, whether that makes the model worse; `nano-v0110-selftest.json`, `bench/r9700_check.py` on a fresh installation.

## Qwen4-35B-A3B edition (`results/2026-12-qwen4-35b-a3b/`)

Machine for all runs: **one AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S / `gfx1151`, 128 GB unified memory)** at
the **85 W default power profile**. Model: **`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`**, greedy (`T=0`, thinking off
unless noted), `TOBU_FNX_PLE_GPU=1`, `TOBU_FNX_PREFILL_CHUNK=4096`, single request (batch 1). Every speculative arm
matches plain autoregressive greedy output byte-for-byte (`sha256` column).

| README value | file | prompt & settings |
|---|---|---|
| Cold prefill AR-only: **3,267.9 tok/s** (`3,203–3,268 tok/s` range) | `2026-12-qwen4-35b-a3b/ar-prefill-decode-parity.json` (`data.q4_ar_default.cold_4k`) | ~4,078-token prompt (`cold_4k`), 160 output tokens, 1 slot, AR-only (no MTP/DFlash2) |
| AR decode (no speculation): **56.65–56.78 tok/s** (`56.7–57.2 tok/s` range); `cold_4k` **53.62 tok/s** | `2026-12-qwen4-35b-a3b/ar-prefill-decode-parity.json` (`data.q4_ar_default.code`, `cold_4k`) | `code` (71 in / 200 out), `cold_4k` (4,078 in / 160 out), 1 slot, AR-only |
| Full prod-stack cold prefill (4×512k + MTP + DFlash2 + `mmproj-BF16`): **2,880.4 tok/s** median (3,057.2 peak) | `2026-12-qwen4-35b-a3b/prod-stack-ab-n3.json` (`data.q4_engine.cold_4k`) | 4,104-token prompt, 160 output tokens, 4×512k slots, median of 3 after warmup |
| Speculative decode A/B (`kaizen-v1` vs. **official Unsloth Dec-7 Q8_0 MTP** + DFlash2 `auto` + SuffixDecoding): **tool-call 152.16**, **code 144.91**, **cold 4k 95.84**, **prose 84.77 tok/s** | `2026-12-qwen4-35b-a3b/mtp-unsloth-dec7-ab.json` | 1 discarded warmup + median of 3 per task, greedy `T=0`, bit-exact SHAs (`code=bae39d3a3a74`, `cold_4k=43bc3825367f`, `prose=1aa749a33568`, `tool=3/3 ok`) |
| MTP-only sweep (`--draft 7`, `MTP_GATE=0.85`): **tool 167.0**, **code 124.2**, **cold 4k 100.2**, **prose 76.0 tok/s** | `2026-12-qwen4-35b-a3b/mtp-dec7-sweep.json` | 11/11 arms 100 % bit-identical to plain AR, median of 3, 85 W |
| Lossless spec-decode optimizations (`DEFER_LOGITS`, `DRAFT_LATIN`, `ASYNC_MTP_KV`, calibrated sampled gates) | `2026-12-qwen4-35b-a3b/spec-decode-opt-summary.json` | Greedy `T=0` bit-identity + lossless exact rejection sampling (`T=0.6`), EN/DE thinking & non-thinking prompts |
| Opt-in `--fast` (`TOBU_Q4_FAST=1`) preset (`PREFILL_CHUNK=16384`, `DFLASH_SAMPLED_CUT=0.25`): 85 W greedy & unseeded sampled, 120 W comparison, `F_{i-1}` distribution-exactness proof + empirical `N=600`/arm chi-square (`p=0.10–0.78`), 16K chunk memory delta (`+2.90 GiB` shared + `+132 MiB/slot`) | `2026-12-qwen4-35b-a3b/q4-fast-preset-receipt.json` | 85 W default + 120 W comparison clearly tagged; 100 % greedy SHA-256 parity; `server/run_tests.sh --quick` 16/16 ok |
| `v0.9.2` bit-exact prefill kernel speedup (**120 W profile**): `cold-4k` **3,426**, `ctx-8k` **3,344**, `ctx-32k` **3,235**, `ctx-100k` **3,014 tok/s** (`exact` `chunk=4096` + MTP; +4.9–7.0 % vs `v0.9.1`) | `2026-12-qwen4-35b-a3b/q4-v092-prefill-receipt.json` | 120 W profile (~132–140 W sustained prefill), CLI, 11/11 A/B pairs bit-identical SHA-256 vs `v0.9.1` |
| `v0.9.3` bit-exact MALL & prefill kernel speedup (**120 W profile**): `cold-4k` **3,701**, `ctx-8k` **3,527**, `ctx-32k` **3,425**, `ctx-100k` **3,191 tok/s** (`exact` `chunk=4096` + MTP; +5.6–6.4 % vs `v0.9.2`, +11.6–13.3 % vs `v0.9.1`) | `2026-12-qwen4-35b-a3b/q4-v093-prefill-receipt.json` | 120 W profile (~137–141 W sustained prefill), CLI, 11/11 A/B pairs bit-identical SHA-256 vs `v0.9.2` |

---

## Earlier Qwen3.8-Flash-Next reference runs (`2026-11-*`)

Preserved in `2026-11-19-reference/`, `2026-11-22-compare/`, `2026-11-22-prefill/`, and `2026-11-23-mtp-heads/` for
reproducibility of the November 2026 Qwen3.8-Flash-Next (`UD-IQ4_XS`) benchmark edition on the same Bosgame M5
(AMD Ryzen AI Max+ 395, `gfx1151`, 128 GB, 85 W default and ~130 W performance profiles).
