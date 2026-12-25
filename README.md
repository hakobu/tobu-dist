# tobu – fast LLM inference on AMD Strix Halo: Qwen4-35B-A3B and Mistral 5 Nano

**One model per engine, one GPU, as fast as we can make it.**

tobu (飛ぶ, “to fly”) builds one inference engine per model for one GPU: the **AMD Ryzen AI Max+ 395** (Strix Halo,
`gfx1151`, 128 GB unified memory). Since `v0.10.0` this repository ships **two editions side by side**, installed
from one registry, served through the same OpenAI- and Anthropic-compatible API, and reachable through **one gateway
port** for all engines:

| edition | model | engine | status |
|---|---|---|---|
| **`qwen4-35b-a3b`** (default) | Qwen4-35B-A3B (MoE, unsloth `UD-Q4_K_XL` GGUF, Apache-2.0) | `tobu-q4-35b` (DFlash2 `auto` + Dec-7 MTP + SuffixDecoding) | available, **`v0.10.1`** binary (bit-exact decode +0.8 to +4.1 % over `v0.9.3`) |
| **`mistral5-nano`** | Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B, MXFP4 GGUF, built-in MTP, Pixtral vision; Mistral 5 Ecosystem Open-Weight License) | `tobu-mistral5-nano` (new standalone C++/HIP engine) | available, **`v0.11.0`** binary (optional second GPU: Radeon AI PRO R9700; 4 parallel slots, SSD prefix cache) |

`qwen38-flash-next` is still buildable from source; `deepseek-v4.1-flash-1214` (two boxes over USB4) is coming soon.
`./tobu engines` lists them.

## Headline numbers (120 W profile, one Bosgame M5 / Strix Halo 128 GB, single request)

All numbers in this table: **Bosgame M5 (AMD Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB unified memory)** in
the **120 W power profile**, batch 1. Speed only.

| edition (120 W, Bosgame M5 / Strix Halo 128 GB) | prefill 4K | prefill 16K | prefill 32K | decode |
|---|---:|---:|---:|---:|
| **Mistral 5 Nano** (`tobu-mistral5-nano`, MXFP4) | **2,422 tok/s** | **2,353 tok/s** | **2,250 tok/s** | **77.1 tok/s** short prompt; **69.4** / **62.1** / **64.3** after 4K / 16K / 32K |
| **Qwen4-35B-A3B** (`tobu-q4-35b`, `UD-Q4_K_XL`, `v0.10.1` binary) | **3,842 tok/s** (`cold-4k`); `--fast` **3,961** | — | **3,567 tok/s** (`ctx-32k`, 36K tokens); `--fast` **3,735** | up to **199.9 tok/s** (JSON extraction, greedy, `v0.9.3`), **157.8 tok/s** (code, greedy, `v0.9.3`); `v0.10.1` decode +0.8 to +4.1 % on top |

Qwen4: prefill from [`q4-v0101-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v0101-receipt.json) (default
`chunk=4096`, bit-exact; also `ctx-8k` 3,651 and `ctx-100k` 3,318 tok/s). Default prefill is unchanged from `v0.9.3`:
the same run measured `v0.9.3` at 3,844 / 3,566 tok/s, so the step up from the older
[`q4-v093-prefill-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v093-prefill-receipt.json) (3,701 / 3,425) is the
measurement run, not a speedup. Decode from the 120 W section of
[`q4-fast-preset-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-fast-preset-receipt.json); details in
[`docs/RELEASE-NOTES-v0.10.1.md`](docs/RELEASE-NOTES-v0.10.1.md).
Mistral 5 Nano: this row was measured on `v0.10.0`, greedy, receipt
[`nano-v0100-box1-120w-receipt.json`](results/2026-12-mistral5-nano/nano-v0100-box1-120w-receipt.json). `v0.10.3` reads as fast and writes faster. With the
model's standard sampling, one user, `v0.10.2` → `v0.10.3`: code **44.9 → 77.0 tok/s**, German prose **34.5 → 48.6**, tool call **44.4 → 69.0**; four users
together **40.8 → 97.3**. Full table and conditions: [`docs/RELEASE-NOTES-v0.10.3.md`](docs/RELEASE-NOTES-v0.10.3.md).

**With a Radeon AI PRO R9700 next to it** (`v0.11.0`, preset `r9700`), the same machine reaches: code 76.9 → 138.9 tok/s, German prose 48.6 → 99.6 tok/s, tool call 68.9 → 128.4 tok/s, four users 99.4 → 206.3 tok/s, reading 24K 2,261 → 6,293 tok/s (standard sampling). One machine tested, reading not bit-identical;
hardware, setup and self-test: [`docs/R9700.md`](docs/R9700.md).

**vs llama.cpp, Mistral 5 Nano (120 W, same box, same GGUF):** llama.cpp `b13450` Vulkan `llama-bench` reaches
`pp4096` **544.77 tok/s** and `tg128` **34.21 tok/s**; tobu: **2,422 tok/s** prefill at 4K (**4.4×**) and **77.1 tok/s**
decode (**2.3×**). Source: [`results/README.md`](results/README.md). No llama.cpp comparison for Qwen4-35B-A3B yet.

## Gateway: one port for all engines

`./tobu gateway` puts every installed engine (and engines on other boxes) behind one OpenAI + Anthropic endpoint,
routing by the request's `model` (model id or alias, `claude-*` → default model). It waits for engines that are
restarting, streams unchanged, and records per-request statistics (never prompt text). Python standard library only.
Details: [`docs/GATEWAY.md`](docs/GATEWAY.md), design of the multi-engine layout:
[`docs/MULTI-ENGINE.md`](docs/MULTI-ENGINE.md).

```
client ──► :8080 tobu gateway ──► 127.0.0.1:18081  qwen4-35b-a3b
                               ├► 127.0.0.1:18083  mistral5-nano
                               └► http://<box2>:8095  …  (remote engines, models from their /v1/models)
```

## The Qwen4-35B-A3B edition

The **`qwen4-35b-a3b-gfx1151`** edition serves **Qwen4-35B-A3B** through an OpenAI- and Anthropic-compatible server,
with lossless speculative decoding (**DFlash2 `auto` + official Unsloth Dec-7 MTP + MoE-aware SuffixDecoding**),
optional vision (`mmproj-BF16`), and a multi-slot RAM + SSD prefix cache.

## The Mistral 5 Nano edition (new in `v0.10.0`)

The **`mistral5-nano-gfx1151`** edition is a new standalone C++20/HIP engine (`tobu-mistral5-nano`) for the
NemoChonk-Nano-95B-A7B Preview MXFP4 GGUF, with the model's built-in MTP head (default `--draft 3`: MTP plus a confidence-gated 2-branch draft tree), optional Pixtral
vision, 4 parallel slots on a shared KV pool, a RAM + optional SSD prefix cache, and its own OpenAI + Anthropic server.
Options, memory settings and switches: [`engines/mistral5-nano-gfx1151/README.md`](engines/mistral5-nano-gfx1151/README.md).
Speed work in `v0.10.0` (`gfx1151`): native BF16 WMMA MoE, single-kernel fused scan for the recurrent layers, 128-key
gather attention for MQA prefill, BF16 dense GEMM tiles, B=4096 prefill batches, a 2-branch speculative draft tree,
one fused decode kernel per recurrent layer, vectorized MQA decode, and a lossless draft LM head for MTP decode; portions adapted from [Crucible](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, see
[`NOTICE`](NOTICE)).

## Built on gufo

tobu exists because of **[Gufo](https://github.com/gufo-org/gufo)**, the open-source Strix Halo AI engine by
**Francesco Bozzo, Federico Izzo and the gufo contributors** ([gufo.blog](https://gufo.blog/docs), MIT license).
The compute core of the Qwen4 edition, `tobu-q4-35b` (built alongside `tobu-fnx`), is derived from Gufo and incorporates
upstream ROCm/HIP kernel improvements from Gufo (MIT, up to commit `9594b1cc`):
- GGUF loading, weight upload, and Qwen4-35B-A3B / Qwen3.8-Flash-Next HIP kernels for `gfx1151`;
- fused router GEMV+TopK, fused GDN decode with deferred recurrent-state ring, fused HC mixer + MoE epilogue,
  asynchronous MALL decode prefetch, wide BF16 WMMA projections, and load-time BF16→Q8_0 HC mixer re-encoding;
- MTP drafting and exact rejection sampling.

The IQ-quant extension foundation comes from
[flash-next-iq-gufo-extension](https://github.com/storm1er/flash-next-iq-gufo-extension) by Quentin Decaunes
(`storm1er`, MIT), and the MMQ/MMVQ decode GEMVs come from [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp) (MIT).
The DFlash2 causal block drafter follows [z-lab/dflash](https://github.com/z-lab/dflash) (MIT), llama.cpp's DFlash
model conventions (MIT), and the Gufo fork `mikealanni/gufo` (MIT); its weights are the Apache-2.0 GGUF conversion of
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) hosted alongside the official
Dec-7 Q8_0 MTP head in [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Thank you to
all upstream authors.

What tobu adds on top:
- **Lossless 3-tier speculative stack (`DFlash2 auto + MTP + SuffixDecoding`):** causal DFlash2 block drafting with
  `gfx1151` Split-K `Attend` and coalesced KV ring, MoE-aware frequency suffix rollouts with Qwen-XML tool hints,
  deferred bonus-token logits (`TOBU_FNX_DEFER_LOGITS=1`), Tier-2 Latin draft head (`TOBU_FNX_DRAFT_LATIN=1`),
  asynchronous MTP KV (`TOBU_FNX_ASYNC_MTP_KV=1`), and calibrated `auto` routing that falls back to MTP under
  multi-slot batching or low-acceptance prose. Every drafted token is verified by the target model.
- **Prefill & decode kernels for `gfx1151`:** GPU-resident PLE n-gram gather (`TOBU_FNX_PLE_GPU=1`), Q6_K/Q5_K/Q4_K
  routed-expert WMMA prefill, paired IQ3_S/IQ4_XS gate/up and register-resident IQ4_NL down kernels.
- **Agent server:** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs, streamed tool calls with
  lazy grammar and schema-guided argument coercion (`anyOf`/`oneOf`/`allOf`/`$ref`), `json_schema` structured output,
  official Qwen4 Jinja chat template (`{% generation %}`, `reasoning_effort`, `preserve_thinking=True`), thinking
  budget + thinking-loop brake (`TOBU_LOOP_BRAKE=1`), parallel slots with RAM + SSD prefix cache (including
  post-decode, auto-tools, and message-boundary checkpoints), optional vision (`mmproj-BF16`), and script bans.
- **Bit-identity discipline:** every optimization is checked against tobu's own non-speculative greedy output (SHA-256)
  and reproducible builds (`engine/cmake/reproducible.cmake`).

[`THIRD_PARTY.md`](THIRD_PARTY.md) lists every upstream origin, credit, and license file by file. Full upstream notices
are in [`third_party/`](third_party/).

## Numbers: Qwen4-35B-A3B edition

All measurements below were taken on **one AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S / `gfx1151`, 128 GB unified
memory)** at the **85 W default power profile**, **single request (batch 1)**, **`Qwen4-35B-A3B` `UD-Q4_K_XL`**,
**greedy (`T=0`, thinking off)**, with **bit-exact output** verified by SHA-256 across AR and every speculative arm.

### Core throughput (AR baseline & cold prefill, 85 W, bit-exact)

| metric | prompt / settings | **tobu (`tobu-q4-35b`)** | evidence |
|---|---|---:|---|
| Cold prefill (AR-only, 1 slot) | ~4,078-token prompt (`TOBU_FNX_PLE_GPU=1`, `PREFILL_CHUNK=4096`) | **3,203–3,268 tok/s** | [`ar-prefill-decode-parity.json`](results/2026-12-qwen4-35b-a3b/ar-prefill-decode-parity.json) |
| Cold prefill (full 4×512k prod stack) | ~4,104-token prompt (4×512k slots + MTP + DFlash2 + `mmproj-BF16`) | **2,880.4 tok/s** median (3,057.2 peak) | [`prod-stack-ab-n3.json`](results/2026-12-qwen4-35b-a3b/prod-stack-ab-n3.json) |
| Autoregressive decode (no speculation) | `code` (200 tok, 1 slot) | **56.7–57.2 tok/s** | [`ar-prefill-decode-parity.json`](results/2026-12-qwen4-35b-a3b/ar-prefill-decode-parity.json) |
| Autoregressive decode after 4k prompt | `cold_4k` (160 tok, 1 slot) | **53.6 tok/s** | [`ar-prefill-decode-parity.json`](results/2026-12-qwen4-35b-a3b/ar-prefill-decode-parity.json) |

### Speculative decode & MTP head A/B (85 W, median of 3, single request, bit-exact)

Full shipped stack (**`DFlash2 auto + MTP + SuffixDecoding`**, `UD-Q4_K_XL`, `TOBU_FNX_PLE_GPU=1`,
`TOBU_FNX_PREFILL_CHUNK=4096`, greedy `T=0`, 1 discarded warmup + median of 3 runs), comparing the earlier fine-tuned
MTP head (`kaizen-v1`) against the **official Unsloth Dec-7 Q8_0 MTP head** (shipped by `install.sh`). Every arm
produced the exact same SHA-256 hashes as plain autoregressive decoding:

| task (85 W, single request, bit-exact) | AR plain | previous MTP (`kaizen-v1`) + DFlash2 + Suffix | **official Unsloth Dec-7 MTP + DFlash2 + Suffix** | mean acc. len | gain vs. prev. MTP | output SHA-256 (AR == Spec) |
|---|---:|---:|---:|---:|---:|---|
| **Tool-call** (`get_weather`) | — | 133.99 | **152.16 tok/s** | 5.00 | +13.6 % | 3/3 valid tool call |
| **Code** (200 tok, Python LRU+TTL) | 56.65 | 137.63 | **144.91 tok/s** | 4.67 | +5.3 % | `bae39d3a3a74` |
| **Cold 4k** (~4,078 in, 160 out) | 53.62 | 84.66 | **95.84 tok/s** | 3.02 | +13.2 % | `43bc3825367f` |
| **Prose** (200 tok, hash maps essay) | 52.87 | 82.64 | **84.77 tok/s** | 2.21 | +2.6 % | `1aa749a33568` |

With **MTP-only** (DFlash2 off, relevant for multi-client batched decode where `DFlash2 auto` automatically switches to
MTP), the official Unsloth Dec-7 MTP head (`--draft 7`, `MTP_GATE=0.85`) reaches **167.0 tok/s** on tool-call,
**124.2 tok/s** on code, **100.2 tok/s** on cold 4k, and **76.0 tok/s** on prose — again with identical SHA-256 hashes
([`mtp-dec7-sweep.json`](results/2026-12-qwen4-35b-a3b/mtp-dec7-sweep.json)).

### Opt-in `--fast` preset (85 W, distribution-exact)

`exact` stays the default (`TOBU_FNX_PREFILL_CHUNK=4096`, `TOBU_FNX_DFLASH_SAMPLED_CUT=0.65`). Passing
`./tobu serve start --fast` (or `TOBU_Q4_FAST=1`) enables `TOBU_FNX_PREFILL_CHUNK=16384` and
`TOBU_FNX_DFLASH_SAMPLED_CUT=0.25`, keeping 100 % bit-identical greedy output (SHA-256) and exact target distribution
under sampling (`F_{i-1}`-measurable stopping time in `dflash.cpp:772-787` / `dflash_select.hpp:108-118`, empirically
verified against plain AR over `N=600` unseeded draws/arm at `T=0.6` and `T=1.0`: all four chi-square tests `p = 0.10–0.78`,
[`q4-fast-preset-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-fast-preset-receipt.json)):

| benchmark (85 W, single request, `UD-Q4_K_XL` + Dec-7 MTP + DFlash2) | `exact` default (`chunk=4096`, `sampled_cut=0.65`) | `--fast` (`chunk=16384`, `sampled_cut=0.25`) | exactness |
|---|---:|---:|---|
| Long prefill `ctx-8k` (8,715 tok, HTTP) | 2,752.7 tok/s | **2,939.3 tok/s** (+6.8 %) | bit-identical SHA-256 (`9bc268d1363a`) |
| Long prefill `ctx-32k` (36,264 tok, HTTP) | 2,701.0 tok/s | **2,855.3 tok/s** (+5.7 %) | bit-identical SHA-256 (`accc0f12657f`) |
| Long prefill `ctx-32k` (36,253 tok, CLI) | 2,833.0 tok/s | **2,985.0 tok/s** (+5.4 %) | bit-identical |
| Greedy decode `en-code` / `json-extract` / `de-prosa` (`T=0`) | 157.3 / 190.3 / 66.9 tok/s | 157.3 / 190.3 / 66.9 tok/s | bit-identical SHA-256 |
| Unseeded sampled decode `en-code` (`T=0.6` / `T=0.7 pp=1.5` / `T=1.0`) | 160.6 / 167.8 / 150.9 tok/s | up to **163.5 / 167.8 / 158.1 tok/s** | exact distribution (`p = 0.10–0.78`) |
| Memory footprint (`--memory 131072,524288`, GTT) | baseline (`PLE` GPU-resident) | **+2.90 GiB** shared scratch + **+132 MiB/slot** (`PLE` stays GPU-resident) | verified at 131K×4 and 524K×1 |

### `v0.9.3` prefill kernel speedup (120 W / ~137–141 W sustained prefill, bit-exact)

`v0.9.3` adds seven bit-exact `gfx1151` prefill kernel optimizations on top of `v0.9.2` — non-temporal MALL-bypass
loads/stores (`NtLoad`/`NtStoreF4`) in `HcMixF16` and `HcCombineMoeF16` (keeping the 16.8 MiB `mixed_half` buffer hot
in Strix Halo's 32 MiB Infinity Cache for downstream `ssm_in` and `UnquantF16` kernels), chunk-outer
`HcCombineVec4StreamedKernel<2>` (4× fewer `block_out` loads, 384 B LDS, occupancy 16), full `kRowGroup=36` L2 tile
reuse in `AttentionF16Gemm`, `128×64` `W8A8` `HcDownF16Gemm` (148 VGPRs, zero tail-wave idle), 4-query block-key reuse
in `SelectScoreMultiQKernel<4>`, and 16-byte `uint4` epilogue stores in `RoutedPairF16Kernel`.

Side-by-side CLI comparison vs `v0.9.2` and `v0.9.1` on the same Strix Halo box at the **120 W profile** (measured
sustained `power1_average`: 72–80 W on `cold-4k`, 100–107 W on `ctx-8k`, 136–142 W on `ctx-32k`, 139–141 W on
`ctx-100k`; [`q4-v093-prefill-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v093-prefill-receipt.json),
[`q4-v092-prefill-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v092-prefill-receipt.json)):

| prompt / mode (120 W profile, CLI, bit-exact greedy) | `v0.9.1` | `v0.9.2` | **`v0.9.3`** | gain vs `v0.9.2` | gain vs `v0.9.1` | exactness |
|---|---:|---:|---:|---:|---:|---|
| `cold-4k` (4,096 tok, `exact` `chunk=4096` + MTP) | 3,266 tok/s | 3,483 tok/s | **3,701 tok/s** | +6.3 % (−69 ms) | +13.3 % (−147 ms) | bit-identical SHA-256 |
| `ctx-8k` (8,715 tok, `exact` `chunk=4096` + MTP) | 3,147 tok/s | 3,340 tok/s | **3,527 tok/s** | +5.6 % (−138 ms) | +12.1 % (−299 ms) | bit-identical SHA-256 |
| `ctx-32k` (36,264 tok, `exact` `chunk=4096` + MTP) | 3,052 tok/s | 3,236 tok/s | **3,425 tok/s** | +5.8 % (−618 ms) | +12.2 % (−1,292 ms) | bit-identical SHA-256 |
| `ctx-100k` (108,686 tok, `exact` `chunk=4096` + MTP) | 2,859 tok/s | 2,999 tok/s | **3,191 tok/s** | +6.4 % (−2,180 ms) | +11.6 % (−3,954 ms) | bit-identical SHA-256 |
| `cold-4k` (4,096 tok, `--fast` `chunk=16384` + MTP) | 3,249 tok/s | 3,481 tok/s | **3,699 tok/s** | +6.3 % (−70 ms) | +13.9 % (−154 ms) | bit-identical SHA-256 |
| `ctx-8k` (8,715 tok, `--fast` `chunk=16384` + MTP) | 3,261 tok/s | 3,483 tok/s | **3,551 tok/s** | +2.0 % (−48 ms) | +8.9 % (−218 ms) | bit-identical SHA-256 |
| `ctx-32k` (36,264 tok, `--fast` `chunk=16384` + MTP) | 3,185 tok/s | 3,399 tok/s | **3,473 tok/s** | +2.2 % (−227 ms) | +9.0 % (−944 ms) | bit-identical SHA-256 |
| `ctx-100k` (108,686 tok, `--fast` `chunk=16384` + MTP) | 2,982 tok/s | 3,163 tok/s | **3,228 tok/s** | +2.1 % (−696 ms) | +8.2 % (−2,774 ms) | bit-identical SHA-256 |
| `ctx-8k` (8,715 tok, AR-only `chunk=4096`) | 3,268 tok/s | 3,435 tok/s | **3,659 tok/s** | +6.5 % (−155 ms) | +12.0 % (−284 ms) | bit-identical SHA-256 |
| `ctx-32k` (36,264 tok, AR-only `chunk=4096`) | 3,181 tok/s | 3,344 tok/s | **3,541 tok/s** | +5.9 % (−604 ms) | +11.3 % (−1,158 ms) | bit-identical SHA-256 |
| `ctx-8k` (8,715 tok, DFlash2 + MTP `chunk=4096`) | 3,121 tok/s | 3,307 tok/s | **3,490 tok/s** | +5.5 % (−138 ms) | +11.8 % (−295 ms) | bit-identical SHA-256 |

Default `exact` (`chunk=4096`) in `v0.9.3` now surpasses `v0.9.2`'s `--fast` (`chunk=16384`) at every context length
while keeping the lower `chunk=4096` scratch footprint (`85 W` default-profile follow-up measurement pending). Decode
throughput is unchanged (`AR ctx-32k`: `54.34 → 54.60 tok/s`; `DFlash2 + MTP ctx-8k`: `160.32 → 160.62 tok/s`).

For raw JSON logs, settings, and earlier Qwen3.8-Flash-Next reference measurements, see [`results/README.md`](results/README.md).

### Honest limits

- **Hardware:** built specifically for AMD Strix Halo (`gfx1151`) with unified memory (128 GB recommended for 4×512k
  slots + `mmproj-BF16`; 64 GB works with shorter `--max-len` / fewer `--slots`).
- **Concurrency:** `DFlash2 auto` accelerates single-slot requests and automatically switches to MTP under concurrent
  multi-slot decode (`concurrency >= 2`).
- **Sampling (`T > 0`):** speculation uses exact rejection sampling at full width so the output distribution matches the
  target model. Unseeded (`seed` unset) sampled decode reaches **160.6 tok/s** on code at `T=0.6`, **167.8 tok/s** at
  `T=0.7` (`presence_penalty=1.5`), and **150.9 tok/s** at `T=1.0` (`~64–65 tok/s` on prose; see
  [`q4-fast-preset-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-fast-preset-receipt.json)). Passing an explicit `seed`
  keeps reproducible output at narrower draft width (`~83–95 tok/s`,
  [`spec-decode-opt-summary.json`](results/2026-12-qwen4-35b-a3b/spec-decode-opt-summary.json)).
- **Prefill chunk & opt-in `--fast` preset:** `scripts/serve.sh` keeps `exact` defaults (`TOBU_FNX_PREFILL_CHUNK=4096`,
  `TOBU_FNX_DFLASH_SAMPLED_CUT=0.65`) so concurrent decode slots stay responsive during long prefills. Passing
  `./tobu serve start --fast` (or `TOBU_Q4_FAST=1`) enables `TOBU_FNX_PREFILL_CHUNK=16384` (bit-exact greedy, **+5.7–6.8 %**
  long-context prefill: `ctx-8k` `2,753 → 2,939 tok/s`, `ctx-32k` `2,701 → 2,855 tok/s` HTTP / `2,833 → 2,985 tok/s` CLI
  at 85 W; costs **+2.90 GiB** shared GTT scratch + **+132 MiB/slot**, `PLE` stays GPU-resident) and
  `TOBU_FNX_DFLASH_SAMPLED_CUT=0.25` (exact distribution-preserving speculative sampling via an $\mathcal{F}_{i-1}$-measurable
  stopping time, empirically verified against plain AR over 600 draws/arm at `T=0.6` and `T=1.0`, chi-square `p > 0.05`).

### Determinism

tobu's greedy output is bit-identical to its own non-speculative (plain AR) greedy output across:
- repeated runs and restarts;
- speculation off (AR), MTP-only (any head or gate), and full `DFlash2 auto + MTP + SuffixDecoding`;
- deferred bonus logits (`TOBU_FNX_DEFER_LOGITS=1`), Tier-2 Latin draft head (`TOBU_FNX_DRAFT_LATIN=1`), and async MTP
  KV (`TOBU_FNX_ASYNC_MTP_KV=1`);
- lone vs. batched slot transitions and prefix-cache hits on the snapshot grid.

With sampling (`temperature > 0`), speculation uses standard rejection sampling so the output distribution is exact. A
request with an explicit `seed` stays reproducible.

## Reproduce in 10 minutes

Prerequisites:
- An AMD Strix Halo box (Ryzen AI Max+ 395, `gfx1151`) with Linux and the `amdgpu` driver (`/dev/kfd`, `/dev/dri`).
- Docker usable by your user.
- `python3` with `venv` (`sudo apt install python3-venv`) or [uv](https://docs.astral.sh/uv/): the installer creates
  `.venv` from `server/requirements.txt` (`numpy`, `tokenizers`, `jinja2`; `pillow` for vision). An existing Python can
  be given via `TOBU_PY`.
- About **42 GB of free disk** for the model (~34 GB `UD-Q4_K_XL` + ~1.9 GB official Dec-7 MTP + ~0.4 GB DFlash2 +
  ~0.9 GB `mmproj-BF16`). All weights are under the **Apache License 2.0**.

One line (clones into `./tobu-dist` or `$TOBU_DIR` and runs the installer):

```bash
curl -fsSL https://raw.githubusercontent.com/hakobu/tobu-dist/main/install.sh | bash
```

Or step by step (pass `--build` to compile `tobu-q4-35b` from source in Docker):

```bash
git clone https://github.com/hakobu/tobu-dist && cd tobu-dist
./install.sh --build    # checks prerequisites, builds ROCm image + tobu-q4-35b, downloads verified weights, starts :8080
./tobu bench --quick    # 1 run per prompt with power/clock logging and SHA check
```

Installer options: `--no-start`, `--build`, `--no-dflash`, `--no-vision`, `--engine ID`, `--preset NAME`,
`--list-engines`, `--help`. Choices are saved in `.tobu.env` and `.tobu.d/<model id>.env` (environment variables always
take precedence). Without `--engine` the installer does exactly what it did in `v0.9.x` (Qwen4-35B-A3B).

Mistral 5 Nano (about 64 GB of free disk; weights under the Mistral 5 Ecosystem Open-Weight License, pinned revision
`5b23cecc099385045e5a93341377e3996b42a536` of `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`):

```bash
./install.sh --engine mistral5-nano            # or --engine qwen4,mistral5-nano for both (first one is started)
./tobu serve start --engine mistral5-nano      # --preset fast for the opt-in fast preset
```

## Use it

```bash
./tobu serve start         # exact defaults, 127.0.0.1:8080 (TOBU_HOST / TOBU_PORT to change); ./tobu serve stop | status
./tobu serve start --fast  # opt-in distribution-exact fast preset (TOBU_Q4_FAST=1: chunk=16384, DFLASH_SAMPLED_CUT=0.25)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write merge_intervals in Python"}],"max_tokens":512}'
```

Both editions behind one port:

```bash
TOBU_PORT=18081 ./tobu serve start --engine qwen4
TOBU_PORT=18083 ./tobu serve start --engine mistral5-nano
./tobu gateway                 # :8080, routes by "model"; token in ~/.config/tobu/gateway-token
```

Each engine alone needs most of the 128 GB unified memory at full context; run both at once only with shorter
contexts (e.g. the Qwen4 `low-mem` preset).

Key Qwen4 server & runtime defaults shipped by `scripts/serve.sh`:
- **Model-card defaults (auto-applied for `--engine q4-35b`):**
  - Thinking ON (default, `reasoning_effort="high"`): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
    `presence_penalty=0.0`.
  - Thinking OFF (`enable_thinking=false` or `reasoning_effort="off"`): `temperature=0.7`, `top_p=0.80`, `top_k=20`,
    `min_p=0.0`, `presence_penalty=1.5`.
- **APIs & features:** OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, streamed tool calls with lazy grammar
  and schema-guided argument coercion, `json_schema` structured output, thinking budget (`--default-thinking-budget`),
  thinking-loop brake (`TOBU_LOOP_BRAKE=1`), images (`mmproj-BF16`), script ban (`--ban-scripts cjk`), built-in chat
  UI at `/chat`, live metrics at `/tobu/metrics`.
- **Parallel slots & prefix cache:** 4 parallel slots (`TOBU_SLOTS=4`), 131,072-token default context
  (`TOBU_MAX_LEN=524288` supported on 128 GB Strix Halo), RAM + optional SSD prefix cache (`TOBU_FNX_DISK_DIR`,
  `TOBU_FNX_DISK_MB`), with post-decode (`TOBU_FNX_POSTDECODE_CP=1`), auto-tools (`TOBU_FNX_AUTO_TOOLS_CP=1`), and
  message-boundary (`TOBU_FNX_MSG_CP=1`) checkpoints enabled by default.
- **Speculative decoding defaults (all lossless):** `TOBU_FNX_PLE_GPU=1`, `TOBU_FNX_SAVE_BORROWED=1`,
  `TOBU_FNX_SUFFIX=1`, `TOBU_FNX_DEFER_LOGITS=1`, `TOBU_FNX_DRAFT_LATIN=1`, `TOBU_FNX_ASYNC_MTP_KV=1`,
  `TOBU_FNX_DFLASH_MODE=auto`, `TOBU_FNX_DFLASH_CUT=0.40`, `TOBU_FNX_DFLASH_SAMPLED=1`,
  `TOBU_FNX_DFLASH_SAMPLED_CUT=0.65`, `TOBU_FNX_DFLASH_MIN_TOKENS=3.0`, `TOBU_FNX_MTP_SAMPLED_GATE=0.95`,
  `TOBU_FNX_MTP_SAMPLED_WEAK_DROP=0.55`, `TOBU_FNX_MTP_RETRY_TOKENS=4`. Set `TOBU_DFLASH=` to disable DFlash2,
  `TOBU_FNX_SUFFIX=0` for classic prompt lookup, or `TOBU_FNX_XSTORE_TOKENS=1000000` to enable the in-RAM response store
  (default `0` = off).

## Build from source

```bash
docker build -t tobu-build:gfx1151 docker/
engine/build.sh                 # -> engine/build/tobu-q4-35b (and engine/build/tobu-fnx)
```

The build is reproducible (`engine/cmake/reproducible.cmake`). Unit tests (CPU-only, no GPU or weights needed):

```bash
server/run_tests.sh --quick
```

## What's inside

| folder | what |
|---|---|
| `engines/` | edition registry (`registry.json`) and one manifest per edition (weights pins, release binary pin, presets); `engines/mistral5-nano-gfx1151/` holds the Mistral 5 Nano engine source and its server |
| `engine/` | `tobu-q4-35b` (and `tobu-fnx`), the C++/HIP compute core for `gfx1151` (Qwen4-35B-A3B & Flash-Next MoE GEMMs, QSA/GDN, PLE, MTP, DFlash2, SuffixDecoding), derived from Gufo, `flash-next-iq-gufo-extension`, and `llama.cpp/ggml` |
| `server/` | the gateway (`gateway.py`) and the standalone Python agent server of the Qwen editions: OpenAI & Anthropic APIs, slots, prefix store, tool grammar & coercion, thinking-loop brake, vision, metrics, unit tests |
| `bench/` | `tobu bench` and the fixed prompt set |
| `scripts/` | container wrapper (`run-fnx.sh`), server start/stop (`serve.sh`), registry tool (`engines.py`), `.tobu.env` helper, systemd user unit for the gateway |
| `docker/` | build and runtime image (ROCm 10.1.0, pinned base digest) |
| `results/` | measured JSON evidence behind every number above |

## How it was built

Developed with AI coding agents; every change is verified bit-for-bit against the plain greedy reference.

## Contact

David Müller, hakobu GmbH, david.mueller@hakobu.de

## License

Apache License 2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The engine contains MIT-licensed code from Gufo,
`flash-next-iq-gufo-extension`, and `llama.cpp/ggml`, and implements DFlash2 following `z-lab/dflash` (MIT) and
`mikealanni/gufo` (MIT). The Mistral 5 Nano engine contains portions adapted from Crucible (Apache-2.0, Copyright 2026
jaedync) and embeds `stb_image.h` (MIT / public domain). Full details and notices are in [`THIRD_PARTY.md`](THIRD_PARTY.md) and
[`third_party/`](third_party/). Model weights are not included; they are downloaded from Hugging Face
(`unsloth/Qwen4-35B-A3B-GGUF`, Apache License 2.0; `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, Mistral 5 Ecosystem
Open-Weight License) and keep their publishers' terms.
