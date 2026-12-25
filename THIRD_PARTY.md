# Third-party code and data in tobu-dist

tobu's own code is under the Apache License 2.0 (`LICENSE`, `NOTICE`). The parts below come from other projects and
keep their own licenses. All incorporated source code is MIT-licensed, so the combination can be distributed under
Apache-2.0 as long as their notices travel with the source and with the binary. The full upstream notice files are in
`third_party/`.

## Original work in tobu (hakobu GmbH)

Everything listed here was written by hakobu GmbH and is under Apache-2.0. Everything else comes from the upstream
projects below, under their MIT licences. Each row names its origin: "ours" means designed and written by tobu;
"ours, known technique" means our own implementation of a published idea, which the credits column names.

### Whole files and directories that are ours

`server/` (except `json_schema_to_grammar.py`); `engine/tobu/`; `engine/tests/`; `engine/cmake/`;
`engine/CMakeLists.txt`; `engine/build.sh`; `engine/qwen_kernels.txt`; `engine/src/dflash_*`;
`engine/src/kernels/rocm/dflash*`; `bench/` (except the llama.cpp text in `bench/prompts/ctx-*.txt`); `scripts/`;
`docker/`; `install.sh`; `tobu`; `results/`; the documentation.
Our changes inside upstream files carry a `tobu` comment at the changed place.

### Kernels and engine (`tobu-q4-35b` / `tobu-fnx`)

| technique | where | origin | credit |
|---|---|---|---|
| Qwen4-35B-A3B architecture support (`qwen4exp`, 40 trunk layers + MTP, QSA/GDN hybrid, PLE n-gram gather on GPU `TOBU_FNX_PLE_GPU`, Q6_K/Q5_K/Q4_K routed WMMA prefill) | `engine/src/config.cpp`, `weights.cpp`, `device_model.*`, `executor.*`, `kernels.hip.cpp` | ours + upstream Gufo ports | Gufo (`gufo-org/gufo`, MIT); Qwen4 architecture (Apache-2.0) |
| DFlash2 causal block drafter (`--dflash`), `gfx1151` coalesced `v_ring`, barrier-free 2-pass Split-K `Attend`, VGPR-only `TopK`, `auto` mode routing, and lossless sampled confidence cut (`TOBU_FNX_DFLASH_*`) | `engine/src/dflash_*`, `engine/src/kernels/rocm/dflash*` | ours, known technique | Model computation: `z-lab/dflash` (MIT, Copyright (c) 2026 Z Lab) & `llama.cpp` `src/models/dflash*.cpp` (MIT, The ggml authors); confidence cut & trunk taps: `mikealanni/gufo` @ `499cd1a8` (MIT, gufo contributors) |
| Lossless speculative-decode optimizations: deferred bonus-token logits (`TOBU_FNX_DEFER_LOGITS`), Tier-2 Latin draft head (`TOBU_FNX_DRAFT_LATIN`), async MTP KV (`TOBU_FNX_ASYNC_MTP_KV`), calibrated sampled gates (`TOBU_FNX_MTP_SAMPLED_*`) | `engine/src/engine.*`, `executor.*`, `batch.cpp`, `mtp_policy.hpp`, `kernels.hip.cpp` | ours | builds on Gufo MTP & `DraftVocab` |
| MoE-aware frequency SuffixDecoding (`TOBU_FNX_SUFFIX`), Qwen-XML tool hints (`kToolBase`), and `gfx1151` MoE marginal-cost gate (`MtpCycleCosts`) | `engine/gufo/src/core/speculative/prompt_lookup.hpp`, `engine/tobu/corpus.hpp`, `engine/src/mtp_costs.hpp` | ours, known technique | SuffixDecoding (Oliaro et al., 2024, arXiv:2411.04975); prompt lookup decoding (Saxena, 2023) |
| Paired IQ3_S/IQ4_XS expert gate+up prefill kernel and register-resident IQ4_NL expert down kernel (bit-identical) | `engine/src/kernels/rocm/kernels.hip.cpp`, `executor.cpp`; `TOBU_FNX_IQ_PAIR`, `TOBU_FNX_IQ_DOWN` | ours; extends Gufo's paired Q4_K/Q5_K and register-resident down kernels | layout after Gufo; ideas from observing halogen (clean-room, see below) |
| Crucible-adapted gfx1151 Qwen4 optimizations: provably lossless Cauchy-Schwarz Q3-g32 target `lm_head` screen (`TOBU_FNX_LM_SCREEN`, default ON), zero-extra-VRAM Q3-g32 draft LM head for MTP & DFlash2 (`TOBU_FNX_DRAFT_Q3_HEAD`, default ON), bit-exact shared-expert down `kRowGroup=4` (default ON), plus opt-in `--fast` (`TOBU_Q4_FAST=1`) 8-row mask-sorted Union QSA FlashAttention (`TOBU_FNX_QSA_UNION`) and BF16 wide-prefill residual stream (`TOBU_FNX_RES_BF16`) | `engine/src/kernels/rocm/mmq/head_screen.*`, `engine/src/kernels/rocm/qsa_union.*`, `kernels.hip.cpp`, `executor.*`, `dflash.cpp` | ours + Crucible adaptations | Crucible (`jaedync/crucible-strix-halo`, `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`, Apache-2.0) |
| Row-by-row bit-identity tests and benchmarks for kernels | `engine/tests/*`, `engine/cmake/fnx_tests.cmake` | ours | – |
| `tobu-q4-35b` / `tobu-fnx`: engine process, binary command protocol (`SYNC`, `SYNCCP`, `STEP`, `STEPB`, `EVAL`, `LOGITS`, `SAVE`/`LOAD`, `CONFIG`, `PEEK`, `IMAGE`, `PERSIST`, `STATS`, `EFFECTIVE_CONFIG`), and crash diagnostics | `engine/tobu/tobu_fnx.cpp`, `crash.hpp` | ours | – |
| Per-request `CONFIG`: grammar, thinking budget, sampling, and script ban (MTP/DFlash2 stay on with grammar & sampling) | `tobu_fnx.cpp`, `server/engine_flashnext.py` | ours (wiring) | `JsonConstraint`, `ReasoningBudget`: Gufo |
| `PEEK`, multi-session `STEPB` batcher, configurable prefill chunk size, flat corpus index with in-place updates, script ban (`scripts.hpp`), tool-name escape path, PLE loader, `TEACH` export, `SCORE` | `engine/tobu/*`, `engine/src/engine.cpp`, `engine/gufo/src/core/sampling.*`, `json_constraint.*` | ours | `DecodeBatch`: Gufo; `--ple` convention: llama.cpp |
| Compute-source `state_id` and byte-reproducible build (`reproducible.cmake`) | `engine/cmake/state_id.cmake`, `reproducible.cmake` | ours | – |

### Server

| technique | where | origin | credit |
|---|---|---|---|
| OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs, streaming, `/props`, `/health`, `/tobu/metrics` | `server/api.py`, `server/server.py` | ours | behaviour modelled on llama.cpp `llama-server` |
| Qwen4-35B-A3B model-card defaults, official GGUF Jinja chat template (`{% generation %}`, `reasoning_effort`, `preserve_thinking`), and schema-guided tool-call argument coercion (`anyOf`/`oneOf`/`allOf`/`$ref`) | `server/server.py`, `server/api.py`, `server/chat.py`, `server/gguf_read.py`, `server/sampling.py` | ours | Qwen4 chat template & defaults: Qwen / unsloth GGUF metadata |
| Prefix store on a snapshot grid (RAM + SSD), post-decode checkpoints (`TOBU_FNX_POSTDECODE_CP`), auto-tools & message-boundary checkpoints (`TOBU_FNX_AUTO_TOOLS_CP`, `TOBU_FNX_MSG_CP`), fair chunked prefill | `server/engine_flashnext.py` | ours (store, checkpoints, grid exactness) | in-pass checkpoints: Gufo; prefix caching: SGLang RadixAttention (Zheng et al., 2024), vLLM; chunked prefill: Sarathi-Serve (Agrawal et al., OSDI 2024) |
| Thinking-loop brake (`TOBU_LOOP_BRAKE=1`): detects degenerate repetition inside `<think>` and cleanly closes reasoning to emit the answer on the same slot | `server/loop_brake.py`, `server/server.py` | ours | – |
| Speculative sampling at full width (exact rejection sampling), lazy tool-call grammar, forced grammar drafts, thinking budget with answer reserve, vision pipeline with SSRF guards, non-stream client disconnect detection, crash reporting, optional priority lanes | `server/sampling.py`, `tool_format.py`, `think_budget.py`, `media.py`, `client_gone.py`, `crash_report.py`, `lanes.py` | ours | rejection sampling: Gufo / Leviathan et al. (ICML 2023) & Chen et al. (2023); tool grammar: `llama.cpp` (`qwen3_coder`, `json_schema_to_grammar.py`, MIT); jump-forward drafts: SGLang (2024) |
| Hardening: 127.0.0.1 bind, constant-time API auth, `/chat` HttpOnly SameSite=Strict session cookie, 0600 auth file, Host allowlist, CSP, network-isolated engine container | `server/server.py`, `scripts/run-fnx.sh` | ours | – |

## Upstream code included in `engine/`

Taken from MIT-licensed projects and trimmed to the parts this edition runs. Every taken file carries a header line
naming its origin; tobu's changes inside upstream files are marked `tobu`.

| path | origin | license |
|---|---|---|
| `engine/gufo/` | **Gufo** (<https://github.com/gufo-org/gufo>), tag `v0.34.0` (`2845939b`): core headers and runtime pieces (GGUF reader, mapped files, host pages, weight upload, sampling) | MIT, Copyright (c) 2026 gufo contributors. `engine/LICENSE.gufo`; notices in `third_party/gufo/` |
| `engine/src/` (except `kernels/rocm/mmq/` and `dflash*`) | **flash-next-iq-gufo-extension** (<https://github.com/storm1er/flash-next-iq-gufo-extension>), commit `9ce08ce` (`v0.2.0`) by Quentin Decaunes (`storm1er`), itself derived from Gufo's `qwen38_flash_next` model and Qwen family libraries | MIT, Copyright (c) 2026 gufo contributors. `engine/LICENSE.flash_next_iq`, `third_party/flash-next-iq-gufo-extension/` |
| `engine/src/` ROCm/HIP kernel & decode ports | **Gufo** (<https://github.com/gufo-org/gufo>) upstream commits up to `9594b1cc`: `#1433` (`f0733481` async MALL decode prefetch), `#1453` (`286ddd48` batched GDN rollback), `#1459` (`524c5bd0` non-temporal GDN stores, fused router GEMV+TopK, fused GDN decode + deferred state ring, fused HC mix + MoE epilogue, opt-in Q8_0 look-ahead), `#1631` (`e9e1da35` load-time BF16→Q8_0 HC mixer re-encoding), `#1674` (`e1356c27` wide WMMA `DenseBf16Gemm`), `#1688` (`a731a5fa` streaming `HcCombine` & double-buffered Q5_K down), `#1695` (`ffccb9e3` Qwen4 weak final MTP proposal drop), `#1696` (`a8d67cd1` Q6_K 2-row dense MMVQ), `#1705` (`9ab4568c` tail-rank shrink) | MIT, Copyright (c) 2026 gufo contributors. `engine/LICENSE.gufo` |
| `engine/src/kernels/rocm/mmq/` | **llama.cpp / ggml** MMQ/MMVQ kernels, as vendored by `flash-next-iq-gufo-extension` (`VENDOR.md`) | MIT, Copyright (c) 2023-2026 The ggml authors. `engine/LICENSE.llama.cpp` |
| `engine/src/dflash_*`, `engine/src/kernels/rocm/dflash*` | Original tobu C++/HIP implementation following **z-lab/dflash** (<https://github.com/z-lab/dflash>, MIT, Copyright (c) 2026 Z Lab), **llama.cpp** `src/models/dflash*.cpp` (MIT, The ggml authors), and **mikealanni/gufo** @ `499cd1a8` (MIT, Copyright (c) 2026 gufo contributors) | Apache-2.0 (tobu code); upstream references MIT |

### Crucible (Apache-2.0) in the Mistral 5 Nano and Qwen4 engines

| what | where | origin | license |
|---|---|---|---|
| Portions of the `gfx1151` prefill/decode kernel and draft-tree optimizations of `tobu-mistral5-nano` (marked `Portions adapted from Crucible` at each place) | `engines/mistral5-nano-gfx1151/engine/src/kernels.hip.cpp`, `kernels.hpp`, `engine.cpp` | **Crucible** (<https://github.com/jaedync/crucible-strix-halo>), tag `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`, modified by hakobu GmbH for the NemoChonk-Nano architecture | Apache-2.0, Copyright 2026 jaedync. License text identical to `LICENSE`; upstream NOTICE in `third_party/crucible/NOTICE` |
| Portions of the Qwen4 `gfx1151` target `lm_head` Cauchy-Schwarz screen / Q3-g32 draft head and the 8-row Union QSA FlashAttention prefill (marked `Adapted from Crucible` / `Portions adapted from Crucible` in the file header) | `engine/src/kernels/rocm/mmq/head_screen.hip.cpp`, `head_screen.hpp`, `engine/src/kernels/rocm/qsa_union.hip.cpp`, `qsa_union.hpp` | **Crucible** (<https://github.com/jaedync/crucible-strix-halo>), tag `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`, modified by hakobu GmbH for `tobu-q4-35b` (`v0.10.1`) | Apache-2.0, Copyright 2026 jaedync. Upstream NOTICE in `third_party/crucible/NOTICE` |
| Gateway design (forward unchanged, rewrite only the model id, readiness marking) | `server/gateway.py` | crucible-kiln gateway, design only, no code copied | Apache-2.0 (tobu code) |

Clean-room note: some Flash-Next prefill techniques (paired IQ gate/up and register-resident IQ4_NL down) were chosen
after observing the behaviour and timing of halogen, a commercial closed-source engine. No code was copied from it.
Nothing is taken from AGPL projects.

The reduced-vocabulary draft head, the prompt-lookup drafter and the cost-model draft tree of `tobu-mistral5-nano`
(`v0.10.3`) were written from a description of the method published for TandemEngine (AGPL-3.0), without its source code.
No code was copied.

## Release binaries (`tobu-q4-35b`: `gfx1151`; `tobu-mistral5-nano`: `gfx1151` and `gfx1201`)

Built from `engine/` and `engines/mistral5-nano-gfx1151/engine/` in `docker/Dockerfile` (base image `rocm/dev-ubuntu-24.04:10.1.0-full`, pinned by digest):
- `tobu-q4-35b` contains compiled code from the MIT parts above, header-only ROCm libraries hipCUB (BSD-3-Clause), rocPRIM (MIT), and rocWMMA (MIT) (`third_party/gufo/licenses/{hipcub,rocprim,rocwmma}.txt`), and links dynamically at run time against ROCm (HIP, hipBLAS, hipBLASLt), ICU 74, OpenSSL (`libcrypto`), and `libgomp` from the container image.
- `tobu-mistral5-nano` is a standalone C++20/HIP engine (Apache-2.0) embedding `stb_image.h` (MIT / Public Domain, Sean Barrett, `engines/mistral5-nano-gfx1151/engine/src/stb_image.h`) for PNG/JPEG/BMP/GIF decoding, linking dynamically at run time only against ROCm (`libamdhip64`, `libhipblas`) and standard C/C++ libraries from the container image.

## `server/json_schema_to_grammar.py`

Copied unchanged from llama.cpp (`examples/json_schema_to_grammar.py`), apart from a header comment. Used for
structured output and tool parameters. MIT License, Copyright (c) 2023-2026 The ggml authors (`engine/LICENSE.llama.cpp`).

## `bench/prompts/ctx-8k.txt`, `ctx-32k.txt`

Long-context benchmark inputs: the first 28,000 and 112,000 bytes of `ggml/src/ggml.c` from llama.cpp commit `8af68d4`,
used unchanged as prompt text. MIT License, Copyright (c) 2023-2026 The ggml authors.

## Model weights (not included)

`install.sh` downloads from Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`, pinned revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`):
- `UD-Q4_K_XL` (2 shards), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (official Dec-7 Unsloth MTP head), and `mmproj-BF16.gguf` —
  all licensed under the **Apache License 2.0** (Qwen4-35B-A3B / Unsloth GGUF).
- `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` — GGUF conversion by Unsloth of
  `RadixArk/Qwen4-35B-A3B-Dflash2` (revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`), also under the **Apache
  License 2.0** (`MTP/DFLASH_LICENSE`, `MTP/DFLASH_NOTICE`).

For the `mistral5-nano` edition, `install.sh --engine mistral5-nano` downloads from Hugging Face
(`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, pinned revision `5b23cecc099385045e5a93341377e3996b42a536`):
- `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (including integrated MTP head) and optional
  `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` — licensed under the **Mistral 5 Ecosystem Open-Weight License**
  (modified MIT, attribution `2026 - Mistral`; commercial license required for Model-as-a-Service offerings or entities
  exceeding \$1B annual revenue; see `LICENSE.md` in the pinned repository).

Weights are not bundled with tobu and retain their publishers' licenses.
