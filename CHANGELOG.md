# Changelog

## v0.11.0 — Mistral 5 Nano (`tobu-mistral5-nano`) on Strix Halo plus Radeon AI PRO R9700

New preset `r9700` for exactly this pair; without the card everything stays as in `v0.10.3`, bit by bit. Numbers, proof and limits: [`docs/RELEASE-NOTES-v0.11.0.md`](docs/RELEASE-NOTES-v0.11.0.md). Hardware, setup and self-test: [`docs/R9700.md`](docs/R9700.md).

- **Two GPUs, one model:** dense layers, output head and KV cache on the card, all 512 experts per layer in the shared memory of Strix Halo. Standard sampling, one halo → with the card: code 76.9 → 138.9 tok/s, German prose 48.6 → 99.6 tok/s, tool call 68.9 → 128.4 tok/s, four users 99.4 → 206.3 tok/s, reading 24K 2,261 → 6,293 tok/s.
- **Often used experts on the card** (`TOBU_NEMO_SPLIT_HOT_EXPERTS_GB`, 12 GiB = 137 per layer), chosen by the shipped counts `data/expert_counts.bin`. While writing, the work is split so that both GPUs finish together; the sum keeps its order and its bits.
- **Reading with the card** (`TOBU_NEMO_SPLIT_PF_CARD`, 0.53): the card computes up to 53 % of the expert work. `0` turns this share off. Reading is not bit-identical to one halo, with or without it (rounding); the notes say how far off and what a quality test showed.
- **Drafting for several users in one step** (`TOBU_NEMO_BATCH_SPEC`), with the card only.
- **Check before the start** (`server/nemo_card.py`): card, memory, link through the whole PCIe chain, driver. Falls back to Strix Halo alone with a reason, also shown in `/health`.
- **Self-test:** `bench/r9700_check.py`. `bench/nano_ab.py` can give an arm a preset and records the power of both chips.
- **A GPU that hangs for 5 s** ends engine and server (exit code 1); no result of that step is sent.
- **Without the card:** on a machine with a second GPU the built-in one is picked automatically; errors in a running stream arrive as an error event.
- **Binary:** contains programs for `gfx1151` and `gfx1201`, reproducible (`sha256: cc35cd3892dbc7397d0db4ababf1af4ef739ba1ea91cae9a8e1b529b512df7ac`, `5,495,968` bytes).

## v0.10.3 — Mistral 5 Nano (`tobu-mistral5-nano`): 41 to 71 % faster with real sampling, four users at once, SSD prefix cache

Engine and server of the Mistral 5 Nano edition; `tobu-q4-35b` stays on `v0.10.1`. Numbers against `v0.10.2`, how they were measured and what to know before upgrading: [`docs/RELEASE-NOTES-v0.10.3.md`](docs/RELEASE-NOTES-v0.10.3.md).

- **Sampling cutoff in the output head** (`TOBU_NEMO_HEAD_CUT`, default 2): exact scores only for tokens the request's own `min_p` / temperature can keep; the GPU lists the survivors. Every distribution bit-identical.
- **Second expert matrix by column** (`TOBU_NEMO_DOWN_COL`, default 1): only columns with a non-zero input are read. Bit-identical, reading speed unchanged.
- **Parallel requests:** 4 slots by default (`TOBU_SLOTS`, up to 8 including `TOBU_PRIORITY_SLOTS`) with continuous batching and one paged KV pool (up to 512K tokens per slot). Priority classes, queue limits and `429`/`529` with `Retry-After` as in the Qwen4 server. No drafting while 2 or more requests write. If all of them run out of KV pages, the newest of the lowest class ends with `KV pool full`.
- **Prefix cache:** RAM as before, plus an optional SSD cache that survives restarts (`TOBU_NEMO_DISK_DIR`, `TOBU_NEMO_DISK_GB`).
- **Drafting (one request):** 49,152-row draft head with the prompt's own rare tokens, prompt lookup merged into the MTP draft tree, tree size chosen per step by a measured cost model. Every drafted token is still verified by the full model.
- **Pictures:** cached states are identified by the content of a picture instead of its running number; more than 32 pictures in flight are encoded again instead of being read as blank.
- **Fix, top-k race:** prompts above about 2K tokens could give different greedy outputs from run to run. New GPU test `test_topk_determinism`.
- **Greedy output changes past position 256:** attention splits long key ranges into fixed 64-key blocks, so a result no longer depends on how many tokens are verified at once.
- **Thinking off:** `reasoning_effort` `none`/`off`/`minimal` and Anthropic `thinking: {"type": "disabled"}`.
- **Changed defaults:** 512K tokens per slot and a KV pool of up to 1M tokens (11.25 GiB instead of 2.8 GiB); `nemo_server.py` started by hand listens on `127.0.0.1` instead of `0.0.0.0`.
- **`server/requirements.txt`:** `tokenizers<1`; version 1.0 removed calls that the Qwen4 server needs.
- **`bench/nano_ab.py`:** A/B benchmark of two Nano releases on one box, standard sampling first.
- **Binary:** reproducible (`sha256: 8fa16bc43408f61d71440c9a350bcd76141d93dd180ce15789f9ed81ea507cd2`, `2,924,072` bytes).

## v0.10.2 — Mistral 5 Nano (`tobu-mistral5-nano`): load no longer keeps the whole GGUF in RAM (2026-12-20)

Bug fix for weight loading; kernels, decode and output are unchanged. `tobu-q4-35b` stays on `v0.10.1`.

- **Problem:** every weight tensor was uploaded with `hipMemcpy` straight from the read-only GGUF `mmap`. ROCm registers that pageable range as a userptr and keeps the pages resident, so during load the whole file (~56 GB) stayed in RAM next to the GPU copy (~60 GB GTT). On a 128 GB box with ~16 GB of other memory residents free memory reached 0 and the load hung (busy-wait in `rocr::core::BusyWaitSignal::WaitRelaxed`, GPU idle).
- **Fix:** tensor ranges of at least 1 MiB inside the GGUF mapping are copied through a 256 MiB pinned host buffer (CPU `memcpy` mmap -> buffer, `hipMemcpy` buffer -> device), then `madvise(MADV_DONTNEED)` releases the uploaded file pages. Small tensors keep the plain `hipMemcpy`; if `hipHostMalloc` fails the loader falls back to it.
- **Measured** (same loader change on the development engine; the load path is identical): resident file pages stay ~0 during load; on the box above the engine is ready in 32 s (the second box, unpatched, needs 68 s). Greedy output bit-identical to the unpatched engine (temperature 0, 200 tokens incl. reasoning, same md5).
- **Binary:** reproducible, two clean builds in `tobu-build:gfx1151` byte-identical (`sha256: 19876f68c800127256cce008d9d4bf9b54518a14b000d4974e44dd34162573ab`, `2,546,856` bytes). The same container rebuilds the unchanged `v0.10.0` sources to the published `fc4869be…`. Details in [`docs/RELEASE-NOTES-v0.10.2.md`](docs/RELEASE-NOTES-v0.10.2.md).

## v0.10.1 — Qwen4-35B-A3B (`tobu-q4-35b`): bit-exact decode +0.8 to +4.1 %, opt-in `--fast` prefill about +3 % (2026-12-19)

Adapted key `gfx1151` decode and prefill optimizations from Crucible (`jaedync/crucible-strix-halo`, `v0.49.0`, commit `6ba3a5246520aad8269f58202a041bceb212e949`, Apache-2.0, attributed in `THIRD_PARTY.md`, `NOTICE` and file headers) for `tobu-q4-35b` (`mistral5-nano` unchanged). Headline from one clean back-to-back A/B on `box1` (120 W profile) against `v0.9.3`: default decode **+0.8 % to +4.1 %** with 9/9 bit-identical output, `--fast` prefill **about +3 %** (+1.3 % at `100k`). Default prefill is unchanged (within ±0.5 %).

- **Default (100% Bit-Exact vs `v0.9.3`, 9/9 greedy SHA-256 incl. `ctx-100k`):**
  - **Provably lossless Cauchy-Schwarz Q3-g32 target `lm_head` screen (`TOBU_FNX_LM_SCREEN=3`, default ON):** screens 248,320 vocabulary rows with exact Cauchy-Schwarz upper bounds and rescores only surviving candidates in exact `Q8_0` (`lm_head` `1.88 → 1.22 ms/step`, 0 VGPR spills).
  - **Zero-extra-VRAM Q3-g32 draft LM head for MTP & DFlash2 (`TOBU_FNX_DRAFT_Q3_HEAD=1`, default ON):** reuses the target Q3-g32 screen table for speculative drafting (`MtpHead` draft LM head `185.5 → 92.1 ms`, `2.01×` faster, 0 extra VRAM).
  - **Bit-exact shared-expert down `kRowGroup=4` (default ON):** improved L2 activation reuse on wide prefill (`-7.1 ms` on `4k`).
  - **Measured default gains on `box1` (120 W profile vs `v0.9.3`):** `code_ar_256` `58.09 → 60.46 tok/s` (+4.08%), `ctx-100k_ar` `50.92 → 52.87 tok/s` (+3.83%), `ctx-32k_ar` `54.64 → 56.40 tok/s` (+3.22%), `code_mtp_256` `122.55 → 126.30 tok/s` (+3.06%), `code_df_256` `122.77 → 126.48 tok/s` (+3.02%), `ctx-8k_df` `160.56 → 162.80 tok/s` (+1.40%), `ctx-8k_ar` `54.65 → 55.79 tok/s` (+2.09%), `cold-4k_ar` `54.88 → 55.60 tok/s` (+1.31%), `ctx-32k_mtp` `191.19 → 192.69 tok/s` (+0.78%), all 9/9 bit-identical SHA-256. Default prefill moves by -0.24 % to +0.23 % (noise).
- **Opt-In `--fast` Preset (`TOBU_Q4_FAST=1` / `presets/fast.env`, OFF by default):**
  - **BF16 wide-prefill residual stream (`TOBU_FNX_RES_BF16=1`, 0 extra scratch when OFF):** halves residual memory traffic in wide prefill (`HcCombineMoeF16` `-21.1%`, `HcCombineVec4Streamed` `-19.1%`).
  - **8-row mask-sorted Union QSA FlashAttention (`TOBU_FNX_QSA_UNION=1`, 0 extra VRAM, 0 dynamic LDS):** coalesces sparse attention tiles across 8 query rows (`-30.4 ms` QSA on `32k`).
  - **Measured `--fast` gains on `box1` (120 W vs `v0.9.3 --fast` / vs `v0.9.3 default`):** `cold-4k` `3,834 → 3,961 tok/s` (+3.31%), `ctx-32k_ar` `3,622 → 3,735 tok/s` (+3.12% / +4.74% vs default, bit-exact), `ctx-32k_mtp` `3,475 → 3,581 tok/s` (+3.05% / +4.59% vs default, bit-exact), `ctx-100k_ar` `3,387 → 3,432 tok/s` (+1.33% / +3.19% vs default, bit-exact), `ctx-8k_df` `3,561 → 3,579 tok/s` (+0.51%). Bit-exact vs `v0.9.3 --fast` on `ctx-32k`, `ctx-100k` and `code_df_256`; not on `cold-4k` and `ctx-8k` (BF16 residual changes a later greedy token), and on `ctx-8k_df` that trajectory lowers DFlash2 decode `159.41 → 151.60 tok/s` (-4.90%). Full-vocab (248,320) KL vs F32 default: `3.50e-3` (`4k`), `5.87e-3` (`8k`), `7.03e-6` (`32k`), 100% top-1 match.
- **Not closed:** the remaining prefill gap to Crucible is mainly weight format (`UD-Q4_K_XL` keeps dense layers in 8.5 bpw `Q8_0`, Crucible's `EXL3-4.08` uses about 4 bpw), not a missing kernel.
- **Verification & receipts:**
  - Added [`results/2026-12-qwen4-35b-a3b/q4-v0101-receipt.json`](results/2026-12-qwen4-35b-a3b/q4-v0101-receipt.json) and [`docs/RELEASE-NOTES-v0.10.1.md`](docs/RELEASE-NOTES-v0.10.1.md).
  - Byte-reproducible binary verified across two clean builds in `tobu-build:gfx1151` (`sha256: 30fcf77afee87aec0d6e4a79ed9e3d05d2a8d26b9259b9b036a5084b971c43b5`, `104,436,848` bytes).

## v0.10.0 — Mistral 5 Nano (`tobu-mistral5-nano`) `gfx1151` Prefill & Speculative Tree Decode Engine (+79% prefill -> 2,422 tok/s, +38% exact Q8_0 decode -> 77.1 tok/s, 120 W profile) (2026-12-19)

Ported and adapted key `gfx1151` kernel and speculative-decoding optimizations from Crucible (`jaedync/crucible-strix-halo`, Apache-2.0, attributed in `NOTICE` and file headers) while keeping **exact Q8_0 non-experts** and **provably lossless speculative verification** as the default path:

- **Prefill Track (+79% over pre-Crucible baseline `~1,350 tok/s` at 120 W profile; `pf-4k = 2,422 tok/s`, `pf-16k = 2,353 tok/s`, `pf-32k = 2,250 tok/s`):**
  - **`B=4096` batch + `M<=128` MoE tiles (`963967e`)** and **native `gfx1151` BF16 WMMA Grouped MoE (`10d76da`)** (`515 ms` total MoE prefill).
  - **Bit-exact single-kernel `FusedScan` GDP prefill (`d65a8c0`)** upgraded to **8-lane/row Compact-BF16 `FusedScan` (`0cbcc69`, `TOBU_NEMO_GDP_8LANE=0`)**: `values=2` key reuse, 3-step `v_add_f32_dpp` via `d_row_peer`, `d_local_sync()`, direct BF16-panel `l.wo` output (`gdp_step 227.7 → 126.3 ms`, −32% overall KL vs BF16 ref, `top1 37/40 → 39/40`).
  - **128-key `GatherAttention` FP16-WMMA / FP32-PV MQA prefill (`5b31271`, `TOBU_NEMO_MQA_GATHER=0`)**: branchless `raw_buffer_load_b64` PV, reverse-order causal scheduling, 19 KiB LDS, 0 scratch (`mqa_attn 185.8 → 71.9 ms`, 2.59× faster, lower KL `0.00364` vs `0.00394`).
  - **Zero-extra-VRAM Expand-to-BF16 + Native BF16 WMMA `TileProduct<128|256>` dense GEMM (`3a25c49`, `TOBU_NEMO_BF16_DENSE=0`)** + fused `W1 → relu_tanh_sqr → BF16-panel → W2` for Dense FFN & Shared Expert (`0` scratch/spills, `16–24 KiB` LDS; `pf-4k 1,810 → 2,189 tok/s`, −5.1% overall KL / −28.4% on `pf_4k`).
  - **BF16 `d_streams_` + fused MoE `update_extra` add + skip redundant prefill `PlanarActQ8` (`0e8d8b5`, `TOBU_NEMO_HC_BF16=0`)**: `pf-4k 2,415.9 tok/s`, `pf-16k 2,351.8 tok/s`, `pf-32k 2,257.2 tok/s` (greedy match vs `llama.cpp` Vulkan ref: `short_en 0/64 → 46/64`, `long_4k 29/64 → 64/64`; vs BF16 ref: `pf_4k 43/160 → 94/160`).
- **Decode Track (Exact Q8_0 non-experts + Provably Lossless Speculation; `short-64` `55.9 → 77.1 tok/s`, `pf-4k` `51.5 → 69.4 tok/s`, `pf-32k` `52.0 → 64.3 tok/s`, 120 W profile):**
  - **Provably lossless Cauchy-Schwarz Q4 `lm_head` screen (`5c2a7ef`)** with exact `PlanarQ8` rescore.
  - **32K prefix + 7K band-selected IQ4 draft LM head (`2016e84`, `TOBU_NEMO_DRAFT_PREFIX=0`)**: streaming `aux=6` loads, reuses `output_draft_q4_` + prior scores (`69 MB` vs `453 MB`/draft, 5/5 bit-exact SHA-256).
  - **Streaming `aux=6` + `COLS=2` `NT=1..8` multi-column GEMVs (`66840a0`)**: PlanarQ8, PlanarIQ4, BF16, fused quad GDP (`wq+wk+wv+wg`), fused triple MQA (`wq+wk+wv`), and grouped-verify MoE expert dedup with fused `PlanarActQ8` output (`5/5` bit-exact SHA-256).
  - **Single-kernel fused GDP decode `n=1..8` + Zero-Copy `GdpBankMap` (`b9baa83`)**: collapses `gdp_conv` + `gdp_step` + `gdp_gate_norm` + `PlanarActQ8` into 1 kernel/layer (`3.1 KiB` LDS) and replaces the 31.6 MB `hipMemcpy` rollback with 0-byte host-side slot commit (`5/5` bit-exact SHA-256).
  - **Confidence-gated 2-branch speculative tree `PlanTree2` (`86eba74`, `bb0cade`, `TOBU_NEMO_TREE=0`)**: wired into both `DecodeGreedy` and `DecodeCycle` (server streaming path, greedy + penalties + exact tree sampling), batched `m=2` sibling `blk.40` drafting with `TreeFork::Siblings()`, GPU `-6.0` margin top-2 ranker (`16–32 B` D2H), `TreeFork` ancestor masking across GDP/MQA/DSA, multi-token `k_lightning_indexer_w32_slice_mc<1..8>`, off-spine KV/hidden compaction, Q8_0-tuned reach thresholds, and server default `--draft 3` (`0..5` supported; `18/18` bit-exact SHA-256 across `d=0/2/3/5` and `DecodeCycle`).
  - **Zero-LDS zero-barrier 128-bit vectorized MQA decode (`k_mqa_attn_vec8`, `TOBU_NEMO_MQA_VEC8=0`), `blk.40` Routed-MoE overlap on `moe_stream_`, fused `ssm_alpha+ssm_beta` BF16 pair GEMV, and register-cached parallel-scan DSA Top-K (`114f22f`)**: 5-stream `check_nano_kl_ab.py` gate strictly improved vs BF16 ref & `llama.cpp` (`top1 36/40 → 37/40`, `pf_4k 8/8 top1` & `max_kl 0.0132 → 0.0116`, `code_py 13/64 → 64/64` vs `llama.cpp`, `long_4k 64/64` vs `llama.cpp`).
- **Verification & receipts:**
  - Verified on both `box1` (120 W profile, reproducible binary `fc4869be`: `short-64 d=3 77.1 tok/s`, `pf-4k pf 2,422 / tg 69.4 tok/s`, `pf-16k pf 2,353 / tg 62.1 tok/s`, `pf-32k pf 2,250 / tg 64.3 tok/s`; realistic prompts: `code_py 65.6`, `short_en 64.5`, `long_4k 61.2`, `short_de 54.9 tok/s`, all 100% bit-exact vs `d=0`; receipt `results/2026-12-mistral5-nano/nano-v0100-box1-120w-receipt.json`) and `box2` (~85 W profile: D2 `ALL_EXACT=True (16/16)`, decode matching `box1` 1:1).
  - Live HTTP cold 32,566-token `/v1/chat/completions` verified at `100%` IPC parity (`nemo_server.py` single-slot chunking, no multi-slot batch cap).
- **Multi-engine registry:** `engines/registry.json` + per-edition manifests; `./install.sh --engine/--preset/--list-engines`,
  `./tobu serve start --engine ID [--preset NAME]`, `./tobu engines`. Without `--engine` everything stays as in v0.9.3.
- **Gateway:** `./tobu gateway` (`server/gateway.py`, standard library only): one port for all engines, routing by
  model/alias, readiness wait, streaming passthrough, live metrics and JSONL statistics; 27 tests.
- **Qwen4:** binary unchanged (v0.9.3, sha256 `235246e4…`); presets `default`, `fast`, `low-mem`.
- Release pins may carry `TODO` placeholders while a release is prepared; `scripts/engines.py validate --release`
  rejects them and `install.sh` refuses to download such a binary.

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
