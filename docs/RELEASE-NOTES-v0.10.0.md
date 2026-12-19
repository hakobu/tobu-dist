<!-- GitHub release body of v0.10.0.
     Speed only: no quality claims. Every number: 120 W profile, Bosgame M5 / Strix Halo 128 GB. -->

# tobu `v0.10.0`: Mistral 5 Nano joins Qwen4, two engines, one port

## Mistral 5 Nano on one Strix Halo box: 2,422 tok/s prefill, 77 tok/s decode, 4.4× / 2.3× llama.cpp

One AMD Ryzen AI Max+ 395 mini PC (**Bosgame M5, 128 GB unified memory, 120 W profile**), single request.
`v0.10.0` adds a second edition with its own engine, a registry to install either or both, and a gateway that serves
all of them on one port.

| 120 W profile, Bosgame M5 / Strix Halo 128 GB | **Mistral 5 Nano** (`tobu-mistral5-nano`, MXFP4) | **Qwen4-35B-A3B** (`tobu-q4-35b`, `UD-Q4_K_XL`) |
|---|---:|---:|
| Prefill, 4K prompt | **2,422 tok/s** (llama.cpp: 545) | **3,701 tok/s** |
| Prefill, 16K prompt | **2,353 tok/s** | — |
| Prefill, 32K prompt | **2,250 tok/s** | **3,425 tok/s** (36K tokens) |
| Decode, single request | **77.1 tok/s** short, **69.4** after 4K, **62.1** after 16K, **64.3** after 32K (llama.cpp: 34.2) | up to **199.9 tok/s** (JSON extraction), **157.8 tok/s** (code) |

Qwen4 binary is the `v0.9.3` binary, unchanged in this release. Prefill: `exact`, `chunk=4096` + MTP
(`q4-v093-prefill-receipt.json`). Decode: greedy, DFlash2 + MTP, 120 W section of `q4-fast-preset-receipt.json`
(measured on `v0.9.1`; decode unchanged in `v0.9.3`). Mistral 5 Nano: exact Q8_0 non-experts, default `--draft 3` (MTP + 2-branch tree), greedy output bit-identical to plain decoding
(SHA-256 over `d=0/2/3/5`). llama.cpp: `b13450`, Vulkan (its fastest backend here), same GGUF, `llama-bench` `pp4096` / `tg128`,
same box. Receipt: `results/2026-12-mistral5-nano/nano-v0100-box1-120w-receipt.json`. Same binary on a second box in the 85 W profile: same decode speed (77.4 tok/s short), 2,171 tok/s prefill at 4K.

### How (Mistral 5 Nano)

- **New standalone engine** `tobu-mistral5-nano` (C++20/HIP for `gfx1151`), its own OpenAI + Anthropic server,
  built-in MTP drafting (depth 3, confidence-gated 2-branch tree), optional Pixtral vision, RAM prefix cache.
- **Prefill:** native `gfx1151` BF16 WMMA MoE (E2M1 → BF16 in 8 ops, 16–24 KB LDS), single-kernel fused scan for the
  recurrent layers, 128-key gather attention (FP16 WMMA, FP32 PV) for MQA prefill, zero-VRAM expand-to-BF16 dense
  GEMM tiles, fused MoE add, B=4096 prefill batches.
- **Decode:** MTP depth 3 with a confidence-gated 2-branch draft tree verified in one pass (up to 8 rows), grouped
  expert dedup, one fused kernel per recurrent layer with zero-copy state rollback, vectorized MQA decode, lossless
  draft LM head and Q4 LM-head screen with exact rescore. 56 → 77 tok/s on the same day, output unchanged.
- Portions of the kernel work are adapted from **[Crucible](https://github.com/jaedync/crucible-strix-halo)**
  by jaedync (Apache-2.0). Thank you. Attribution in `NOTICE`, `THIRD_PARTY.md` and `third_party/crucible/NOTICE`.

### Install

```bash
git clone https://github.com/hakobu/tobu-dist && cd tobu-dist
./install.sh --engine mistral5-nano --no-start   # checks prerequisites, downloads binary + weights (sha256-pinned)
./tobu serve start --engine mistral5-nano
./tobu bench --quick
```

Existing Qwen4 users: `git pull && ./install.sh` does exactly what it did in `v0.9.3` (same binary, same weights,
same settings). Both editions: `./install.sh --engine qwen4,mistral5-nano`.

### One port for all engines: `./tobu gateway`

- Routes by the request's `model` (model id or alias; `claude-*` goes to the default model), across local engines and
  engines on other boxes; `/v1/models` lists all of them with `ready` / `starting` / `down`.
- Waits for an engine that is restarting instead of failing; streams unchanged.
- Live metrics (`/tobu/gateway/metrics`) and per-request statistics (`/tobu/gateway/stats`, JSONL per day; never
  prompt or response text).
- Python standard library only; 27 tests (`python3 -I server/test_gateway.py`).

### Changes

- `engines/registry.json` + one manifest per edition (weights pins, release binary pin, presets); `./tobu engines`,
  `./install.sh --engine/--preset/--list-engines`, `./tobu serve start --engine ID [--preset NAME]`.
- New edition `mistral5-nano` (engine source in `engines/mistral5-nano-gfx1151/`), weights pinned to
  `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `5b23cecc099385045e5a93341377e3996b42a536`.
- `server/gateway.py`, `docs/GATEWAY.md`, `docs/gateway.example.json`, `scripts/systemd/tobu-gateway.service`.
- Qwen4: presets `default`, `fast` (= `--fast`), `low-mem`; binary unchanged.

### Licenses

tobu: Apache-2.0. Mistral 5 Nano weights: **Mistral 5 Ecosystem Open-Weight License** (attribution `2026 - Mistral`;
commercial license needed for Model-as-a-Service offerings or entities above $1B annual revenue; see `LICENSE.md` in
the pinned repository). Qwen4 weights: Apache-2.0. Weights are downloaded from Hugging Face, not bundled.

### Release assets

```text
fc4869be7f6e96a38d27ad5f3c5d31d959d4c261c38b450153d3af0432cb3451  tobu-mistral5-nano   (2,545,592 bytes, reproducible)
235246e4c94977ef7f2a47787c272abc1826739cf78e3735f225df7a1474f6be  tobu-q4-35b   (same bytes as v0.9.3)
```
