# Release Notes — `v0.10.3` (`tobu-mistral5-nano` for AMD Strix Halo `gfx1151`)

**Scope:** engine and server of `engines/mistral5-nano-gfx1151`. `tobu-q4-35b` stays on `v0.10.1`; its Python requirements are fixed.
**Reproducible binary:** `tobu-mistral5-nano`, SHA-256 `8fa16bc43408f61d71440c9a350bcd76141d93dd180ce15789f9ed81ea507cd2`, 2,924,072 bytes, byte-identical across clean builds in different folders.

Mistral 5 Nano writes 41 to 71 % faster with real sampling on one Strix Halo box, serves four users at once, and keeps its prefix
cache across restarts.

## Before and after

| tok/s | `v0.10.2` | `v0.10.3` | change |
|---|---:|---:|---:|
| **Standard sampling, one user** | | | |
| code | 44.9 | 77.0 | +71 % |
| German prose | 34.5 | 48.6 | +41 % |
| tool call | 44.4 | 69.0 | +55 % |
| code after 24K tokens | 41.8 | 67.9 | +62 % |
| German prose after 24K tokens | 34.6 | 51.3 | +48 % |
| **Standard sampling, four users, all together** | | | |
| short prompts, writing only | 40.8 | 97.3 | +139 % |
| short prompts, incl. reading | 40.0 | 93.6 | +134 % |
| 6K-token prompts, writing only | 39.3 | 104.9 | +167 % |
| 6K-token prompts, incl. reading | 27.7 | 45.1 | +63 % |
| **Greedy, one user** | | | |
| code | 70.2 | 83.4 | +19 % |
| German prose | 51.9 | 56.8 | +9 % |
| tool call | 66.3 | 82.3 | +24 % |
| whole-file edit (mostly copied) | 87.4 | 163.0 | +86 % |
| **Reading a cold prompt** | | | |
| 4K tokens | 2,383 | 2,391 | +0 % |
| 32K tokens | 2,234 | 2,220 | -1 % |

GPU memory with 64K tokens per slot and a 256K pool: 59.2 GiB / 60.2 GiB. With the new default settings (4 slots, 1M-token pool) the
engine takes 71.8 GiB including the vision encoder.

Bosgame M5 (AMD Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB), only the built-in GPU visible to the engine, mean package
power 89 to 143 W per run. Same GGUF, same prompts and seeds, `bench/nano_ab.py`, order A B B A, two loads per version.
Standard sampling is temperature 1.0, `min_p` 0.005. Values are medians of 6 answers per prompt (3 seeds x 2 rounds, 256 to 320 tokens), greedy
and four users of 2 to 4. Four users: "incl. reading" counts from sending four different requests at once, "writing only" repeats
them from the prefix cache. `v0.10.2` has one slot and works through four requests one after another.
Receipt: `results/2026-12-mistral5-nano/nano-v0103-ab.json`.

## What is new

- **Sampling with its real cutoff.** The output head scored every token within a wide safety margin exactly, although `min_p` drops
  almost all of them. It now uses the cutoff of the request itself, and the GPU hands over only the tokens that survive.
- **Expert weights stored by column.** After the first matrix of an expert most values are zero. The second matrix is now read only
  where the input is not zero.
- **Four requests at once** with continuous batching and one shared KV pool. With 2 or more requests writing there is no drafting, so
  each single stream is slower than one user alone.
- **SSD prefix cache** (optional): long system prompts and chats come back after a restart without being read again. States with
  pictures are found by the content of the picture.
- **Better drafting for one user:** a smaller draft head, a lookup of text already present in the prompt, a draft tree sized by
  measured step costs. Large for file edits, small for new text.
- **Thinking off** with `reasoning_effort: "none"` or Anthropic `thinking: {"type": "disabled"}`.

## Fixed

- With prompts above about 2K tokens the same greedy request could give different answers (race in the top-k of the sparse attention).
- More than 32 pictures in flight: the engine read blank rows for the ones it had dropped. They are encoded again now.
- `server/requirements.txt`: `tokenizers<1`. Version 1.0 removed calls the Qwen4 server needs.

## Proof

- **The two speed-ups do not change what the model says.** Test build of the same sources: 4,219 sampled token
  distributions compared bit by bit with the old margin, 0 different (217 steps with four users, five sampling settings). Column storage on
  against off: 1,642 of 1,642 steps with the same hash of tokens and distributions (one user). Four users with a fixed schedule: 64/64 full score vectors and 8/8 texts the same. Receipt: `nano-v0103-exact.json`.
- **Quality against the BF16 reference** (5 prompts, 40 positions): `v0.10.2` and `v0.10.3` wrote the same tokens there and have the same
  mean KL (0.0017 / 0.0017) and the same top token in 37/40 / 37/40. Receipt: `nano-v0103-kl-5stream.json`.

## Before you upgrade

- **Greedy answers can differ from `v0.10.2`** once prompt plus answer pass 256 tokens (all four greedy prompts of the table did). Attention now sums
  long key ranges in fixed blocks, so that a result no longer depends on how many tokens are checked at once.
- **With several users the wording of an answer may differ from run to run**, because it depends on when requests meet (seen at temperature 1.5
  without `min_p`).
- **More memory by default:** the KV pool takes up to 11.25 GiB (1M tokens for all slots) instead of 2.8 GiB. On a 96 GB box, or next to
  other programs, set for example `TOBU_MAX_LEN=131072 TOBU_NEMO_KV_POOL_TOKENS=262144 TOBU_NEMO_CACHE_GB=8`. Not tested on a 96 GB box.
- **One slot as before:** `TOBU_SLOTS=1 TOBU_MAX_LEN=262144`.
- **Switches:** `TOBU_NEMO_HEAD_CUT=0` and `TOBU_NEMO_DOWN_COL=0` turn the two speed-ups off. The first one brings nothing at high temperature
  without `min_p` or with a frequency or repeat penalty.
- `nemo_server.py` started by hand listens on `127.0.0.1` (before: `0.0.0.0`). `./tobu serve` already did.

## Upgrade

`git pull && ./install.sh --engine mistral5-nano`. The weights are unchanged.
