# mistral5-nano-gfx1151

Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B, MXFP4) on AMD Strix Halo (`gfx1151`): standalone C++20/HIP engine
`tobu-mistral5-nano` and an OpenAI + Anthropic server in Python, standard library only.

```
engine/    C++/HIP sources, CMakeLists.txt, tests/
server/    nemo_server.py (HTTP, slots), nemo_engine.py (engine process, caches), nemo_format.py (prompt, tools,
           reasoning), nemo_card.py (check for a second GPU), tekken_tok.py (tokenizer); lanes.py, loop_brake.py and chat.html come from the top-level server/
presets/   default.env, fast.env, r9700.env (read by scripts/serve.sh)
data/      expert_counts.bin: which experts are used most (only for the preset r9700)
```

## Run

```bash
./install.sh --engine mistral5-nano
./tobu serve start --engine mistral5-nano
```

Settings are environment variables for `./tobu serve`, or flags of `nemo_server.py` (also through `TOBU_ARGS`):

| variable | flag | default | meaning |
|---|---|---|---|
| `TOBU_SLOTS` | `--slots` | 4 | requests decoded at the same time |
| `TOBU_PRIORITY_SLOTS` | `--priority-slots` | 0 | extra slots reserved for the class `judge`; at most 8 slots in total |
| `TOBU_MAX_LEN` | `--context` | 524288 | tokens per slot |
| `TOBU_NEMO_KV_POOL_TOKENS` | `--kv-pool-tokens` | 0 (auto) | KV pool shared by all slots, 11.25 KiB per token; auto = up to 1M tokens (11.25 GiB), never less than one full slot |
| `TOBU_NEMO_CACHE_GB` | `--cache-max-gb` | 20 | prefix cache in RAM |
| `TOBU_NEMO_DISK_DIR`, `TOBU_NEMO_DISK_GB` | `--disk-dir`, `--disk-max-gb` | off, 40 | prefix cache on SSD, survives restarts |
| `TOBU_NEMO_DRAFT` | `--draft` | 3 | MTP draft depth 0–5; from 3 on a draft tree |
| `TOBU_API_KEY` | `--token` | none | API token |
| `TOBU_PRIORITY_KEYS` | `--priority-keys` | none | file with `<name> <sha256-of-key> [<class>]` per line |

Next to other programs, or on a 96 GB box, lower the pool and the RAM cache, for example
`TOBU_MAX_LEN=131072 TOBU_NEMO_KV_POOL_TOKENS=262144 TOBU_NEMO_CACHE_GB=8`.

The SSD cache files contain the token ids of your prompts. Put the directory where only you can read it.

`reasoning_effort` `none`/`off`/`minimal` and Anthropic `thinking: {"type": "disabled"}` turn thinking off.

If all running requests need more KV memory than the pool has, the newest one of the lowest class ends with the error
`KV pool full`, so that the others can finish.

A single request is decoded with drafting. As soon as 2 or more requests decode at the same time, the engine switches to
plain batched decoding.

With a Radeon AI PRO R9700 (preset `r9700`) several requests are drafted for together.

## Second GPU: Radeon AI PRO R9700

`./tobu serve start --engine mistral5-nano --preset r9700`. Hardware, settings, accuracy and self-test: [`docs/R9700.md`](../../docs/R9700.md). Without this preset the engine
uses the built-in GPU only, also when another one is there.

## Switches

Two speed-ups of `v0.10.3` are on by default and can be turned off, for example to compare. They do not change the
answers: every distribution they produce is bit-identical to the one without them.

| variable | default | meaning |
|---|---|---|
| `TOBU_NEMO_HEAD_CUT` | 2 | sampling: `2` = the output head scores only tokens that the request's own `min_p` / temperature cutoff can keep, and the GPU hands over just those; `1` = the cutoff alone; `0` = the wide safety margin of `v0.10.2` |
| `TOBU_NEMO_DOWN_COL` | 1 | `1` = the second matrix of the experts is stored by column and only columns with a non-zero input are read; `0` = by row as in `v0.10.2` |

The cutoff does not help at high temperature without `min_p`, or with a frequency or repeat penalty; greedy requests never
needed it.

## Pictures

Any number of pictures per request, up to 32 MiB each. The engine keeps the last 32 encoded ones; a request with more has
them encoded again while its prompt is read. Prefix-cache entries belong to the content of a picture, also on the SSD.

## Build and test

```bash
docker build -t tobu-build:gfx1151 docker/             # once
engines/mistral5-nano-gfx1151/build.sh                 # -> engine/build/tobu-mistral5-nano
engine/build/mistral5-nano-build/test_cpu_parity       # CPU only, in the container
python3 -I engines/mistral5-nano-gfx1151/server/test_nemo_server.py      # no GPU
python3 -I engines/mistral5-nano-gfx1151/server/test_nemo_sched.py       # no GPU: pictures, prefix cache, KV pool
python3 -I engines/mistral5-nano-gfx1151/server/test_nemo_card.py        # no GPU: second GPU, fallback, hanging engine
```

The build is bit-identical across folders and machines. `bench/nano_ab.py` compares two releases on one box.
