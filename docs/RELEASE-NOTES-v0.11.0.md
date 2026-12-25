# Release Notes — `v0.11.0` (Mistral 5 Nano on Strix Halo plus Radeon AI PRO R9700)

**Scope:** engine and server of `engines/mistral5-nano-gfx1151`. `tobu-q4-35b` stays on `v0.10.1`.
**Reproducible binary:** `tobu-mistral5-nano`, SHA-256 `cc35cd3892dbc7397d0db4ababf1af4ef739ba1ea91cae9a8e1b529b512df7ac`, 5,495,968 bytes, byte-identical across clean builds in different folders. One file for both cases,
with and without the card.

With a Radeon AI PRO R9700 next to it, a Strix Halo machine reads prompts 2.7 to 2.8 times and writes 1.8 to 2.0 times as fast. The model (about 54 GiB) does not
fit on the 32 GB card and does not have to. **Without the card everything stays as in `v0.10.3`, bit by bit.**

## One halo against halo plus card

| tok/s | one halo (`v0.10.3`) | halo + R9700 | change |
|---|---:|---:|---:|
| **Writing, one user** | | | |
| code | 76.9 | 138.9 | +81 % |
| German prose | 48.6 | 99.6 | +105 % |
| tool call | 68.9 | 128.4 | +86 % |
| code after 24K tokens | 67.8 | 123.3 | +82 % |
| German prose after 24K tokens | 51.1 | 100.3 | +96 % |
| **Four users, all together** | | | |
| short prompts, writing only | 99.4 | 206.3 | +107 % |
| short prompts, incl. reading | 94.1 | 191.3 | +103 % |
| 6K-token prompts, writing only | 104.9 | 212.8 | +103 % |
| 6K-token prompts, incl. reading | 45.2 | 99.8 | +121 % |
| **Reading a cold prompt** | | | |
| 4K tokens | 2,386 | 6,323 | +165 % |
| 24K tokens | 2,261 | 6,293 | +178 % |
| 32K tokens | 2,216 | 6,170 | +178 % |
| **Greedy, one user** | | | |
| code | 83.4 | 158.6 | +90 % |
| German prose | 56.8 | 104.4 | +84 % |
| tool call | 82.3 | 150.6 | +83 % |
| whole-file edit (mostly copied) | 163.1 | 301.9 | +85 % |

Bosgame M5 (Ryzen AI Max+ 395, 128 GB) with an ASRock Radeon AI PRO R9700 Creator over OCuLink at PCIe 3.0 x4. Same model file, prompts and seeds, `bench/nano_ab.py`, order A B B A, two loads per version. Standard sampling: temperature 1.0, `min_p` 0.005. One user: medians of 6 answers per prompt (3 seeds x 2 rounds, 256 to 320 tokens); reading 4, greedy 2, four users 2 to 4 values. "Incl. reading" counts from sending four different requests at once; "writing only" repeats them from the prefix cache. One halo does not draft while several users write.

Power of the two chips, no reading at the wall:

| W, Strix Halo chip + card | one halo | halo + R9700 |
|---|---:|---:|
| writing, one user | 99 + 3 (card idle) | 59 + 208 |
| four users | 100 + 3 (card idle) | 71 + 214 |
| reading | 139 + 3 (card idle) | 87 + 273 |

## How it works

- The card holds everything each token needs: attention, recurrent blocks, shared experts, output head, KV cache. The 512 experts per layer stay in the shared memory of
  Strix Halo, where the built-in GPU computes them. Both work on the same layer at the same time.
- The 137 most used experts per layer are on the card as well. While writing, the engine splits the work so that both GPUs finish together. While reading, the
  card takes up to 53 % of it.
- Several users are drafted for in one step (only with the card).

## Start

```bash
git pull && ./install.sh --engine mistral5-nano --preset r9700
python3 -I bench/r9700_check.py      # self-test, about 3 minutes
```

The server checks card, memory, link and driver before it starts. If something is missing, it says what and runs on Strix Halo alone. Hardware list, BIOS and kernel settings,
expected values and known problems: [`docs/R9700.md`](R9700.md).

## What to know

- **Reading with the card is not bit-identical.** Its matrix units round differently. After 20 texts of 2K to 12K tokens, compared with `v0.10.3` on one halo:

  | against `v0.10.3` on one halo | KL mean | median | largest | same best token |
  |---|---:|---:|---:|---:|
  | with the card, preset | 4.06e-03 | 2.47e-03 | 1.57e-02 | 16 of 20 |
  | with the card, `TOBU_NEMO_SPLIT_PF_CARD=0` | 2.71e-03 | 1.99e-03 | 1.29e-02 | 19 of 20 |
  | one halo, blocks of 2,048 instead of 4,096 | 8.99e-04 | 0.00e+00 | 1.38e-02 | 19 of 20 |

  On average that is 4.5 times as far as one halo is from itself, more than the limit we had set ourselves (1.25 times). So we tested whether the model gets worse:

  - The real next token at 157 places in eight texts of up to 48K tokens, read in blocks of 2,048: mean loss 0.690 on one halo, 0.691 with the card (difference +0.001, 95 % interval -0.008 to +0.010).
  - Tasks behind 19K to 26K tokens of context, one halo and with the card: numbers found 35 and 35 of 36, tool calls right 8 and 8 of 8, Python functions that pass their tests 7 and 7 of 8. 49 of 52 answers are the same word for word.
  - The limits for this test were fixed before it ran, and it met all of them. It is a small test: it would show a clear loss, not a tiny one.

  `TOBU_NEMO_SPLIT_PF_CARD=0` leaves all expert work to the built-in GPU: reading 4,789 instead of 6,195 tok/s (-23 %; 20 texts of 2K to 12K tokens). The dense layers still run on the card, so even then reading is not
  bit-identical to one halo.
- **Writing is exact:** from the same saved state the engine wrote the same 5 texts with and without the card, with bit-identical scores at 271 compared places.
- **Tested on one machine** with one card (ASRock Radeon AI PRO R9700 Creator) over OCuLink, which runs at PCIe 3.0 x4 there. Other cards: no promises; the guide says what
  would have to be true.
- **Energy per token** of the two chips, compared with one halo: about 1.5 times as much for writing code, about 7 % less for reading. Dock and power supply come on top.
- **A GPU that does not answer for 5 seconds** ends the engine and the server (exit code 1) instead of sending something wrong. Use `Restart=on-failure`.

## Without the card

- Same answers as `v0.10.3`. The new engine and `v0.10.3` wrote the same 17 texts with bit-identical scores at 733 compared places (one user, 24K context, four users with a fixed schedule). The same work took both equally long (49 and 50 seconds, one run each).
- New: on a machine with a second GPU the engine now picks the built-in one by itself. `v0.10.3` could end up on the card, where the model does not fit.
- New: an error in the middle of a streamed answer arrives as an error event instead of a second HTTP header.

## Proof

- **Without the card = `v0.10.3`:** 17 of 17 texts and 733 of 733 full score vectors (262,144 values each) bit-identical: one user with five sampling settings, a 23K-token prompt, four users with a fixed schedule.
- **Writing with the card = without:** from the same saved states 5 of 5 texts and 271 of 271 score vectors bit-identical.
- **Build:** clean builds in different folders are byte-identical and match the pin.
- **Without a GPU:** 49 server tests, 29 of them for the card: made-up machines without card, with a full or smaller card, slow link, a GPU that hangs while reading or writing, an engine that does not start with the card.

Receipts: `results/2026-12-mistral5-nano/nano-v0110-{ab,proof,quality,selftest}.json`.

## Upgrade without the card

`git pull && ./install.sh --engine mistral5-nano`. The weights are unchanged.
