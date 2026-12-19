# v0.10.0 integration plan (internal, delete before tagging)

Branch `release-v0.10.0-prep`, based on the release branch of the build box at `0e8d8b5`
("mistral5-nano: P3b … 2416 tok/s"). GitHub `main` = `v0.9.3` (`db09899`).

## What the sources contain

| source | content | state vs `v0.9.3` |
|---|---|---|
| release branch (build box) | rebased multi-engine commits (`03baff5`, `06b8bef`, `a1b536a`), WIP `2928509` (Mistral 5 Nano edition: engine source, edition server, manifest, presets, qwen4 `fast` preset, THIRD_PARTY), then 9 Nano kernel commits up to `0e8d8b5` (Crucible-derived prefill/decode wins, NOTICE line) | base of this branch |
| `multi-engine` (local) | registry, `scripts/engines.py`, `./tobu` CLI, MULTI-ENGINE.md, on top of `v0.9.0` | already contained: `git range-diff` shows the same three commits, adapted to `v0.9.3` (`--fast`, v0.9.3 pins). Nothing left to take. |
| `gateway` (worktree, `9dece37`) | `server/gateway.py`, 27 tests, GATEWAY.md, example config, systemd user unit, `./tobu gateway` | based on `2928509` (ancestor of the release branch): cherry-picked cleanly |

`engine/` (Qwen4 `tobu-q4-35b`) is unchanged since `v0.9.3`, so the Qwen4 binary stays the v0.9.3 binary
(`235246e4…`). Only the Nano engine (`engines/mistral5-nano-gfx1151/engine/`) is new code.

## Steps on this branch

1. Cherry-pick the gateway commit; `python3 -I server/test_gateway.py` green.
2. Release pins: Nano binary sha256 / size / URL as `TODO-final` placeholders (the old pin `96a59e12…` was a WIP
   build). `scripts/engines.py validate` accepts placeholders, `validate --release` rejects them; `install.sh` refuses
   to download a placeholder-pinned binary and points to `--build`. Qwen4 keeps the v0.9.3 sha256, tag `v0.10.0`
   (asset re-uploaded, same bytes).
3. Weights pin Nano: `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `5b23cecc099385045e5a93341377e3996b42a536`,
   Mistral 5 Ecosystem Open-Weight License (unchanged from the WIP commit).
4. Attribution: Crucible (Apache-2.0, Copyright 2026 jaedync) in NOTICE, THIRD_PARTY.md and
   `third_party/crucible/NOTICE` (upstream NOTICE, verbatim). NOTICE no longer claims Crucible code in Qwen4 (engine/
   unchanged since v0.9.3).
5. README (two editions, gateway, speed tables at 120 W), `docs/RELEASE-NOTES-v0.10.0.md` draft, CHANGELOG entry.
6. Leak scan of `git diff v0.9.3` (LAN IPs, tailnet names, home paths, tokens, customer names, box hostnames).
7. Website `tobu-dist-web` branch `multi-model` in sync (separate repo).

## Before tagging (final)

- [ ] Rebase/merge this branch onto the final release branch from the build box (Nano kernel work continues there;
      conflicts expected only in `engines/mistral5-nano-gfx1151/engine/src/*`, which this branch does not touch).
- [ ] Build `tobu-mistral5-nano` reproducibly in `tobu-build:gfx1151` (two clean builds, same sha256); fill
      `engine.release.sha256`, `size_bytes`, `url` in `engines/mistral5-nano-gfx1151/manifest.json` and
      `V0100_NANO_BIN` in `scripts/test_engines.py`; `python3 -I scripts/engines.py validate --release` must pass.
- [ ] Final Nano numbers (decode, prefill 4K/16K/32K) with receipt JSON under `results/2026-12-mistral5-nano/`,
      120 W profile, measured power logged; replace every `TODO-final` in README, release notes, website.
- [ ] llama.cpp comparison for Nano and Qwen4 only if measured on the same box with receipts (none exist yet).
- [ ] Crucible commit hash in THIRD_PARTY.md.
- [ ] `server/run_tests.sh --quick`, `scripts/test_engines.py`, Nano `test_nemo_server.py`, gateway tests.
- [ ] Release assets: `tobu-q4-35b` (same bytes as v0.9.3), `tobu-mistral5-nano`, `.sha256` files.
- [ ] Delete this file.
