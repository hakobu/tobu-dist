#!/usr/bin/env python3
"""Self-test for Strix Halo + Radeon AI PRO R9700, against a running server (docs/R9700.md). Takes about 3 minutes.

  ./tobu serve start --engine mistral5-nano --preset r9700
  python3 -I bench/r9700_check.py [--url http://127.0.0.1:8080] [--out my-machine.json]

Asks the server whether it uses the card, lets it find a number in a long text, reads and writes like bench/nano_ab.py
and puts the results next to those of the test machine. Nobody else should use the server meanwhile. Exit code 0: the
card is used, the answers are right, no value is more than a quarter below the test machine.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nano_ab import AFTER, LOW, SHORT, STANDARD, Sampler, ask, fit_chars, long_text, together  # noqa: E402

# tok/s of the test machine, medians of results/2026-12-mistral5-nano/nano-v0110-ab.json (PCIe 3.0 x4)
EXPECTED = {"reading 24K": 6293, "writing code": 139, "writing prose": 100, "writing tool-call": 128,
            "writing after 24K": 123, "four users, writing": 206}
TOLERANCE = 0.75


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def report(r: dict) -> bool:
    """The table of one run -> everything all right?"""
    card = r["card"]
    print(f"card in use: {card.get('link') or 'link unknown'}, {card.get('hot_experts_per_layer')} of 512 experts per layer on the card, "
          f"{card.get('memory_free_gib')} GiB free")
    for w in card.get("warnings") or []:
        print("warning: " + w)
    print(f"\n{'tok/s, median':22}{'here':>8}{'test machine':>14}")
    low = []
    for name, values in r["tok_s"].items():
        v, want = statistics.median(values), EXPECTED[name]
        bad = want > 0 and v < TOLERANCE * want
        low += [name] if bad else []
        print(f"{name:22}{v:8.0f}{want:14.0f}{'   LOW' if bad else ''}")
    for name, v in r["power_w"].items():
        print(f"power while {name}: Strix Halo chip {statistics.mean(x[0] for x in v):.0f} W, card {statistics.mean(x[1] for x in v):.0f} W")
    for name, good in r["checks"].items():
        print(f"{name}: {'yes' if good else 'NO'}")
    ok = all(r["checks"].values()) and not low
    print("\nresult: " + ("all good" if ok else "see LOW and NO above; docs/R9700.md, \"Known problems\""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="", help="write all values to this JSON file")
    ap.add_argument("--show", default="", metavar="FILE", help="only print the table of a file written with --out")
    a = ap.parse_args()
    if a.show:
        return 0 if report(json.loads(Path(a.show).read_text(encoding="utf-8"))) else 1
    url = a.url.rstrip("/")
    with urllib.request.urlopen(url + "/health", timeout=10) as r:
        health = json.loads(r.read())
    card = health.get("card") or {}
    if not card.get("used"):
        print("The server runs WITHOUT the card: " + (card.get("why_not") or "it was not started with --preset r9700"))
        return 1
    print("the server uses the card; measuring, about 3 minutes ...", flush=True)

    tag, power = time.strftime("%H%M%S"), {}
    got: dict[str, list[float]] = {k: [] for k in EXPECTED}

    def run(name, pid, messages, max_tokens, key="decode_tps", **extra):
        s = Sampler()
        s.start()
        try:
            r = ask(url, pid, messages, max_tokens, **extra)
        finally:
            s.halt = True
            s.join()
        got[name].append(r[key] or 0.0)
        power.setdefault(name.split()[0], []).append((statistics.mean(s.p or [0]), statistics.mean(s.card or [0])))
        return r

    source = (HERE / "prompts" / "ctx-32k.txt").read_text(encoding="utf-8")
    chars = fit_chars(url, 24576, source)
    ask(url, "warmup", user("Count from 1 to 30."), 64)

    # 1. right answers: a number hidden in a long text, and the same answer twice
    half = chars // 2
    hidden = f"[{tag}]\n{source[:half]}\n\nNote: the password of the old lighthouse is 74193.\n\n{source[half:chars]}\n\nWhat is the password of the old lighthouse? Answer with the number."
    r = run("reading 24K", "needle", user(hidden), 400, key="prefill_tps", **LOW)
    found = "74193" in r["text"]
    twice = [ask(url, "twice", user("Name the planets of the solar system with one fact each."), 200, **LOW)["sha256"] for _ in range(2)]
    checks = {"number found in 24K tokens": found, "same answer twice": twice[0] == twice[1]}

    # 2. speed
    for k in range(2):
        run("reading 24K", "cold", user(long_text(f"{tag}-{k}", chars, source)), 16, key="prefill_tps")
    for seed in (101, 102, 103):
        for p in SHORT:
            run(f"writing {p['id']}", p["id"], p["messages"], p["max_tokens"], **p["extra"], **STANDARD, seed=seed)
        run("writing after 24K", "long", user(long_text(tag, chars, source, AFTER[0][1])), 256, **LOW, **STANDARD, seed=seed)
    reqs = [(p["id"], user(f"[{tag}-{i}] " + p["messages"][0]["content"]), 256, {**p["extra"], **STANDARD, "seed": 200 + i})
            for i, p in enumerate([*SHORT, SHORT[0]])]
    together(url, reqs)
    out, _ = together(url, reqs)
    got["four users, writing"].append(sum(o["completion_tokens"] for o in out) / (max(o["t_end"] for o in out) - min(o["t_first"] for o in out)))

    result = {"card": card, "tok_s": got, "checks": checks, "power_w": power}
    ok = report(result)
    if a.out:
        Path(a.out).write_text(json.dumps({"ok": ok, **result}, indent=1) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
