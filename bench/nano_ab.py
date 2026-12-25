#!/usr/bin/env python3
"""A/B benchmark of two Mistral 5 Nano releases on one box: same GGUF, same prompts, one engine at a time.

Each arm is a checkout (its own server script) plus an engine binary. Order A B B A (--rounds 2), so a drift in
temperature or clocks hits both arms. Measured per arm and round, through /v1/chat/completions:
  sampled  decode tok/s with the model's standard sampling (temperature 1.0, min_p 0.005), several seeds: code, German
           prose, one tool call; then code and prose after about 24K tokens of context
  greedy   the same three prompts and one whole-file edit (mostly copied text) at temperature 0
  prefill  cold prompts of 4K, 24K and 32K tokens
  four     four different requests at once, sampled. "incl. reading": cold prompts, output tokens / time from sending
           to the last token. "writing only": the same prompts again from the prefix cache, output tokens / time from the
           first to the last token. An engine with one slot works through them one after another
  plain    (only with --parts ...,plain) greedy without drafting, the reference for "drafted == plain"
Exactness is reported, not assumed: greedy same on repeat, arm A == arm B per prompt and seed (sha256 of the text).

  python3 -I bench/nano_ab.py --model <model>.gguf \\
      --a-name v0.10.2 --a-tree ../tobu-dist-v0.10.2 --a-bin ../tobu-dist-v0.10.2/engine/build/tobu-mistral5-nano \\
      --b-name v0.10.3 --b-tree . --b-bin engine/build/tobu-mistral5-nano --out results/nano-ab

One release against itself with a switch off: give both arms the same tree and --a-env TOBU_NEMO_DOWN_COL=0.
Strix Halo alone against Strix Halo + Radeon AI PRO R9700: --b-preset r9700 (that arm has to report the card, else the
script stops). A release before v0.11.0 cannot choose between two GPUs: give it an image that shows only the built-in one
(--a-image, docs/R9700.md).
Measuring in pieces: --round 0 now, --round 1 (order B A) later; the runs are added to the same <out>/nano-ab.json.

The box must be free: the script refuses to start below --min-free-gib of available memory. It never stops another
engine. About 5 min per arm and round. Needs docker, like the server.
Writes <out>/nano-ab.json (all runs, medians, system info) and <out>/nano-ab.md (table).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_openai import run_one  # noqa: E402
from tobu_bench import DEV, healthy, system_info  # noqa: E402
from tobu_bench import Sampler as OneGpuSampler  # noqa: E402

SERVER = "engines/mistral5-nano-gfx1151/server/nemo_server.py"
LONG = {"4K": 4096, "6K": 6144, "24K": 24576, "32K": 32768}
CONTEXT = 65536
STANDARD = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
PARTS = ("sampled", "greedy", "prefill", "four", "plain")
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Create or replace a text file",
          "parameters": {"type": "object", "required": ["path", "content"], "properties": {
              "path": {"type": "string"}, "content": {"type": "string", "description": "the whole file"}}}}}]
LOW = {"reasoning_effort": "low"}       # both releases know it and build the same prompt from it
SHORT = [
    {"id": "code", "max_tokens": 320, "extra": LOW, "messages": [{"role": "user", "content":
        "Write a Python class `TtlCache` with get, set, delete, a maximum size with LRU eviction and a time to live per "
        "entry. Add type hints and a short docstring per method. Output only the code."}]},
    {"id": "prose", "max_tokens": 320, "extra": LOW, "messages": [{"role": "user", "content":
        "Schreibe eine kurze Geschichte (ca. 300 Wörter) über einen Heimserver im Keller, der nachts über seine Lüfter "
        "nachdenkt."}]},
    {"id": "tool-call", "max_tokens": 320, "extra": {**LOW, "tools": TOOLS}, "messages": [{"role": "user", "content":
        "Create the file scripts/backup.sh: a bash script that packs a folder given as first argument into a dated "
        "tar.gz in ~/backups, keeps the newest seven archives and prints what it did. Use the tool."}]}]
AFTER = [("long-code", "Write a new C function for this file that prints name, type and shape of every tensor of a "
          "context. Output only the code."),
         ("long-prose", "Erkläre in etwa 250 Wörtern auf Deutsch, was der Quelltext oben macht und für wen er gedacht ist.")]


def card_power_files() -> list[Path]:
    """Power sensors of the GPUs next to the built-in one."""
    return [p for d in Path("/sys/class/drm").glob("card[0-9]*") if "-" not in d.name and str(d / "device") != DEV
            for p in d.glob("device/hwmon/hwmon*/power1_average")]


class Sampler(OneGpuSampler):
    """Also the power of a second GPU, 10 times per second."""

    def __init__(self):
        super().__init__()
        self.card: list[float] = []
        self.files = card_power_files()

    def run(self):
        t = threading.Thread(target=self._card, daemon=True)
        t.start()
        super().run()
        t.join()

    def _card(self):
        while self.files and not self.halt:
            try:
                self.card.append(sum(int(p.read_text()) for p in self.files) / 1e6)
            except (OSError, ValueError):
                pass
            time.sleep(0.1)


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def gtt_used_gib() -> float | None:
    try:
        return round(int(open(DEV + "/mem_info_gtt_used").read()) / 1024**3, 2)
    except OSError:
        return None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class Arm:
    def __init__(self, name: str, tree: str, binary: str, env: list[str], preset: str = "", image: str = ""):
        self.env, self.preset, self.image, self.args = {}, preset, image, []
        if preset:
            f = Path(tree) / f"engines/mistral5-nano-gfx1151/presets/{preset}.env"
            self.env = dict(ln.strip().split("=", 1) for ln in f.read_text(encoding="utf-8").splitlines()
                            if ln.strip() and not ln.startswith("#"))
            self.args = ["--draft", self.env.get("TOBU_NEMO_DRAFT", "3"), "--batch", self.env.get("TOBU_NEMO_BATCH", "4096")]
        self.env.update(kv.split("=", 1) for kv in env)
        self.card: dict = {}
        self.name, self.tree, self.bin = name, Path(tree).resolve(), Path(binary).resolve()
        self.script = self.tree / SERVER
        for p in (self.script, self.bin):
            if not p.is_file():
                raise SystemExit(f"{name}: {p} not found")
        # v0.10.2 and older have one slot and no --slots option
        self.multi_slot = '"--slots"' in self.script.read_text(encoding="utf-8")
        self.proc: subprocess.Popen | None = None
        self.label = f"tobu.bench=nano-ab-{os.getpid()}"

    def start(self, a, log: Path) -> float:
        cmd = [sys.executable, "-I", str(self.script), "--bin", str(self.bin), "--model", a.model,
               "--host", "127.0.0.1", "--port", str(a.port), "--context", str(CONTEXT),
               "--docker-image", self.image or a.docker_image, "--cache-max-gb", "8", *self.args]
        if self.multi_slot:
            cmd += ["--slots", "4", "--kv-pool-tokens", str(4 * CONTEXT)]
        # only the options above and --a-env / --b-env: no TOBU_* setting of this shell may change one arm
        env = {k: v for k, v in os.environ.items() if not k.startswith("TOBU_")}
        env["TOBU_DOCKER_LABEL"] = self.label
        env.update(self.env)
        t0 = time.time()
        with open(log, "w") as f:
            self.proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        while time.time() - t0 < a.start_timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name}: server exited with code {self.proc.returncode}, see {log}")
            if healthy(f"http://127.0.0.1:{a.port}"):
                ready = round(time.time() - t0, 1)
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=10) as r:
                    self.card = json.loads(r.read()).get("card") or {}
                if self.card.get("wanted") and not self.card.get("used"):
                    raise RuntimeError(f"{self.name}: runs without the card: {self.card.get('why_not')}")
                return ready
            time.sleep(1)
        raise RuntimeError(f"{self.name}: not ready after {a.start_timeout:.0f} s, see {log}")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(45)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label={self.label}"],
                             capture_output=True, text=True).stdout.split()
        if ids:                    # only containers with this run's own label
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
        time.sleep(5)              # let the GPU memory go before the next arm loads


def count_tokens(url: str, text: str) -> int:
    body = json.dumps({"model": "mistral5-nano", "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(url + "/v1/messages/count_tokens", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(json.loads(r.read())["input_tokens"])


def long_text(tag: str, n_chars: int, source: str, question: str = "Summarize what the file above does.") -> str:
    return f"[{tag}]\n{source[:n_chars]}\n\n{question}"


def fit_chars(url: str, target: int, source: str) -> int:
    """Largest text slice whose whole prompt stays within `target` tokens (one prefill batch is 4,096 tokens)."""
    lo, hi = 0, min(len(source), target * 6)
    while hi - lo > 8:
        mid = (lo + hi) // 2
        if count_tokens(url, long_text("r0-0", mid, source)) <= target - 4:
            lo = mid
        else:
            hi = mid
    return lo


def ask(url: str, pid: str, messages, max_tokens: int, **extra) -> dict:
    p = {"id": pid, "kind": "", "messages": messages, "max_tokens": max_tokens}
    t0 = time.perf_counter()
    r = run_one(url, "mistral5-nano", p, "", None, extra=extra or None)
    r["t_first"], r["t_end"] = t0 + (r["ttft_s"] or 0), t0 + r["total_s"]
    tm = r.pop("server_timings") or {}
    r["sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()[:16]
    if extra.get("temperature", 0) != 0:
        del r["text"]                  # greedy texts stay in the receipt: they show where two versions part
    r.update(prefill_tps=tm.get("prefill_tok_s"), cached_tokens=tm.get("cached_tokens"))
    return r


def edit_prompt() -> dict:
    """Return-the-whole-file edit: most of the answer repeats the prompt."""
    code = (HERE / "run_openai.py").read_text(encoding="utf-8").split("def main():")[0]
    return {"id": "file-edit", "max_tokens": 1024, "extra": LOW,
            "messages": [{"role": "user", "content": f"```python\n{code}```\n\nRename the function `load_prompts` to "
                          "`read_prompts`. Change nothing else. Return the whole file in one code block."}]}


def together(url: str, reqs: list[tuple]) -> tuple[list[dict], float]:
    """Sends all requests at once -> results, time of sending."""
    out: list = [None] * len(reqs)

    def work(i):
        pid, messages, max_tokens, extra = reqs[i]
        out[i] = ask(url, pid, messages, max_tokens, **extra)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(len(reqs))]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if any(o is None for o in out):
        raise RuntimeError("a parallel request failed")
    return out, t0


def measure(arm: Arm, url: str, rnd: int, a, chars: dict, source: str, emit):
    def run(kind, pid, messages, max_tokens, **extra):
        s = Sampler()
        s.start()
        try:
            r = ask(url, pid, messages, max_tokens, **extra)
        finally:
            s.halt = True
            s.join()
        r.update(arm=arm.name, round=rnd, kind=kind, seed=extra.get("seed"),
                 power_w=round(statistics.mean(s.p), 1) if s.p else None,
                 card_power_w=round(statistics.mean(s.card), 1) if s.card else None,
                 sclk_mhz=round(statistics.mean(s.c)) if s.c else None)
        emit(r)

    def user(content):
        return [{"role": "user", "content": content}]

    ask(url, "warmup", user("Count from 1 to 30."), 64)
    seeds = [100 + k for k in range(a.seeds)]                        # the same in every round: repeats are visible
    if "sampled" in a.parts:
        for seed in seeds:                                           # prompts alternate, no run repeats the one before it
            for p in SHORT:
                run("sampled", p["id"], p["messages"], p["max_tokens"], **p["extra"], **STANDARD, seed=seed)
        for pid, q in AFTER:                                         # the first one reads, the others take it from the cache
            for seed in seeds:
                run("sampled", pid, user(long_text(f"r{rnd}", chars["24K"], source, q)), 256, **LOW, **STANDARD, seed=seed)
    if "greedy" in a.parts:
        for p in [*SHORT, edit_prompt()]:
            run("greedy", p["id"], p["messages"], p["max_tokens"], **p["extra"])
    if "plain" in a.parts:
        for p in [*SHORT, edit_prompt()]:
            run("plain", p["id"], p["messages"], p["max_tokens"], draft_depth=0, **p["extra"])
    if "prefill" in a.parts:
        for rep in range(2):                                         # a new first line each time: cold, same text in both arms
            for size in ("4K", "24K", "32K"):
                run("prefill", size, user(long_text(f"r{rnd}-{rep}", chars[size], source)), 16)
    if "four" in a.parts:
        short = [SHORT[0], SHORT[1], SHORT[2], {**SHORT[0], "messages": user("Write a Rust function that parses an ISO 8601 "
                 "date into year, month and day without crates, with tests. Output only the code.")}]
        for rep in range(2):
            sets = {"short": [(p["id"], user(f"[{rnd}-{rep}-{i}] " + p["messages"][0]["content"]), 256,
                               {**p["extra"], **STANDARD, "seed": 200 + i}) for i, p in enumerate(short)]}
            if rep == 0:
                sets["6K context"] = [(f"6K-{i}", user(long_text(f"r{rnd}-u{i}", chars["6K"], source, AFTER[i % 2][1])), 256,
                                       {**LOW, **STANDARD, "seed": 300 + i}) for i in range(4)]
            for name, reqs in sets.items():
                for mode in ("incl. reading", "writing only"):
                    pw = Sampler()
                    pw.start()
                    try:
                        out, t0 = together(url, reqs)
                    finally:
                        pw.halt = True
                        pw.join()
                    if mode == "writing only":
                        t0 = min(o["t_first"] for o in out)
                    wall, toks = max(o["t_end"] for o in out) - t0, sum(o["completion_tokens"] for o in out)
                    emit({"arm": arm.name, "round": rnd, "kind": "four", "id": f"{name}, {mode}", "wall_s": round(wall, 2),
                          "completion_tokens": toks, "total_tps": round(toks / wall, 2),
                          "power_w": round(statistics.mean(pw.p), 1) if pw.p else None,
                          "card_power_w": round(statistics.mean(pw.card), 1) if pw.card else None,
                          "ttft_s_max": max(o["ttft_s"] or 0 for o in out), "requests": out})


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def summarize(rows: list[dict], names: list[str]) -> dict:
    def pick(arm, kind, pid=None):
        return [r for r in rows if r["arm"] == arm and r["kind"] == kind and (pid is None or r["id"] == pid)]
    table = []

    def line(metric, vals):
        a, b = (med(v) for v in vals)
        table.append({"metric": metric, names[0]: a, names[1]: b, "runs": dict(zip(names, vals)),
                      "delta_pct": round((b / a - 1) * 100, 1) if a and b else None})
    def ids(kind):
        return list(dict.fromkeys(r["id"] for r in rows if r["kind"] == kind))
    for kind, label in (("sampled", "standard sampling"), ("greedy", "greedy")):
        for pid in ids(kind):
            line(f"{label}, {pid}", [[r["decode_tps"] for r in pick(n, kind, pid)] for n in names])
    for pid in ids("four"):
        line(f"four users, {pid}", [[r["total_tps"] for r in pick(n, "four", pid)] for n in names])
    for size in ids("prefill"):
        line(f"reading {size}, cold", [[r["prefill_tps"] for r in pick(n, "prefill", size)] for n in names])

    exact = {}
    for n in names:
        shas = {p: [r["sha256"] for r in pick(n, "greedy", p)] for p in ids("greedy")}
        plain = {p: {r["sha256"] for r in pick(n, "plain", p)} for p in ids("plain")}
        exact[n] = {"greedy_same_on_repeat": f"{sum(len(set(v)) == 1 for v in shas.values())}/{len(shas)}"
                    if any(len(v) > 1 for v in shas.values()) else "not repeated"}
        if plain:
            exact[n]["drafted_equals_plain"] = f"{sum(set(shas[p]) == plain[p] for p in plain)}/{len(plain)}"
            exact[n]["differs_from_plain"] = [p for p in plain if set(shas[p]) != plain[p]]
    for kind in ("greedy", "sampled", "four"):
        by: list[dict] = [{} for _ in names]
        for r in rows:
            if r["kind"] != kind:
                continue
            for q in r.get("requests") or [r]:
                key = (r["round"], r["id"], q["id"], r.get("seed"), q["prompt_tokens"])
                by[names.index(r["arm"])].setdefault(key, []).append(q["sha256"])
        common = [k for k in by[0] if k in by[1]]
        if common:
            exact[f"{kind}_arms_equal"] = f"{sum(by[0][k] == by[1][k] for k in common)}/{len(common)}"
            exact[f"{kind}_arms_differ_on"] = sorted({f"{k[1]}: {k[2]}" for k in common if by[0][k] != by[1][k]})
    cached = [f"{r['arm']} {r['id']}" for r in rows if r["kind"] == "prefill" and r.get("cached_tokens")]
    return {"table": table, "exactness": exact, "prefill_not_cold": cached}


def markdown(res: dict, names: list[str]) -> str:
    s, i = res["summary"], res["system"]
    out = [f"| median, tok/s | {names[0]} | {names[1]} | change |", "|---|---:|---:|---:|"]
    f = lambda v: "-" if v is None else (f"{v:,.0f}" if v >= 1000 else f"{v:.1f}")                    # noqa: E731
    for r in s["table"]:
        d = "-" if r["delta_pct"] is None else f"{r['delta_pct']:+.1f} %"
        out.append(f"| {r['metric']} | {f(r[names[0]])} | {f(r[names[1]])} | {d} |")
    for key, label in (("gtt_loaded_gib", "GPU memory after loading, GiB"), ("gtt_after_gib", "GPU memory after the runs, GiB")):
        v = [med([l.get(key) for l in res["loads"] if l["arm"] == n]) for n in names]
        if None not in v:
            out.append(f"| {label} | {v[0]:.1f} | {v[1]:.1f} | {v[1] - v[0]:+.1f} |")
    if any(r.get("card_power_w") for r in res["runs"]):
        for kind, label in (("sampled", "writing"), ("prefill", "reading"), ("four", "four users")):
            v = [[med([r.get(k) for r in res["runs"] if r["arm"] == n and r["kind"] == kind]) for k in ("power_w", "card_power_w")] for n in names]
            if None not in v[0] + v[1]:
                out.append(f"| power while {label}, W: Strix Halo chip + card | {v[0][0]:.0f} + {v[0][1]:.0f} | {v[1][0]:.0f} + {v[1][1]:.0f} | |")
    out += ["", *(f"- {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in s["exactness"].items())]
    if s["prefill_not_cold"]:
        out.append(f"- WARNING, prefill not cold: {s['prefill_not_cold']}")
    p = [r["power_w"] for r in res["runs"] if r.get("power_w")]
    out.append(f"- {i.get('cpu')}, mean package power per run {min(p):.0f}-{max(p):.0f} W, {i['date']}" if p else
               f"- {i.get('cpu')}, {i['date']}")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    for x in "ab":
        ap.add_argument(f"--{x}-name", required=True)
        ap.add_argument(f"--{x}-tree", required=True, help="checkout with the server script of this arm")
        ap.add_argument(f"--{x}-bin", required=True, help="engine binary of this arm")
        ap.add_argument(f"--{x}-env", action="append", default=[], metavar="KEY=VALUE", help="environment of this arm's server")
        ap.add_argument(f"--{x}-preset", default="", help="preset of this arm (engines/mistral5-nano-gfx1151/presets), e.g. r9700")
        ap.add_argument(f"--{x}-image", default="", help="docker image of this arm [--docker-image]")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--rounds", type=int, default=2, help="loads per arm, order A B B A ...")
    ap.add_argument("--round", type=int, default=None, help="run only this round and add it to <out>/nano-ab.json (replaces its --parts there)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per prompt with standard sampling")
    ap.add_argument("--parts", default="sampled,greedy,prefill,four", help="comma list of " + ", ".join(PARTS))
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--docker-image", default="tobu-build:gfx1151")
    ap.add_argument("--min-free-gib", type=float, default=70)
    ap.add_argument("--start-timeout", type=float, default=300)
    a = ap.parse_args()
    a.parts = [p for p in a.parts.split(",") if p]
    if set(a.parts) - set(PARTS):
        ap.error("--parts: unknown " + ", ".join(sorted(set(a.parts) - set(PARTS))))
    a.model = str(Path(a.model).resolve())
    arms = [Arm(a.a_name, a.a_tree, a.a_bin, a.a_env, a.a_preset, a.a_image),
            Arm(a.b_name, a.b_tree, a.b_bin, a.b_env, a.b_preset, a.b_image)]
    names = [x.name for x in arms]
    if names[0] == names[1]:
        ap.error("the arms need different names")
    free = mem_available_gib()
    if free < a.min_free_gib:
        print(f"only {free:.0f} GiB available, need {a.min_free_gib:.0f}: free the box first (nothing was started)",
              file=sys.stderr)
        return 2
    if healthy(f"http://127.0.0.1:{a.port}"):
        print(f"port {a.port} is in use", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # runs the finally blocks: no engine stays behind

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    source = (HERE / "prompts" / "ctx-32k.txt").read_text(encoding="utf-8")
    res = {"tool": "bench/nano_ab.py", "system": system_info(), "model": os.path.basename(a.model),
           "seeds": a.seeds, "standard_sampling": STANDARD, "context": CONTEXT, "docker_image": a.docker_image,
           "arms": {x.name: {"binary_sha256": sha256_file(x.bin), "slots": 4 if x.multi_slot else 1, "preset": x.preset, "env": x.env} for x in arms},
           "loads": [], "runs": []}
    old = out / "nano-ab.json"
    if a.round is not None and old.exists():
        was = json.loads(old.read_text(encoding="utf-8"))
        if any(was[k] != res[k] for k in ("model", "seeds", "context", "arms")):
            print(f"{old} holds runs of other arms or settings: choose another --out", file=sys.stderr)
            return 2
        res["loads"], res["runs"] = was["loads"], [x for x in was["runs"] if x["round"] != a.round or x["kind"] not in a.parts]
    chars: dict = {}
    url = f"http://127.0.0.1:{a.port}"

    def save():
        res["summary"] = summarize(res["runs"], names)
        (out / "nano-ab.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def emit(r):
        res["runs"].append(r)
        v = r.get("total_tps") or r.get("decode_tps")
        print(f"{r['arm']:9} r{r['round']} {r['kind']:8} {r['id']:26} {v!s:>7} tok/s  "
              f"prefill {r.get('prefill_tps')!s:>7}  {r.get('sha256', '')}", flush=True)

    for rnd in range(a.rounds) if a.round is None else [a.round]:
        for arm in (arms if rnd % 2 == 0 else arms[::-1]):
            gtt0 = gtt_used_gib()
            try:
                t = arm.start(a, out / f"server-{arm.name}-r{rnd}.log")
                gtt = gtt_used_gib()
                res["loads"].append({"arm": arm.name, "round": rnd, "ready_s": t, "gtt_before_gib": gtt0,
                                     "gtt_loaded_gib": gtt, "card": arm.card})
                print(f"== {arm.name} round {rnd}: ready in {t} s, GTT {gtt0} -> {gtt} GiB", flush=True)
                if not chars:
                    chars.update({k: fit_chars(url, n, source) for k, n in LONG.items()})
                measure(arm, url, rnd, a, chars, source, emit)
                res["loads"][-1]["gtt_after_gib"] = gtt_used_gib()
            finally:
                arm.stop()
            save()
    md = markdown(res, names)
    (out / "nano-ab.md").write_text(md, encoding="utf-8")
    print("\n" + md + f"\n-> {out}/nano-ab.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
