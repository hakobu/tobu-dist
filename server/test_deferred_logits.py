#!/usr/bin/env python3
"""Targeted GPU repro & regression tests for deferred-logits correctness.

Reproduces and verifies fixes for:
  1. HIGH: stale `logits_deferred_` after mid-request abort + SYNC/EVAL on the same slot
     (followed by PEEK, LOGITS, SAVE, STEP).
  2. MEDIUM: deferred logits invalidated by another slot's prefill/decode (followed by
     PEEK, LOGITS, SAVE, STEP max_tokens=1, STEP).
  3. Exact-prefix-hit SYNC right after a deferred cycle + cross-slot overwrite.
  4. Seeded sampled (T=0.6) deferred cycle + cross-slot overwrite + PEEK/LOGITS/STEP(1)/EVAL.
  5. 128-token greedy bit-identity on EN + DE (DEFER_LOGITS=1 vs DEFER_LOGITS=0).

Usage:
  python3 server/test_deferred_logits.py --bin /path/to/tobu-q4-35b \
      --model /path/to/model.gguf --mtp /path/to/mtp.gguf [--dflash /path/to/dflash.gguf]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine_flashnext as ef  # noqa: E402


def _words(text: str) -> list[int]:
    b = text.encode("utf-8")
    pad = (-len(b)) & 3
    padded = b + b"\x00" * pad
    return [len(b), *struct.unpack(f"<{len(padded) // 4}i", padded)]


class RawClient:
    """Minimal synchronous client speaking tobu-fnx binary protocol over stdin/stdout."""

    def __init__(self, cmd: list[str], env: dict[str, str]):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self.proc.stdin and self.proc.stdout
        self.slot = 0

    def close(self) -> str:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        err = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
        return err

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        assert self.proc.stdout
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise RuntimeError("tobu-fnx EOF")
            buf += chunk
        return bytes(buf)

    def call(self, cmd: int, *data: int, slot: int = 0, raw: bool = False):
        assert self.proc.stdin
        if slot != self.slot:
            self.call(ef.SELECT, slot, slot=self.slot)
            self.slot = slot
        self.proc.stdin.write(struct.pack(f"<ii{len(data)}i", cmd, len(data), *data))
        self.proc.stdin.flush()
        st, n = struct.unpack("<ii", self._read_exact(8))
        body = self._read_exact(4 * n) if n > 0 else b""
        if st != 0:
            raise RuntimeError(f"cmd={ef.CMD_NAMES.get(cmd, cmd)} slot={slot} failed status={st}")
        if raw:
            return body
        return list(struct.unpack(f"<{n}i", body)) if n else []

    def config(self, slot: int, cfg: dict):
        self.call(ef.CONFIG, *_words(json.dumps(cfg)), slot=slot)

    def sync(self, slot: int, tokens: list[int]):
        self.call(ef.SYNC, *tokens, slot=slot)

    def peek(self, slot: int) -> int:
        return self.call(ef.PEEK, slot=slot)[0]

    def logits_sha(self, slot: int) -> str:
        raw = self.call(ef.LOGITS, slot=slot, raw=True)
        return hashlib.sha256(raw).hexdigest()[:16]

    def save_drop(self, slot: int) -> int:
        sid = self.call(ef.SAVE, slot=slot)[0]
        self.call(ef.DROP, sid, slot=slot)
        return sid

    def step(self, slot: int, max_tokens: int) -> tuple[int, list[int]]:
        r = self.call(ef.STEP, max_tokens, slot=slot)
        stop, n = r[0], r[1]
        return stop, r[2 : 2 + n]

    def eval_tok(self, slot: int, tok: int):
        self.call(ef.EVAL, tok, slot=slot)

    def reset(self, slot: int):
        self.call(ef.RESET, slot=slot)


def run_suite(cmd: list[str], env: dict[str, str], prompt_a: list[int], prompt_b: list[int], prompt_de: list[int]):
    c = RawClient(cmd, env)
    out: dict[str, dict] = {}
    try:
        info = c.call(ef.INFO, slot=0)
        assert info[0] > 0, f"bad INFO: {info}"

        # Test 1a: Bug #1 repro — abort mid-request after deferred cycle, then SYNC extending the slot
        # (lcp == tokens_.size(), e.g. loop-brake / voice barge-in / multi-turn continuation -> Feed() without ResetImpl),
        # followed by PEEK + LOGITS + SAVE + STEP.
        try:
            c.reset(0)
            c.config(0, {})
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1, f"unexpected stop0={stop0} toks0={toks0}"
            # Continuation on same slot (calls Feed without ResetImpl):
            c.config(0, {})
            c.sync(0, prompt_a + toks0 + prompt_b[:8])
            p1 = c.peek(0)
            lg1 = c.logits_sha(0)
            c.save_drop(0)
            _, toks1 = c.step(0, 32)
            out["T1a_abort_sync_peek_save_step"] = {"ok": True, "peek": p1, "logits": lg1, "toks": toks1}
        except Exception as e:
            out["T1a_abort_sync_peek_save_step"] = {"ok": False, "err": str(e)}

        # Test 1b: Bug #1 repro — same continuation SYNC (Feed without ResetImpl), then direct STEP (no PEEK first)
        try:
            c.reset(0)
            c.config(0, {})
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1
            c.config(0, {})
            c.sync(0, prompt_a + toks0 + prompt_b[:8])
            _, toks1 = c.step(0, 32)
            out["T1b_abort_sync_direct_step"] = {"ok": True, "toks": toks1}
        except Exception as e:
            out["T1b_abort_sync_direct_step"] = {"ok": False, "err": str(e)}

        # Test 2a: Bug #2 repro — deferred cycle on slot 0, then slot 1 prefill+step, then slot 0 PEEK/LOGITS/SAVE/STEP(1)/STEP
        try:
            c.reset(0)
            c.reset(1)
            c.config(0, {})
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1
            # Slot 1 overwrites shared logits buffer via prefill + decode
            c.config(1, {})
            c.sync(1, prompt_b)
            c.step(1, 16)
            # Slot 0 now needs real logits / PEEK / SAVE / STEP(1) / STEP(32)
            p2 = c.peek(0)
            lg2 = c.logits_sha(0)
            c.save_drop(0)
            _, s1 = c.step(0, 1)
            _, s2 = c.step(0, 32)
            out["T2a_multislot_peek_save_step1"] = {
                "ok": True, "toks0": toks0, "peek": p2, "logits": lg2, "step1": s1, "step2": s2
            }
        except Exception as e:
            out["T2a_multislot_peek_save_step1"] = {"ok": False, "err": str(e)}

        # Test 2b: Bug #2 repro — deferred cycle on slot 0, slot 1 prefill, then slot 0 direct STEP(1) with fresh sampler (logprobs/budget edge)
        try:
            c.reset(0)
            c.reset(1)
            c.config(0, {})
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1
            c.config(1, {})
            c.sync(1, prompt_b)
            c.step(1, 16)
            # Direct STEP(1) on slot 0 after cross-slot overwrite, plus SAVE
            _, s1 = c.step(0, 1)
            p2b = c.peek(0)
            c.save_drop(0)
            out["T2b_multislot_direct_step1"] = {"ok": True, "toks0": toks0, "step1": s1, "peek": p2b}
        except Exception as e:
            out["T2b_multislot_direct_step1"] = {"ok": False, "err": str(e)}

        # Test 3: Exact-prefix-hit SYNC after deferred cycle + cross-slot overwrite
        try:
            c.reset(0)
            c.reset(1)
            c.config(0, {})
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1
            c.config(1, {})
            c.sync(1, prompt_b)
            c.step(1, 8)
            # Re-SYNC slot 0 with exact current tokens (0 tokens fed by Feed!)
            c.config(0, {})
            c.sync(0, prompt_a + toks0)
            p3 = c.peek(0)
            lg3 = c.logits_sha(0)
            _, toks3 = c.step(0, 16)
            out["T3_exact_prefix_sync_after_multislot"] = {
                "ok": True, "peek": p3, "logits": lg3, "toks": toks3
            }
        except Exception as e:
            out["T3_exact_prefix_sync_after_multislot"] = {"ok": False, "err": str(e)}

        # Test 4: Seeded sampled (T=0.6) deferred cycle + cross-slot overwrite + PEEK/LOGITS/STEP(1)/EVAL/STEP
        try:
            c.reset(0)
            c.reset(1)
            scfg = {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "seed": 42}
            c.config(0, scfg)
            c.sync(0, prompt_a)
            stop0, toks0 = c.step(0, 32)
            assert stop0 == 0 and len(toks0) >= 1
            c.config(1, {})
            c.sync(1, prompt_b)
            c.step(1, 16)
            p4 = c.peek(0)
            lg4 = c.logits_sha(0)
            _, s1 = c.step(0, 1)
            c.eval_tok(0, p4)
            p4_after_eval = c.peek(0)
            lg4_after_eval = c.logits_sha(0)
            _, s2 = c.step(0, 16)
            out["T4_sampled_multislot_eval"] = {
                "ok": True,
                "toks0": toks0,
                "peek": p4,
                "logits": lg4,
                "step1": s1,
                "peek_after_eval": p4_after_eval,
                "logits_after_eval": lg4_after_eval,
                "step2": s2,
            }
        except Exception as e:
            out["T4_sampled_multislot_eval"] = {"ok": False, "err": str(e)}

        # Test 5: 128-token greedy bit-identity on EN and DE
        try:
            gen = {}
            for name, pr in [("en", prompt_a), ("de", prompt_de)]:
                c.reset(0)
                c.config(0, {})
                c.sync(0, pr)
                toks: list[int] = []
                while len(toks) < 128:
                    stop, batch = c.step(0, 128 - len(toks))
                    toks.extend(batch)
                    if stop or not batch:
                        break
                gen[name] = toks[:128]
            out["T5_greedy_128_en_de"] = {"ok": True, "en": gen["en"], "de": gen["de"]}
        except Exception as e:
            out["T5_greedy_128_en_de"] = {"ok": False, "err": str(e)}
    finally:
        stderr = c.close()
    return out, stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run-sh", default=str(HERE.parent.parent / "editions/qwen4-35b-a3b-gfx1151/run-q4-35b.sh"))
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    ap.add_argument("--mtp", default=os.path.expanduser("~/models/Qwen4-35B-A3B-UD-Q4_K_XL/mtp-Qwen4-35B-A3B-Q8_0.gguf"))
    ap.add_argument("--dflash", default=os.path.expanduser("~/models/Qwen4-35B-A3B-UD-Q4_K_XL/dflash-Qwen4-35B-A3B-Q8_0.gguf"))
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--expect-fail", action="store_true", help="Exit 0 when T1 & T2 fail (proves repro before fix)")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    prompt_a = tok.encode("<|im_start|>user\nExplain in clear terms how a refrigerator works.<|im_end|>\n<|im_start|>assistant\n<think>\n").ids
    prompt_b = tok.encode("<|im_start|>user\nWrite a short haiku about autumn rain.<|im_end|>\n<|im_start|>assistant\n<think>\n").ids
    prompt_de = tok.encode("<|im_start|>user\nErkläre in einfachen Worten, wie ein Kühlschrank funktioniert.<|im_end|>\n<|im_start|>assistant\n<think>\n").ids

    cmd = [
        args.run_sh, args.bin,
        "--model", args.model,
        "--context", "4096",
        "--sessions", "2",
        "--mtp", args.mtp,
    ]
    if args.dflash:
        cmd += ["--dflash", args.dflash]

    base_env = os.environ.copy()
    base_env.update({
        "TOBU_DOCKER_LABEL": "tobu=test-defer-logits",
        "TOBU_Q4_DOCKER_LABEL": "tobu=test-defer-logits",
        "TOBU_FNX_PLE_GPU": "1",
        "TOBU_FNX_CACHE": "0",
        "TOBU_FNX_SUFFIX": "1",
        "TOBU_FNX_DFLASH_MODE": "auto",
        "TOBU_FNX_DFLASH_SAMPLED": "1",
        "TOBU_FNX_HIP_FATAL": "1",
    })

    print(f"=== Running reference (TOBU_FNX_DEFER_LOGITS=0) on {args.bin} ===", flush=True)
    env0 = {**base_env, "TOBU_FNX_DEFER_LOGITS": "0"}
    ref, err0 = run_suite(cmd, env0, prompt_a, prompt_b, prompt_de)
    for k, v in ref.items():
        print(f"  REF {k:36s}: ok={v['ok']}" + ("" if v["ok"] else f" err={v['err']}"), flush=True)

    print(f"\n=== Running under test (TOBU_FNX_DEFER_LOGITS=1) on {args.bin} ===", flush=True)
    env1 = {**base_env, "TOBU_FNX_DEFER_LOGITS": "1", "TOBU_FNX_DEFER_LOGITS_TRACE": "1"}
    got, err1 = run_suite(cmd, env1, prompt_a, prompt_b, prompt_de)
    defer_hits = err1.count("tobu-fnx: defer_logits=1")
    mat_hits = err1.count("tobu-fnx: materialize_logits=1")
    failures = []
    for k, v in got.items():
        match = v["ok"] and ref[k]["ok"] and (v == ref[k])
        status = "PASS (bit-exact)" if match else ("FAIL (error)" if not v["ok"] else "FAIL (mismatch vs DEFER=0)")
        detail = "" if match else (f" -> {v.get('err', 'output differs')}" )
        print(f"  TST {k:36s}: {status}{detail}", flush=True)
        if not match:
            failures.append((k, status, detail))

    print(f"\n--- Deferral trace counts (TOBU_FNX_DEFER_LOGITS_TRACE=1): defer_logits={defer_hits}, materialize_logits={mat_hits} ---", flush=True)
    print("\n--- Engine stderr (DEFER_LOGITS=1) ---", flush=True)
    print(err1.rstrip(), flush=True)

    if args.expect_fail:
        failed_names = {f[0] for f in failures}
        if ("T1a_abort_sync_peek_save_step" in failed_names and
                "T1b_abort_sync_direct_step" in failed_names and
                "T2a_multislot_peek_save_step1" in failed_names):
            print("\nREPRO CONFIRMED: Bug #1 (T1a, T1b) and Bug #2 (T2a) reproduced on unfixed binary!")
            sys.exit(0)
        print(f"\nREPRO FAILED TO TRIGGER AS EXPECTED: failed={failed_names}")
        sys.exit(1)

    if failures:
        sys.exit(1)
    if defer_hits < 6 or mat_hits < 4:
        print(f"\nFAIL: deferral trace too low (defer_hits={defer_hits}, mat_hits={mat_hits}; expected >=6 and >=4)")
        sys.exit(1)
    print(f"\nALL {len(got)}/{len(got)} DEFERRED-LOGITS TESTS PASSED (100% BIT-EXACT VS DEFER_LOGITS=0; defer={defer_hits}, materialize={mat_hits})!")


if __name__ == "__main__":
    main()
