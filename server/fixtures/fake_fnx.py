"""Attrappe von tobu-fnx für Tests ohne GPU (test_fnx_adapter.py): spricht das Rahmenprotokoll aus
editions/qwen38-flash-next-gfx1151/engine/tobu/tobu_fnx.cpp mit einem deterministischen Spielzeug-Modell.

    python fake_fnx.py [--vocab 1000] [--context 4096]          (stdin/stdout: Rahmen, little endian int32)

Modell: nächstes Token = toy_next(vorletztes, letztes) (fehlende Tokens zählen als 0); EOS = vocab - 1.
STEP wie die echte Engine greedy und selbst entwerfend (MTP): eine Runde schreibt 1 + (Position % 4) Tokens fest
(höchstens max_tokens), hält beim EOS an (stop = 1, EOS steht in den Tokens). LOGITS: Zeile mit dem Maximum genau
beim Greedy-Token. Zusätzlich nur für Tests: 99 HIST -> alle Tokens im Zustand (Prompt + festgeschriebene/eingespeiste).
SAVE fehlt (Status -1); SYNCCP/LOAD/DROP: Snapshot = Kopie des Verlaufs bis zur Grenze. Slots: --sessions N, 14 SELECT k, 15 STEPB (eine Runde je Slot wie STEP, gebündelt);
nur für Tests 98 BATCHES -> [größtes Bündel, Anzahl STEPB]. --delay-ms d: jede Runde dauert d ms (GPU-Zeit), damit
parallele Slots sich überlappen. --session-contexts c0,c1,... (TOB-70): Kontext je Session (0 = --context); SYNC/
SYNCCP/LOAD über den Kontext des Slots -> Status -2; nur für Tests 97 CTX -> Kontext je Session.
"""

from __future__ import annotations

import json
import struct
import sys
import time

import numpy as np

INFO, RESET, SYNC, STEP, EVAL, LOGITS, SAVE, LOAD, DROP = range(9)
HIST = 99
BATCHES = 98
SELECT, STEPB = 14, 15


def toy_next(a: int, b: int, vocab: int) -> int:
    """Greedy-Nachfolger von (a, b); dieselbe Regel rechnet der Test unabhängig nach."""
    if (3 * a + b) % 41 == 0:
        return vocab - 1                       # EOS, etwa jede 41. Stelle
    return (7 * a + 13 * b + 5) % (vocab - 1)  # gewöhnliches Token (nie EOS)


def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    vocab = int(args.get("--vocab", 1000))
    ctx = int(args.get("--context", 4096))
    eos = vocab - 1
    delay = float(args.get("--delay-ms", 0)) / 1000
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    hists: list[list[int]] = [[] for _ in range(int(args.get("--sessions", 1)))]
    sc = [int(x or 0) for x in args.get("--session-contexts", "").split(",") if args.get("--session-contexts")]
    if len(sc) > len(hists) or any(c > ctx for c in sc):
        sys.exit(2)
    ctxs = [(sc[k] if k < len(sc) and sc[k] else ctx) for k in range(len(hists))]
    cur = 0
    hist = hists[0]
    big, nb = 0, 0
    snaps: dict[int, list[int]] = {}
    corpus: dict[int, int] = {}
    stats = {"cycles": 0}

    def nxt(h=None) -> int:
        a, b = ([0, 0] + (hist if h is None else h))[-2:]
        return toy_next(a, b, vocab)

    def round_(h: list[int], max_tokens: int) -> list[int]:
        k = min(max(1, max_tokens), 1 + len(h) % 4)
        toks, stop = [], 0
        for _ in range(k):
            t = nxt(h)
            h.append(t)
            toks.append(t)
            if t == eos:
                stop = 1
                break
        return [stop, len(toks), *toks, 1, k - 1, len(toks) - 1]

    def read(n: int) -> bytes | None:
        buf = b""
        while len(buf) < n:
            b = inp.read(n - len(buf))
            if not b:
                return None
            buf += b
        return buf

    def reply(status: int, data=(), raw: bytes | None = None):
        if raw is not None:
            out.write(struct.pack("<ii", status, len(raw) // 4) + raw)
        else:
            out.write(struct.pack(f"<ii{len(data)}i", status, len(data), *data))
        out.flush()

    while True:
        h = read(8)
        if h is None:
            return
        cmd, n = struct.unpack("<ii", h)
        data = list(struct.unpack(f"<{n}i", read(4 * n))) if n > 0 else []
        if cmd == INFO:                        # + Zustands-Kennung (16 Bytes, fest) + Capabilities (scoped drop, persist seq, effective_config)
            reply(0, [vocab, ctx, 1, eos, len(hist), 0x01020304, 0x05060708, 0x090a0b0c, 0x0d0e0f10, 11])
        elif cmd == RESET:
            hist.clear()
            reply(0)
        elif cmd == 10:                        # CONFIG (Grammatik/Budget/Sampling): die Attrappe rechnet nur greedy
            raw = struct.pack(f"<{len(data) - 1}i", *data[1:])[:data[0]] if data else b""
            # Testfall: ein Schema mit "x-reject" lehnt die Attrappe ab wie Gufos JsonConstraint (Status -3)
            reply(-3 if b'"x-reject"' in raw else 0)
        elif cmd == 11:                        # PEEK: nächstes Token ohne Einspeisen
            reply(0, [nxt()])
        elif cmd in (SYNC, 9) and len(data) - (1 + 2 * data[0] if cmd == 9 else 0) > ctxs[cur]:
            reply(-2)                          # Prompt passt nicht in den Kontext des Slots
        elif cmd == 97:
            reply(0, ctxs)
        elif cmd == SYNC:
            hist[:] = data
            reply(0, [len(hist), 0])
        elif cmd == STEP:
            stats["cycles"] += 1
            time.sleep(delay)
            reply(0, round_(hist, data[0]) + [0])
        elif cmd == 9:                         # SYNCCP nb, b[nb], slot[nb], ids...
            ncp = data[0]
            bounds, sids, ids = data[1:1 + ncp], data[1 + ncp:1 + 2 * ncp], data[1 + 2 * ncp:]
            hist[:] = ids
            for b_, k_ in zip(bounds, sids):
                snaps[k_] = list(ids[:b_])
            reply(0, [len(hist), 0] + [1] * ncp)
        elif cmd == LOAD:
            if data[0] not in snaps or len(snaps[data[0]]) > ctxs[cur]:
                reply(-1)
                continue
            hist[:] = snaps[data[0]]
            reply(0, [len(hist)])
        elif cmd == DROP:
            snaps.pop(data[0], None)
            reply(0)
        elif cmd in (22, 23):                  # PERSIST slot, len, path / LOADFILE len, path (Attrappe: JSON der Ids)
            w = data[1:] if cmd == 22 else data
            path = struct.pack(f"<{len(w) - 1}i", *w[1:])[:w[0]].decode()
            if cmd == 22:
                if data[0] not in snaps:
                    reply(-1)
                    continue
                with open(path, "w") as f:
                    json.dump(snaps[data[0]], f)
                reply(0, [1])
            else:
                try:
                    with open(path) as f:
                        hist[:] = json.load(f)
                except (OSError, ValueError):
                    reply(-2)
                    continue
                reply(0, [len(hist)])
        elif cmd == 24:                        # PERSIST_WAIT
            reply(0, [0])
        elif cmd == SELECT:
            if not 0 <= data[0] < len(hists):
                reply(-1)
                continue
            cur = data[0]
            hist = hists[cur]
            reply(0, [len(hist)])
        elif cmd == STEPB:
            k = data[0]
            slots = data[1::2]
            if not 1 <= k <= 8 or len(data) != 1 + 2 * k or len(set(slots)) != k or \
                    any(not 0 <= x < len(hists) for x in slots):
                reply(-1)
                continue
            time.sleep(delay)              # eine Runde für alle (wie die GPU)
            big, nb = max(big, k), nb + 1
            r = []
            for i in range(k):
                r += [0] + round_(hists[data[1 + 2 * i]], data[2 + 2 * i])
            reply(0, r + [0])
        elif cmd == 16:                        # USAGE reset: synthetische Zähler (2 Schichten × 4 Experten)
            reply(0, [2, 4] + list(range(24)))
        elif cmd == BATCHES:
            reply(0, [big, nb])
        elif cmd == EVAL:
            hist.append(data[0])
            reply(0, [len(hist)])
        elif cmd == LOGITS:
            row = ((np.arange(vocab) * 37 + len(hist)) % 101).astype(np.float32) / 100.0  # Rauschen < 1
            row[nxt()] = 5.0
            reply(0, raw=row.astype("<f4").tobytes())
        elif cmd == HIST:
            reply(0, hist)
        elif cmd == 12:                        # CORPUS_SET id, tokens... (Attrappe: nur zählen)
            corpus[data[0]] = len(data) - 1
            reply(0, [len(corpus), sum(corpus.values())])
        elif cmd == 13:                        # CORPUS_DROP: (-2, scope) | (-1) | (did >= 0)
            if len(data) == 2 and data[0] == -2:
                scope = data[1]
                if scope < 0 or scope >= (1 << 14):
                    reply(-1)
                    continue
                lo = 2_000_000 + scope * 65536
                hi = lo + 65536
                for k in [k for k in list(corpus) if lo <= k < hi]:
                    corpus.pop(k, None)
            elif len(data) == 1 and data[0] == -1:
                corpus.clear()
            elif len(data) == 1 and data[0] >= 0:
                corpus.pop(data[0], None)
            else:
                reply(-1)
                continue
            reply(0, [len(corpus), sum(corpus.values())])
        elif cmd == 25:                        # STATS: 13 Zähler (lo, hi); Attrappe: Runden = Anzahl STEP/STEPB
            v = [stats["cycles"], stats["cycles"] * 2, stats["cycles"], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            reply(0, [x for t in v for x in (t & 0xffffffff, t >> 32)])
        elif cmd == 27:                        # EFFECTIVE_CONFIG: aufgelöste Laufzeit-Konfiguration als UTF-8-JSON
            cfg_b = json.dumps({
                "model": {"vocab_size": vocab, "max_context": ctx, "has_mtp": True,
                          "vision_lazy": True, "sidecar_cache_dropped": True},
                "draft_vocab": {"enabled": True, "prefix": 49152, "specials": 16, "extra_rows": 1024},
                "ple": {"gpu_resident": True, "reason": "gpu_resident"},
                "dflash": {"loaded": True, "mode": "auto", "weight_format": "Q4_K",
                           "adaptive_width": True, "pass_carry": True, "plain_backoff": True},
            }).encode("utf-8")
            cfg_b += b" " * (-len(cfg_b) % 4)
            reply(0, raw=cfg_b)
        else:
            reply(-1)


if __name__ == "__main__":
    main()
