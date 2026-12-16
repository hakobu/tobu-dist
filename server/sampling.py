"""Sampling für den tobu-Server (LIEFERUNG-28, Nachtrag 06:56).

Empfohlene Werte der Modellkarte (Qwen3.8 / Bonsai 2) als Standard je Modus, vom Client überschreibbar:
  Denken an:  temperature 1.0, top_p 0.95, top_k 20, min_p 0.05, presence_penalty 0.0, repetition_penalty 1.0
  Denken aus: temperature 0.7, top_p 0.80, top_k 20, min_p 0.0,  presence_penalty 1.5, repetition_penalty 1.0
temperature = 0 -> greedy (Messungen, Bitgleichheit). Bis L38 schaltete der Server bei temperature > 0 die Spekulation
ab. L38 (Punkt 6a/b): Entwürfe, die vor der Prüfung feststehen (kaizen/Lookup, tobu-link, Grammatik-Sprung, MTP-Argmax),
bleiben an: je Position wird aus der vollen Verteilung p (nach allen Transformationen unten) gezogen; stimmt das
gezogene Token mit dem Entwurf überein, ist es angenommen und es geht mit der nächsten Position weiter, sonst ist das
gezogene Token die Ausgabe und der Rest des Entwurfs fällt weg. Das ist Speculative Sampling mit q = Punktmaß auf dem
Entwurf (annehmen mit p(d), sonst aus p ohne d renormiert) und damit exakt in der Verteilung (gleicher Seed ergibt
nicht dieselbe Ausgabe wie ohne Entwürfe, gefordert ist die gleiche Verteilung). Erlaubt die Formatgrammatik genau ein
Token, ist p ein Punktmaß: dann wird gar nicht gezogen (6a).

Reihenfolge wie vLLM: repetition_penalty (Prompt + Ausgabe) -> presence/frequency_penalty (nur Ausgabe) ->
Temperatur -> top_k -> top_p -> min_p -> Ziehen (numpy, seed optional). Logits kommen als fp32-Zeilen der Engine
(numpy oder torch auf der GPU). Strafen und Temperatur in fp64 (GPU und CPU rechnen dieselben IEEE-Operationen),
top_k mit fester Reihenfolge bei Gleichstand (kleinere Token-ID zuerst), danach Softmax/top_p/min_p/Ziehen auf der CPU.
Ohne und mit Entwürfen läuft dieselbe Rechnung, nur über eine bzw. mehrere Zeilen.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

DEFAULTS = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05, "presence_penalty": 0.0,
           "repetition_penalty": 1.0},
    False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "repetition_penalty": 1.0},
}
# Qwen4-35B-A3B model card (min_p=0.0 in both thinking and non-thinking modes).
DEFAULTS_QWEN4 = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
           "repetition_penalty": 1.0},
    False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "repetition_penalty": 1.0},
}
KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed")


def resolve(body: dict, thinking: bool) -> dict | None:
    """Parameter der Anfrage über die Standardwerte des Modus legen -> dict, oder None für greedy."""
    p = dict(DEFAULTS[bool(thinking)])
    for k in KEYS:
        if body.get(k) is not None:
            p[k] = body[k]
    if float(p["temperature"]) <= 0.0:
        return None
    return p


PENALTY_KEYS = ("presence_penalty", "frequency_penalty", "repetition_penalty")


def greedy_penalties(body: dict) -> dict | None:
    """Strafen bei greedy (temperature 0): nur ausdrücklich angegebene Werte ungleich neutral, sonst None.
    Standard bleibt exact = argmax ohne Strafe (Code/Agenten: 0); Qwen empfiehlt presence_penalty 1,5 gegen
    Schleifen bei Denken aus. Bedeutung in flashnext (Gufo-Sampler): presence = einmal je Token, das in DIESER
    Antwort schon vorkam (ganze Antwort, kein Fenster); llama.cpp straft dagegen nur im Fenster der letzten
    repeat_last_n (64) Tokens. Ohne Sampling-Unterstützung der Engine landet der Wert in tobu.ignored."""
    if resolve(body, False) is not None and resolve(body, True) is not None:
        return None                       # es wird gesampelt: Strafen laufen dort mit
    out = {}
    for k in PENALTY_KEYS:
        v = body.get(k)
        if v is not None and float(v) != (1.0 if k == "repetition_penalty" else 0.0):
            out[k] = float(v)
    return out or None


class Sampler:
    def __init__(self, p: dict, prompt_ids: list[int]):
        self.p = p
        self.rng = np.random.default_rng(p.get("seed"))
        self.prompt = np.unique(np.asarray(prompt_ids, dtype=np.int64)) if prompt_ids else np.zeros(0, np.int64)
        self.out: Counter = Counter()
        self._pm = None                 # Prompt-Maske auf dem Gerät der Logits (Wiederholungsstrafe)
        self.n_masked = 0               # Ziehungen mit Maske (gezogenes Token passte nicht zur Formatgrammatik)

    # ------------------------------------------------------------------ eine Rechnung für alle Wege
    def _penal(self) -> bool:
        p = self.p
        return float(p.get("repetition_penalty") or 1.0) != 1.0 or bool(p.get("presence_penalty")) or \
            bool(p.get("frequency_penalty"))

    def _x_np(self, row, extra=()) -> np.ndarray:
        """Eine Zeile (numpy) -> fp64 nach Strafen und Temperatur; extra = Tokens, die zusätzlich als Ausgabe zählen."""
        p = self.p
        x = np.asarray(row, dtype=np.float64).reshape(-1).copy()
        out = self.out + Counter(extra) if extra else self.out
        rp = float(p.get("repetition_penalty") or 1.0)
        if rp != 1.0:
            ids = np.union1d(self.prompt, np.fromiter(out, np.int64)) if out else self.prompt
            v = x[ids]
            x[ids] = np.where(v > 0, v / rp, v * rp)
        pres, freq = float(p.get("presence_penalty") or 0.0), float(p.get("frequency_penalty") or 0.0)
        if out and (pres or freq):
            ids = np.fromiter(out.keys(), np.int64)
            cnt = np.fromiter(out.values(), np.float64)
            x[ids] -= pres + freq * cnt
        x /= float(p["temperature"])
        return x

    def _x_torch(self, rows, extra=()):
        """Zeilen [R, V] (torch) -> fp64 [R, V] nach Strafen und Temperatur; Zeile i zählt extra[:i] als Ausgabe."""
        import torch

        p = self.p
        x = rows.to(torch.float64)
        R, V = x.shape
        if self._penal():
            dev = x.device
            cnt = torch.zeros(R, V, dtype=torch.float64, device=dev)
            if self.out:
                ids = torch.tensor(list(self.out.keys()), dtype=torch.long, device=dev)
                cnt[:, ids] = torch.tensor(list(self.out.values()), dtype=torch.float64, device=dev)
            add = [(i, t) for i in range(1, R) for t in list(extra)[:i]]
            if add:
                ri = torch.tensor([a for a, _ in add], dtype=torch.long, device=dev)
                ti = torch.tensor([b for _, b in add], dtype=torch.long, device=dev)
                cnt.index_put_((ri, ti), torch.ones(len(add), dtype=torch.float64, device=dev), accumulate=True)
            rp = float(p.get("repetition_penalty") or 1.0)
            if rp != 1.0:
                if self._pm is None or self._pm.device != dev or self._pm.numel() != V:
                    self._pm = torch.zeros(V, dtype=torch.bool, device=dev)
                    if self.prompt.size:
                        self._pm[torch.from_numpy(self.prompt).to(dev)] = True
                inset = self._pm.unsqueeze(0) | (cnt > 0)
                x = torch.where(inset, torch.where(x > 0, x / _dt(rp, dev), x * rp), x)
            pres, freq = float(p.get("presence_penalty") or 0.0), float(p.get("frequency_penalty") or 0.0)
            if pres or freq:
                x = x - torch.where(cnt > 0, pres + freq * cnt, torch.zeros((), dtype=torch.float64, device=dev))
        return x / _dt(float(p["temperature"]), x.device)

    def cands(self, rows, extra=()) -> list:
        """Kandidaten je Zeile: [(ids, z)] absteigend (Gleichstand: kleinere ID zuerst), höchstens top_k, z = Logit nach
        Strafen/Temperatur (fp64). rows: [R, V] (torch oder numpy) bzw. [V]."""
        k = int(self.p.get("top_k") or 0)
        if not hasattr(rows, "is_cuda"):                       # numpy (Test-Engines, MLX)
            rows = np.asarray(rows).reshape(-1, np.asarray(rows).shape[-1])
            return [_canon(self._x_np(rows[i], list(extra)[:i]), k) for i in range(rows.shape[0])]
        import torch

        rows = rows if rows.dim() == 2 else rows.unsqueeze(0)
        R, V = rows.shape
        fast = not self._penal() and 0 < k < V
        # ohne Strafen: top_k direkt auf den fp32-Logits (x / T ist streng monoton und hält verschiedene fp32-Werte
        # verschieden), die Division in fp64 dann auf dem Host – dieselben Werte wie der allgemeine Weg
        x = rows if fast else self._x_torch(rows, extra)
        if not 0 < k < V:                                      # ohne top_k: ganze Zeilen (selten, langsam)
            xs = x.cpu().numpy()
            return [_canon(xs[i], 0) for i in range(R)]
        kk = min(V, k + 32)
        val, idx = torch.topk(x, kk, dim=1)
        both = torch.cat([val.to(torch.float64), idx.to(torch.float64)], 1).cpu().numpy()   # eine Übertragung
        res = []
        for i in range(R):
            v, ix = both[i, :kk], both[i, kk:].astype(np.int64)
            if fast:
                v = v / float(self.p["temperature"])
            o = np.lexsort((ix, -v))
            v, ix = v[o], ix[o]
            if kk < V and v[k - 1] == v[-1]:                  # Gleichstand reicht über die geholten hinaus
                res.append(_canon(self._x_np(rows[i].cpu().numpy(), list(extra)[:i]) if fast
                                  else x[i].cpu().numpy(), k))
            else:
                res.append((ix[:k], v[:k]))
        return res

    def full(self, row):
        """Ganze Zeile nach Strafen/Temperatur (numpy fp64), für die Maske der Formatgrammatik."""
        if hasattr(row, "is_cuda"):
            return self._x_torch(row.reshape(1, -1))[0].cpu().numpy()
        return self._x_np(row)

    def dist(self, idx, z):
        """Kandidaten (absteigend) -> (ids, p) nach top_p und min_p."""
        p = self.p
        pr = np.exp(z - z[0])
        pr /= pr.sum()
        tp = float(p.get("top_p") or 1.0)
        if tp < 1.0:
            keep = int(np.searchsorted(np.cumsum(pr), tp) + 1)
            idx, pr = idx[:keep], pr[:keep]
        mp = float(p.get("min_p") or 0.0)
        if mp > 0.0:
            m = pr >= mp * pr[0]
            idx, pr = idx[m], pr[m]
        return idx, pr / pr.sum()

    def draw(self, idx, pr) -> int:
        return int(idx[self.rng.choice(len(idx), p=pr)])

    def _masked(self, row, allowed):
        """Kette nur über erlaubte Tokens (Formatgrammatik) -> (ids, p)."""
        self.n_masked += 1
        x = self.full(row)
        k = int(self.p.get("top_k") or 0)
        want = k if k > 0 else 1000
        rk = getattr(getattr(allowed, "__self__", None), "ranked", None)
        if rk is not None:
            sel = rk(x, want)
        else:
            sel = []
            for tk in np.lexsort((np.arange(x.size), -x)):
                if allowed(int(tk)):
                    sel.append(int(tk))
                    if len(sel) >= want:
                        break
        idx = np.asarray(sel, dtype=np.int64)
        return self.dist(idx, x[idx])

    def distribution(self, cand, row, allowed=None) -> dict:
        """Die Verteilung, aus der pick() zieht, ausgeschrieben: {Token: p} (6c braucht p(x) für min(1, p/q) und die
        Rest-Verteilung). Mit Formatgrammatik wie im Fork: p = Pu·[erlaubt] + Pu(nicht erlaubt)·P_maskiert."""
        idx, pr = self.dist(*cand)
        out = {int(t): float(x) for t, x in zip(idx, pr)}
        if allowed is None:
            return out
        bad = sum(x for t, x in out.items() if not allowed(t))
        out = {t: x for t, x in out.items() if allowed(t)}
        if bad > 0:
            i2, p2 = self._masked(row, allowed)
            for t, x in zip(i2.tolist(), p2.tolist()):
                out[int(t)] = out.get(int(t), 0.0) + bad * float(x)
        return out

    def pick(self, cand, row, allowed=None) -> int:
        """Ein Token aus der Verteilung (zählt es nicht). allowed(tok) -> bool (Formatgrammatik): wie im Fork erst ohne
        Maske ziehen; passt das Token nicht, die Kette (top_k/top_p/min_p) nur über erlaubte Tokens und neu ziehen."""
        t = self.draw(*self.dist(*cand))
        if allowed is None or allowed(t):
            return t
        self.n_masked += 1
        x = self.full(row)
        k = int(self.p.get("top_k") or 0)
        want = k if k > 0 else 1000                 # erlaubte Tokens in absteigender Folge (höchstens top_k bzw. 1000)
        rk = getattr(getattr(allowed, "__self__", None), "ranked", None)
        if rk is not None:                          # Formatgrammatik: Vorauswahl nach dem ersten Byte, dieselbe Folge
            sel = rk(x, want)
        else:
            sel = []
            for tk in np.lexsort((np.arange(x.size), -x)):
                if allowed(int(tk)):
                    sel.append(int(tk))
                    if len(sel) >= want:
                        break
        idx = np.asarray(sel, dtype=np.int64)
        return self.draw(*self.dist(idx, x[idx]))

    def __call__(self, logits, allowed=None) -> int:
        """Ohne Entwurf: ein Token aus einer Zeile ziehen und als Ausgabe zählen."""
        t = self.pick(self.cands(logits)[0], logits, allowed)
        self.out[t] += 1
        return t


def _dt(v: float, dev):
    """Teiler als Tensor auf dem Gerät: torch teilt auf CUDA durch einen Python-Skalar per Kehrwert-Multiplikation
    (a * (1/b)), numpy rundet a / b direkt – mit einem Tensor rechnen beide dieselbe IEEE-Division."""
    import torch

    return torch.tensor(v, dtype=torch.float64, device=dev)


def _canon(x: np.ndarray, k: int):
    """top_k einer Zeile mit fester Reihenfolge (Wert absteigend, bei Gleichstand kleinere ID zuerst)."""
    V = x.size
    if 0 < k < V:
        kk = min(V, k + 32)
        part = np.argpartition(-x, kk - 1)[:kk]
        o = np.lexsort((part, -x[part]))
        ix = part[o]
        if kk < V and x[ix[k - 1]] == x[ix[-1]]:
            ix = np.lexsort((np.arange(V), -x))
        ix = ix[:k]
    else:
        ix = np.lexsort((np.arange(V), -x))
    return ix.astype(np.int64), x[ix]


class SampledVerifier:
    """Hülle um den Verifier einer Engine: Ziehen statt Argmax.
    spec=False: ohne Entwurf, eine Position je Runde (bisher). Die Engine braucht logits() und resample(tok).
    spec=True (L38, Punkt 6a/b): Entwürfe wie bei greedy; die Engine braucht verify_rows(draft) -> Logits aller
    Prüfzeilen [T, V] und commit(m, tok) (m Entwurfs-Tokens + gezogenes Token übernehmen). Je Zeile wird aus der vollen
    Verteilung gezogen, solange das gezogene Token dem Entwurf gleicht (exakt, siehe Modulkopf)."""

    def __init__(self, v, sampler: Sampler, fmt=None, spec: bool = False, stop=frozenset(), q_mtp: bool = False):
        self.v, self.s, self.fmt = v, sampler, fmt
        self.n_q, self.n_q_acc = 0, 0     # 6c: Entwurfs-Tokens mit Verteilung q, davon angenommen
        rows = callable(getattr(v, "verify_rows", None))
        self.spec = bool(spec) and rows
        if self.spec and q_mtp and hasattr(v, "q_sampler"):   # 6c: MTP-Entwurf aus der Verteilung des Kopfs ziehen
            v.q_sampler = Sampler({k: x for k, x in sampler.p.items() if "penalty" not in k}, [])
            v.q_sampler.rng = sampler.rng
        self.dev = rows                 # Prüfen über verify_rows/commit, Logits als GPU-Zeilen (nur top_k zum Host)
        self.stop = set(stop) | (set(fmt.eog) if fmt is not None else set())
        self.n_forced = 0               # Positionen ohne Ziehen (Grammatik erlaubt genau ein Token, 6a)
        self.n_drawn = 0

    def __getattr__(self, k):           # self_draft, peek_self, last_head, t_catch ... der Engine
        if k in ("v", "s", "fmt", "spec", "stop", "dev", "n_q", "n_q_acc"):
            raise AttributeError(k)
        return getattr(self.v, k)

    @property
    def reuse(self):
        return getattr(self.v, "reuse", 0)

    @property
    def t_prefill(self):
        return getattr(self.v, "t_prefill", 0.0)

    def _one(self, get_cand, row) -> int:
        """Token für eine Position: Punktmaß der Grammatik ohne Ziehen, sonst ziehen (mit Grammatik wie der Fork)."""
        f = self.fmt
        if f is not None:
            t = f.single()
            if t is not None:
                self.n_forced += 1
                return t
        self.n_drawn += 1
        return self.s.pick(get_cand(), row, f.allowed if f is not None else None)

    def _take(self, t: int):
        self.s.out[t] += 1
        if self.fmt is not None:
            self.fmt.accept(t)

    def start(self, prompt_ids: list[int]) -> int:
        self.v.start(prompt_ids)
        row = self.v.logits(dev=True) if self.dev else self.v.logits()
        t = self._one(lambda: self.s.cands(row)[0], row)
        self._take(t)
        self.v.resample(t)
        return t

    def verify(self, draft: list[int]):
        if not self.spec and not self.dev:
            assert not draft, "Sampling ohne Entwurf"
            self.v.verify([])
            row = self.v.logits()
            t = self._one(lambda: self.s.cands(row)[0], row)
            self._take(t)
            self.v.resample(t)
            return 0, t
        if not self.spec:
            assert not draft, "Sampling ohne Entwurf"
        d = list(draft) if self.spec else []
        qs = None
        if d and getattr(self.v, "q_sampler", None) is not None and getattr(self.v, "used_self", False):
            ls = getattr(self.v, "last_self", None)              # Entwurf stammt aus dem Kopf: q je Position bekannt
            if ls and list(ls[0][: len(d)]) == d:
                qs = ls[1][: len(d)]
        if hasattr(self.v, "used_self"):
            self.v.used_self = False
        if d and self.fmt is not None:
            k = self.fmt.prefix(d)
            # 6c: das erste verbotene Token bleibt drin und wird geprüft (p = 0 -> verworfen, Rest-Verteilung); wer
            # dort ohne Prüfung aus p zöge, verschöbe die Verteilung
            d = d[: k + 1] if qs is not None else d[:k]
        cut = next((i + 1 for i, t in enumerate(d) if t in self.stop), None)
        if cut is not None:             # nach einem Stopp-Token nichts mehr prüfen
            d = d[:cut]
        rows = self.v.verify_rows(d)
        d = d[: rows.shape[0] - 1]
        cache, base = [], self.s.out.copy()

        def cand(i):
            if not cache:               # alle Zeilen auf einmal: Ausgabe bis vor die Runde, Zeile i zählt d[:i] dazu
                cur, self.s.out = self.s.out, base
                try:
                    cache.extend(self.s.cands(rows, d))
                finally:
                    self.s.out = cur
            return cache[i]

        if qs is not None:
            return self._verify_q(rows, d, qs[: len(d)], cand)
        m = 0
        while True:
            t = self._one(lambda: cand(m), rows[m])
            self._take(t)
            if m < len(d) and t == d[m]:
                m += 1
                if t in self.stop:      # Ende im Entwurf: das Folgetoken zählt nicht (wird abgeschnitten)
                    t = int(cand(m)[0][0])
                    break
                continue
            break
        self.v.commit(m, t)
        return m, t

    def _row_dist(self, i, rows, cand) -> dict:
        f = self.fmt
        if f is not None:
            t = f.single()
            if t is not None:
                self.n_forced += 1
                return {t: 1.0}
        self.n_drawn += 1
        return self.s.distribution(cand(i), rows[i], f.allowed if f is not None else None)

    def _verify_q(self, rows, d, qs, cand):
        """6c (Leviathan/Chen): Entwurf d_i aus q_i gezogen; annehmen mit min(1, p(d_i)/q_i(d_i)), sonst aus
        norm(max(0, p - q_i)) ziehen und abbrechen; alles angenommen -> Bonus-Token aus p. Exakt in der Verteilung."""
        rng = self.s.rng
        m = 0
        while True:
            p = self._row_dist(m, rows, cand)
            if m < len(d):
                x, q = d[m], qs[m]
                self.n_q += 1
                if rng.random() < min(1.0, p.get(x, 0.0) / q[x]):
                    self.n_q_acc += 1
                    self._take(x)
                    m += 1
                    if x in self.stop:
                        t = int(cand(m)[0][0])
                        break
                    continue
                res = {t: px - q.get(t, 0.0) for t, px in p.items() if px > q.get(t, 0.0)}
                tot = sum(res.values())
                src = res if tot > 0 else p
                tot = tot if tot > 0 else sum(p.values())
            else:
                src, tot = p, sum(p.values())
            toks = np.fromiter(src.keys(), np.int64)
            pr = np.fromiter(src.values(), np.float64) / tot
            o = np.argsort(toks)                                 # feste Reihenfolge für das Ziehen
            t = int(toks[o][rng.choice(len(toks), p=pr[o])])
            self._take(t)
            break
        self.v.commit(m, t)
        return m, t
