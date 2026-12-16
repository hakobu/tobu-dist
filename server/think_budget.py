"""Denk-Budget (TOB-32): Denken nach höchstens `budget` Tokens beenden.

Denkmodelle (Bonsai-2-27B / Qwen3.8-27B) denken ohne Grenze oft bis max_tokens und geben keine Antwort. Erreicht das
Denken das Budget, ohne selbst </think> (bzw. <tool_call>) zu schreiben, fügt der Server das Schluss-Stück laut
Vorlage des Modells selbst ein ("\\n</think>\\n\\n"; endet das Denken schon mit einem Zeilenumbruch, ohne den ersten)
und das Modell erzeugt danach die Antwort (max_tokens gilt weiter für die ganze Ausgabe).

Umsetzung als äußerste Hülle um den Verifier der Kette (Engine, FormatVerifier, SampledVerifier), Schnittstelle wie
kaizen.generate sie braucht (start/verify, Rest per __getattr__):
  - Entwürfe werden so gekürzt, dass das Denken nie über das Budget läuft (generate nimmt d.ids[:n_acc], die Hülle
    darf den Entwurf nur kürzen, nicht ersetzen); im Schluss-Stück bleibt nur der Teil des Entwurfs, der ihm gleicht.
  - Weicht das Folgetoken vom erzwungenen ab, wird es ersetzt: Engine per resample(tok) (wie beim Sampling bzw. der
    Grammatik), die Formatgrammatik wird auf den Stand vor der Runde gesetzt und nimmt den angenommenen Entwurf und das
    erzwungene Token neu an (json_schema: die Grammatik erlaubt im Denkblock freien Text und danach </think> + JSON;
    lazy Tool-Grammatik: ruht im Denken), der Sampler zählt das erzwungene statt des gezogenen Tokens.
Ohne Budget (0/None) wird die Hülle nicht gebaut: Ausgabe bitgleich wie bisher.

Reserve für die Antwort (TOB-33): ist das Budget so groß, dass nach dem Denken kein Platz mehr für die Antwort bleibt
(thinking_budget >= max_tokens), endete die Ausgabe trotzdem ohne Antwort. Wirksam ist daher
min(thinking_budget, max_tokens - Reserve) mit Reserve = max(--thinking-answer-reserve (Standard 1024),
25 % von max_tokens). Ist max_tokens kleiner als die Reserve, ist das wirksame Budget 0: kein Fehler, das Denken wird
sofort beendet (Ausgabe beginnt mit "\n</think>\n\n", wie die Vorlage einen leeren Denkblock schreibt).
"""

from __future__ import annotations

DEFAULT_ANSWER_RESERVE = 1024   # TOB-33: --thinking-answer-reserve
MIN_RESERVE_FRAC = 0.25         # TOB-33: Reserve mindestens 25 % von max_tokens


def answer_reserve(max_tokens: int, reserve: int = DEFAULT_ANSWER_RESERVE) -> int:
    """TOB-33: Tokens, die nach dem Denken für die Antwort frei bleiben: max(reserve, ceil(25 % von max_tokens))."""
    mt = max(0, int(max_tokens))
    return max(max(0, int(reserve)), -(-mt * 25 // 100))


def effective_budget(budget: int, max_tokens: int, reserve: int = DEFAULT_ANSWER_RESERVE) -> tuple[int, bool, int]:
    """TOB-33: (wirksames Budget, gekappt?, Reserve) = (min(budget, max_tokens - Reserve) >= 0, ...)."""
    r = answer_reserve(max_tokens, reserve)
    eff = max(0, min(int(budget), int(max_tokens) - r))
    return eff, eff < int(budget), r


class ThinkBudget:
    def __init__(self, v, budget: int, end_ids: set[int], close: list[int], close_nl: list[int], ends_nl,
                 fmt=None, sampler=None):
        """v: Verifier (äußerste Hülle bis hierher); budget: höchstens so viele Denk-Tokens (>= 0; 0 = Denken sofort
        beenden, TOB-33); end_ids: Tokens, die
        das Denken beenden (</think>, <tool_call>); close: Schluss-Stück ("\\n</think>\\n\\n"), close_nl: dasselbe ohne
        führenden Zeilenumbruch; ends_nl(tok) -> True, wenn das Token mit einem Zeilenumbruch endet; fmt: Format-
        grammatik der Kette (oder None); sampler: Sampler der Kette (Zählung out[tok], oder None)."""
        assert budget >= 0
        self.v, self.budget, self.end_ids = v, int(budget), set(end_ids)
        self.close, self.close_nl, self.ends_nl = list(close), list(close_nl), ends_nl
        self.fmt, self.sampler = fmt, sampler
        self.n = 0                      # Denk-Tokens bisher (ohne das beendende Token)
        self.thinking = True            # Prompt endet im Denkblock
        self.pending: list[int] = []    # noch zu erzwingende Tokens des Schluss-Stücks
        self.last = None                # letztes ausgegebenes Token
        self.hit = False                # Budget erreicht, Schluss-Stück eingefügt
        self.n_replaced = 0               # wirklich ersetzte Tokens (Rest kam vom Modell selbst bzw. als Entwurf)

    def __getattr__(self, k):
        if k in ("v", "fmt", "sampler", "pending"):
            raise AttributeError(k)
        return getattr(self.v, k)

    # --- Zustand der Grammatik (unveränderlich bis auf acc)
    def _snap(self):
        f = self.fmt
        return None if f is None else (f.state(), f.acc)

    def _restore(self, snap, toks: list[int]):
        f = self.fmt
        (f.active, f.buf, f.stacks, f.partial, f.reasoning), f.acc = snap
        for t in toks:
            f.accept(t)

    def _note(self, toks: list[int]):
        """Ausgegebene Tokens zählen; Budget erreicht -> Schluss-Stück vormerken."""
        for t in toks:
            self.last = t
            if self.pending:
                if t == self.pending[0]:
                    self.pending.pop(0)
                continue
            if not self.thinking:
                continue
            if t in self.end_ids:
                self.thinking = False
                continue
            self.n += 1
            if self.n >= self.budget:
                self.thinking, self.hit = False, True
                self.pending = list(self.close_nl if self.ends_nl(t) else self.close)

    def _replace(self, old: int, new: int, snap, acc: list[int]):
        self.v.resample(new)
        if self.fmt is not None:
            self._restore(snap, acc + [new])
        if self.sampler is not None:
            self.sampler.out[old] -= 1
            self.sampler.out[new] += 1
        self.n_replaced += 1

    def start(self, prompt_ids):
        if self.pending:
            raise AssertionError("pending before start")
        if self.budget > 0:             # vor dem ersten Token ist nichts vorgemerkt
            first = self.v.start(prompt_ids)
            self._note([first])
            return first
        # TOB-33: Budget 0 (max_tokens kleiner als die Reserve): Denken sofort beenden, schon das erste Token gehört
        # zum Schluss-Stück (voll mit "\n": der Prompt endet mit "<think>\n", die Vorlage schreibt leeres Denken so)
        self.thinking, self.hit = False, True
        want = list(self.close)
        snap = self._snap()
        first = self.v.start(prompt_ids)
        if first != want[0]:
            self._replace(first, want[0], snap, [])
            first = want[0]
        self.pending = want
        self._note([first])
        return first

    def verify(self, draft):
        draft = list(draft)
        if self.pending:                # Schluss-Stück: nur der passende Anfang des Entwurfs
            k = 0
            while k < len(draft) and k < len(self.pending) and draft[k] == self.pending[k]:
                k += 1
            draft = draft[:k]
        elif self.thinking:             # nie über das Budget denken (das Folgetoken zählt mit)
            draft = draft[: max(0, self.budget - self.n - 1)]
        want = list(self.pending)
        snap = self._snap() if want else None
        m, nxt = self.v.verify(draft)
        if want:
            acc = draft[:m]             # = want[:m]
            if m < len(want) and nxt != want[m]:
                self._replace(nxt, want[m], snap, acc)
                nxt = want[m]
        self._note(draft[:m] + [nxt])
        return m, nxt

    def info(self) -> dict:
        return {"thinking_budget": self.budget, "thinking_budget_hit": self.hit, "thinking_forced": self.n_replaced}
