"""Thinking-loop brake (12.12.2026): detect a model that keeps repeating itself inside the reasoning block.

Observed with Qwen4-35B-A3B (greedy, opencode Coach): after settling on a one-line answer the model repeats
"Done. Outputting now. Alles klar. Das klingt nach einem großen Projekt." dozens of times until the thinking budget
(12288 tokens) runs out, i.e. minutes of latency for a one-line reply. The server-side periodicity check
(server.repeating) does not catch it: the loop is not exactly periodic in tokens (small variations between rounds).

LoopBrake gets the decoded reasoning text incrementally (feed) and fires once when
  - line: the same normalized sentence or line (>= min_len chars, prose: at least 3 words) has occurred
    >= line_repeats times, or
  - window: the last `window` normalized chars occur >= window_repeats times (non-overlapping) in the reasoning so far.
Fenced code (``` ... ```) is ignored (drafting the same code twice in thinking is legitimate).
The server then stops reasoning, appends the closing tag itself and lets the model write the answer (server.py).

Config (env, read per Backend): TOBU_LOOP_BRAKE=1 enables it (default off), TOBU_LOOP_BRAKE_MIN_LEN (20),
TOBU_LOOP_BRAKE_LINE_REPEATS (3), TOBU_LOOP_BRAKE_WINDOW (200), TOBU_LOOP_BRAKE_WINDOW_REPEATS (3),
TOBU_LOOP_BRAKE_MIN_CHARS (0: reasoning chars before the brake may fire).
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass

_WS = re.compile(r"\s+")
_EDGE = re.compile(r"^[\s\"'“”„‚‘’«»`*>#\-–—•·:]+|[\s\"'“”„‚‘’«»`*]+$")
_SENT = re.compile(r"(?<=[.!?…])\s+|\n+")
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass
class Config:
    enabled: bool = False
    min_len: int = 20
    line_repeats: int = 3
    window: int = 200
    window_repeats: int = 3
    min_chars: int = 0

    @classmethod
    def from_env(cls, env=None) -> "Config":
        e = os.environ if env is None else env

        def i(k, d):
            try:
                return int(e.get(k, "") or d)
            except ValueError:
                return d
        return cls(enabled=(e.get("TOBU_LOOP_BRAKE", "0") or "0").strip().lower() in ("1", "on", "true", "yes"),
                   min_len=i("TOBU_LOOP_BRAKE_MIN_LEN", 20), line_repeats=i("TOBU_LOOP_BRAKE_LINE_REPEATS", 3),
                   window=i("TOBU_LOOP_BRAKE_WINDOW", 200), window_repeats=i("TOBU_LOOP_BRAKE_WINDOW_REPEATS", 3),
                   min_chars=i("TOBU_LOOP_BRAKE_MIN_CHARS", 0))


def norm(s: str) -> str:
    """Normalize a sentence/line: strip quotes, bullets and markup at the edges, collapse whitespace, lowercase."""
    return _WS.sub(" ", _EDGE.sub("", s)).strip().lower()


class LoopBrake:
    MAX_TEXT = 65536            # normalized reasoning kept for the window check

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pending = ""       # raw text of the current, not yet complete line
        self.in_code = False
        self.seen: Counter = Counter()
        self.flat = ""          # lowercased, whitespace-collapsed reasoning outside code fences, for the window check
        self.n_chars = 0
        self.last_check = 0
        self.fired: str | None = None   # "line" | "window" once triggered
        self.what = ""          # the repeated unit (for the log)

    def feed(self, text: str) -> bool:
        """Add reasoning text; True exactly once, when the brake fires."""
        if self.fired or not text:
            return False
        self.n_chars += len(text)
        self.pending += text
        if not self.in_code:                   # window check sees all prose, also without line/sentence ends
            piece = _WS.sub(" ", text.lower())
            if self.flat.endswith(" ") and piece.startswith(" "):
                piece = piece[1:]
            self.flat = (self.flat + piece)[-self.MAX_TEXT:]
        if "\n" not in self.pending and not re.search(r"[.!?…]\s", self.pending):
            return self._window()
        # complete lines; the last element is the unfinished rest
        lines = self.pending.split("\n")
        self.pending = lines.pop()
        # complete sentences in the unfinished rest are handled too (one long line of repeated sentences)
        rest_parts = _SENT.split(self.pending)
        if len(rest_parts) > 1:
            lines += rest_parts[:-1]
            self.pending = rest_parts[-1]
        for ln in lines:
            if ln.lstrip().startswith("```"):
                self.in_code = not self.in_code
                continue
            if self.in_code:
                continue
            for part in _SENT.split(ln):
                if self._unit(part):
                    return True
        return self._window()

    def _unit(self, part: str) -> bool:
        u = norm(part)
        if len(u) < self.cfg.min_len or len(_WORD.findall(u)) < 3:
            return False
        self.seen[u] += 1
        if self.seen[u] >= self.cfg.line_repeats and self.n_chars >= self.cfg.min_chars:
            self.fired, self.what = "line", u[:120]
            return True
        return False

    def _window(self) -> bool:
        w = self.cfg.window
        if w <= 0 or len(self.flat) < w * self.cfg.window_repeats or self.n_chars < self.cfg.min_chars:
            return False
        if len(self.flat) - self.last_check < 32:          # check roughly every 32 new chars
            return False
        self.last_check = len(self.flat)
        tail = self.flat[-w:]
        if self.flat.count(tail) >= self.cfg.window_repeats:
            self.fired, self.what = "window", tail[:120]
            return True
        return False
