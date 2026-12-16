"""Thinking-loop brake (loop_brake.py + server hook) – without GPU, model or network.

    ~/llm/venv/bin/python -I test_loop_brake.py

1. Detector: the observed Coach loop ("Done. Outputting now. Alles klar. Das klingt nach einem großen Projekt."),
   identical quoted answer lines, a 200-char window loop without sentence ends, fed in small chunks; no false alarm
   on varied reasoning, on short repeats (< 20 chars) or on repeated lines in fenced code; fires once; env config.
2. Server (mock native engine like flashnext): reasoning loops forever. Brake off -> runs into max_tokens (finish
   length, no answer). Brake on -> reasoning stops after ~3 repeats, closing tag, pass 2 on prompt+output+</think>
   with thinking off, answer in content, finish stop, tobu.loop_brake, /tobu/metrics counter; same with stream.
   A normal (non-looping) answer is unchanged with the brake on.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent))

import loop_brake  # noqa: E402
from test_tob2 import ANSWERS, make_tokenizer, post  # noqa: E402

FAILS: list[str] = []


def check(name, ok, info=""):
    print(f"{'ok  ' if ok else 'FEHLER'} {name}{(' – ' + str(info)[:600]) if info and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


ON = loop_brake.Config(enabled=True)
COACH_LOOP = ("Der Nutzer sagt, er fängt morgen mit dem Kellerumbau an. Eine kurze, warme Antwort reicht.\n"
              "Antwort: „Alles klar. Das klingt nach einem großen Projekt.“\n"
              + "Done. Outputting now. Alles klar. Das klingt nach einem großen Projekt. " * 40)
QUOTED = ("Ich antworte kurz.\n" + "> „Alles klar, das klingt nach einem großen Projekt. Viel Erfolg morgen!“\n" * 10)
VARIED = "".join(f"Schritt {i}: prüfe Annahme {i * 7 % 13} gegen den Plan von Woche {i % 5}. " for i in range(1, 300))
VARIED_EN = ("The user wants a summary of the week. Let me look at the training plan first. Monday is strength, "
             "Wednesday is cardio. Wait, I should check the calories too. The target is 2200 kcal. Then sleep: he "
             "mentioned poor sleep on Tuesday. So the answer should mention three things. Let me write it.\n")
WINDOW = "und dann noch einmal ganz kurz zusammengefasst fuer dich bevor ich antworte " * 20   # no sentence ends


def run(text, cfg=ON, chunk=7):
    b = loop_brake.LoopBrake(cfg)
    fired_at = None
    for i in range(0, len(text), chunk):
        if b.feed(text[i:i + chunk]):
            if fired_at is not None:
                return b, -1                           # fired twice
            fired_at = i + chunk
    return b, fired_at


def test_detector():
    b, at = run(COACH_LOOP)
    first = COACH_LOOP.index("Done.")
    unit = len("Done. Outputting now. Alles klar. Das klingt nach einem großen Projekt. ")
    check("1 Coach loop: fires (line) within 3 repetitions", b.fired == "line" and at is not None
          and at <= first + 3 * unit + 10, (b.fired, at, first + 3 * unit, b.what))
    check("1 Coach loop: repeated unit is the answer sentence", "großen projekt" in b.what, b.what)
    b, at = run(QUOTED)
    check("1 quoted answer lines: fires on the 3rd identical line", b.fired == "line" and at is not None
          and at <= len("Ich antworte kurz.\n") + 3 * len(QUOTED.splitlines()[1]) + 12, (b.fired, at))
    b, at = run(WINDOW, chunk=5)
    check("1 window loop without sentence ends: fires (window)", b.fired == "window", (b.fired, at))
    for name, txt in (("varied German reasoning", VARIED), ("varied English reasoning", VARIED_EN * 1)):
        b, at = run(txt)
        check(f"1 no false alarm: {name}", b.fired is None, (b.fired, b.what))
    short = "Ok. Gut. Weiter. " * 50
    b, _ = run(short)
    check("1 short repeats (< 20 chars / < 3 words) are ignored by the line rule", b.fired != "line", b.what)
    code = "Plan:\n```python\n" + "    result = compute_total(values, factor)\n" * 6 + "```\nDone thinking, answer now.\n"
    b, _ = run(code)
    check("1 repeated lines inside fenced code are ignored", b.fired is None, (b.fired, b.what))
    b, at = run(COACH_LOOP, chunk=1)
    check("1 fires exactly once (char by char)", b.fired == "line" and at not in (None, -1), at)
    b, _ = run(COACH_LOOP, cfg=loop_brake.Config(enabled=True, line_repeats=5, window=0))
    check("1 thresholds: line_repeats 5 still fires on the long loop", b.fired == "line")
    two = "Eine kurze Antwort reicht.\n" + "Done. Outputting now. Alles klar. Das klingt nach einem großen Projekt. " * 2
    b, _ = run(two)
    check("1 only 2 repetitions: no fire", b.fired is None, b.what)
    b, _ = run(COACH_LOOP[:COACH_LOOP.index("Done.") + 2 * unit])
    check("1 quoted answer line + 2 repetitions = 3rd occurrence of the sentence: fires", b.fired == "line", b.what)
    c = loop_brake.Config.from_env({"TOBU_LOOP_BRAKE": "1", "TOBU_LOOP_BRAKE_LINE_REPEATS": "4",
                                    "TOBU_LOOP_BRAKE_WINDOW": "x"})
    check("1 env config: on, line_repeats 4, invalid window -> default",
          c.enabled and c.line_repeats == 4 and c.window == 200 and not loop_brake.Config.from_env({}).enabled, c)


# ------------------------------------------------------------------------------------------------ 2: server hook
LOOP_TXT = "Antwort steht. Done. Outputting now. Alles klar, das klingt nach einem grossen Projekt. "
ANSWER = "Alles klar, das klingt nach einem grossen Projekt!"


class Looper:
    """Mock native engine (like flashnext: native_constraints, config per verifier). Output is a function of
    prompt + output: inside the reasoning block it loops on LOOP_TXT forever (or thinks briefly and closes when
    normal=True); once the input ends after </think>, it writes ANSWER and stops."""
    native_constraints = True

    def __init__(self, tok, normal=False):
        self.tok, self.name, self.max_len = tok, "looper", 1 << 20
        self.te = tok.t.token_to_id("</think>")
        self.eos = tok.t.token_to_id("<|im_end|>")
        think = "Kurz nachgedacht, eine Zeile reicht.\n</think>" if normal else LOOP_TXT * 400
        self.think = tok.encode(think)
        self.answer = tok.encode("\n\n" + ANSWER) + [self.eos]
        self.made = []

    def f(self, seq: list[int]) -> int:
        if self.te in seq:
            j = len(seq) - (len(seq) - 1 - seq[::-1].index(self.te)) - 1
            return self.answer[j] if j < len(self.answer) else self.eos
        k = len(seq)
        return self.think[k] if k < len(self.think) else self.eos

    def make(self, prompt_ids):
        v = _V(self, prompt_ids)
        self.made.append(v)
        return v


class _V:
    def __init__(self, m, prompt_ids):
        self.m, self.reuse, self.config = m, 0, None
        self.base = list(prompt_ids)
        self.out = []

    def _seq(self):
        # tokens since the generation prompt: pass 1 starts empty; pass 2 starts with the reasoning + </think>
        return self.pre + self.out

    def start(self, prompt_ids):
        self.pre = list(prompt_ids[self.m.split:]) if getattr(self.m, "split", None) is not None else []
        self.out = [self.m.f(self._seq())]
        return self.out[-1]

    def verify(self, draft):
        n = 0
        while n < len(draft) and draft[n] == self.m.f(self._seq()):
            self.out.append(draft[n])
            n += 1
        self.out.append(self.m.f(self._seq()))
        return n, self.out[-1]


def serve(tokfile, answers, engine):
    import threading
    from http.server import ThreadingHTTPServer

    import server

    a = server.build_parser().parse_args(["--engine", "keyed:" + answers, "--tokenizer", str(tokfile), "--port", "0",
                                          "--no-warmup", "--max-len", "32768"])
    B = server.Backend(a)
    B.eng = engine(B.tok)
    B.warm.set()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(B))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.B = B
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def body(**kw):
    return {"model": "tobu", "temperature": 0, "max_tokens": 3000, "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "Ich fang morgen mit dem Keller an."}], **kw}


def chat(base, b):
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s, j = post(base + "/v1/chat/completions", b)
    return s, j, out.getvalue()


def stream(base, b):
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s, raw = post(base + "/v1/chat/completions", {**b, "stream": True}, raw=True)
    think, text, finish = "", "", None
    evs = [json.loads(ln[5:].strip()) for ln in str(raw).splitlines()
           if ln.startswith("data:") and ln[5:].strip() not in ("", "[DONE]")]
    for ev in evs:
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            think += d.get("reasoning_content") or d.get("reasoning") or ""
            text += d.get("content") or ""
            finish = ch.get("finish_reason") or finish
    return s, think, text, finish, out.getvalue()


def metrics(base):
    with urllib.request.urlopen(base + "/tobu/metrics", timeout=10) as r:
        return json.loads(r.read())


def with_server(tokfile, answers, env_on, normal=False):
    for k in [k for k in os.environ if k.startswith("TOBU_LOOP_BRAKE")]:
        del os.environ[k]
    if env_on:
        os.environ["TOBU_LOOP_BRAKE"] = "1"
    eng = {}

    def mk(tok):
        eng["e"] = Looper(tok, normal=normal)
        return eng["e"]
    httpd, base = serve(tokfile, answers, mk)
    return httpd, base, eng["e"]


def test_server(tokfile, answers):
    # brake off: loops into max_tokens
    httpd, base, e = with_server(tokfile, answers, env_on=False)
    try:
        e.split = None
        s, j, log = chat(base, body(max_tokens=1200))
        msg = (j.get("choices") or [{}])[0].get("message", {})
        check("2 brake off: loop runs into max_tokens (finish length, no answer)",
              s == 200 and j["choices"][0]["finish_reason"] == "length" and not (msg.get("content") or "").strip()
              and "loop_brake" not in j.get("tobu", {}), (s, j.get("choices"), j.get("tobu", {}).get("loop_brake")))
    finally:
        httpd.shutdown()

    httpd, base, e = with_server(tokfile, answers, env_on=True)
    try:
        B = httpd.B
        check("2 brake on: Backend config from env", B.loop_brake_cfg.enabled and B.loop_brake["enabled"])
        # tell the mock where the generated part starts: first request's prompt length (from the engine call)
        e.split = None
        orig_make = e.make

        def make(prompt_ids, _o=orig_make):
            if e.split is None:
                e.split = len(prompt_ids)
            return _o(prompt_ids)
        e.make = make
        s, j, log = chat(base, body())
        ch = j["choices"][0]
        msg = ch["message"]
        think = msg.get("reasoning_content") or msg.get("reasoning") or ""
        check("2 brake on: answer in content, finish stop", s == 200 and (msg.get("content") or "").strip() == ANSWER
              and ch["finish_reason"] == "stop", (s, ch))
        check("2 brake on: reasoning stopped after <= 4 loop units", 0 < think.count("Outputting now") <= 4,
              think.count("Outputting now"))
        lb = j.get("tobu", {}).get("loop_brake") or {}
        check("2 brake on: tobu.loop_brake (reason, at_token)", lb.get("reason") in ("line", "window")
              and isinstance(lb.get("at_token"), int) and lb["at_token"] < 400, lb)   # byte tokenizer: ~88 tokens/unit
        check("2 pass 2 on the same engine: prompt = prompt + reasoning + </think>, thinking off in CONFIG",
              len(e.made) == 2 and e.te in e.made[1].base[-4:] and e.made[1].config is not None
              and e.made[1].config.get("thinking") is False, (len(e.made), e.made[-1].config))
        check("2 usage counts all output tokens", j["usage"]["completion_tokens"] > lb.get("at_token", 0), j["usage"])
        check("2 log line 'loop brake'", "loop brake (" in log, log[-300:])
        m = metrics(base)
        cnt = (m.get("live") or {}).get("loop_brake") or {}
        check("2 /tobu/metrics live.loop_brake counts fired/continued", cnt.get("fired") == 1
              and cnt.get("continued") == 1 and cnt.get("errors") == 0, cnt)
        s, think, text, finish, _ = stream(base, body())
        check("2 stream: reasoning cut, answer streamed as content, finish stop",
              s == 200 and text.strip() == ANSWER and finish == "stop" and 0 < think.count("Outputting now") <= 4,
              (s, text[:80], finish, think.count("Outputting now")))
    finally:
        httpd.shutdown()

    # normal answer with brake on: unchanged, single pass
    httpd, base, e = with_server(tokfile, answers, env_on=True, normal=True)
    try:
        e.split = None
        s, j, _ = chat(base, body())
        ch = j["choices"][0]
        check("2 brake on, normal reasoning: one pass, answer, no loop_brake",
              s == 200 and (ch["message"].get("content") or "").strip() == ANSWER and len(e.made) == 1
              and "loop_brake" not in j.get("tobu", {}), (s, ch, len(e.made)))
    finally:
        httpd.shutdown()
        for k in [k for k in os.environ if k.startswith("TOBU_LOOP_BRAKE")]:
            del os.environ[k]


if __name__ == "__main__":
    test_detector()
    with tempfile.TemporaryDirectory() as td:
        tokfile = Path(td) / "tokenizer.json"
        make_tokenizer(tokfile)
        ans = Path(td) / "answers.json"
        ans.write_text(json.dumps(ANSWERS, ensure_ascii=False), encoding="utf-8")
        test_server(tokfile, str(ans))
    print("FEHLER:", ", ".join(FAILS) if FAILS else "keine")
    sys.exit(1 if FAILS else 0)
