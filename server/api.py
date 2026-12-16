"""Zwei Schnittstellen, eine Engine (LIEFERUNG-28): OpenAI Chat Completions und Anthropic Messages.

parse_openai / parse_anthropic: Anfrage -> Req (Nachrichten in OpenAI-Form, wie sie chat.render* erwartet; Tools in
OpenAI-Form). Was tobu nicht kann, wird als ApiError (HTTP 400) gemeldet statt still anders gemacht: Bilder/Dokumente,
erzwungene Tool-Aufrufe (tool_choice required/any/tool), JSON-Modus/Schema, logprobs, n > 1, Server-Tools, Anthropic
mcp_servers/container. TOB-12 (nur /v1/messages): Prefill (letzte Nachricht assistant, nur Text, ohne Denken) wird an den
Generierungs-Prompt gehängt, search_result wird Text, Parametergrenzen wie bei Anthropic (check_params), metadata,
service_tier, cache_control und citations stehen nur in tobu.ignored. Sampling (sampling.py): ohne Angaben die empfohlenen Werte der
Modellkarte je Modus (Denken an/aus), temperature = 0 -> greedy; logit_bias wird nicht befolgt (tobu.ignored).
Ausnahmen für Claude Code (L35, Anthropic-Format, in tobu.ignored vermerkt): Bilder/Dokumente werden zu einem
Platzhalter, role "system" im Verlauf wird angehängt, Werkzeuge mit defer_loading und die Abrechnungs-Kennung im
System-Prompt fallen weg; output_config.format gilt wie output_format (strukturierte Ausgabe).
Schriften-Sperre (tobu-Erweiterung, beide Formate): ban_scripts: ["cjk"] sperrt CJK-Tokens hart in der Engine (flashnext,
auch in MTP-Runden); [] schaltet den Server-Standard (--ban-scripts) ab; unbekannte Schrift -> 400. Den Standard gibt es
nur, wenn die Anfrage nichts sagt und ihre Nachrichten selbst kein CJK enthalten (ban_scripts_for).

Detok + StopFilter + Splitter: Tokens -> Text -> Ereignisse ("think", s) / ("text", s) / ("tool", call), inkrementell
und mit derselben Zerlegung wie chat.parse (führende/abschließende Zeilenumbrüche weg, Inhalt bis zum ersten
<tool_call>, Tool-Calls nach TOOL_RE). Die Nicht-Stream-Antwort ist die Summe derselben Ereignisse, also immer gleich
dem Stream.

OpenAIOut / AnthropicOut: Ereignisse -> JSON-Antwort bzw. SSE im Originalformat (chat.completion.chunk;
message_start / content_block_* / message_delta / message_stop). Cache-Treffer in der Usage: OpenAI
prompt_tokens_details.cached_tokens, Anthropic cache_read_input_tokens (input_tokens = Rest, wie bei Anthropic).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field

import chat
import sampling

MAX_NEW = 4096          # Vorgabe ohne max_tokens (Denken aus); gekappt wird im Server auf den Platz bis max_len
MAX_NEW_THINK = 16384   # Vorgabe ohne max_tokens mit Denken (L28: 8k reichten für ein Drittel der Bündel nicht)
UNSUPPORTED = ("logit_bias",)
DEFAULT_THINKING = True  # ohne enable_thinking; L45: setzt der Server nach der Vorlage des Modells (Qwen3.5-2B: aus)
DEFAULT_THINKING_BUDGET = 0   # TOB-32: Denk-Budget ohne Angabe in der Anfrage (--default-thinking-budget), 0 = aus
# reasoning_effort -> Denk-Budget, wenn die Anfrage kein thinking_budget/max_thinking_tokens nennt (20.11.: Open WebUI
# und os-Chat schicken kein Budget, Flash-Next denkt sonst sehr lange). 0 = ohne Budget (auch nicht der Server-Standard).
EFFORT_BUDGET = {"low": 4096, "medium": 16384, "high": 16384, "xhigh": 24576, "max": 24576}
# reasoning_effort für die Vorlage: Bonsai kennt xhigh/medium/low (high -> xhigh, TOB-89: max -> xhigh wie xhigh –
# OpenAI-Clients und Anthropic output_config.effort senden "max", die Vorlagen kennen es nicht, bisher
# jinja2-TemplateError -> 500); Flash-Next (HF-Vorlage) kennt xhigh/medium/low/none, Standard der Vorlage wäre
# xhigh – der Server setzt für Flash-Next EFFORT_TEMPLATE {"high": "medium", "max": "xhigh"} und EFFORT_DEFAULT
# "medium" (Unsloth 20.11.).
EFFORT_TEMPLATE = {"high": "xhigh", "max": "xhigh"}
# Stufen, die die Vorlagen nach der Abbildung kennen – unbekannte reasoning_effort -> 400 statt Vorlage/500 (TOB-89)
EFFORT_SUPPORTED = ("xhigh", "medium", "low", "none")
EFFORT_DEFAULT: str | None = None
# Value passed as reasoning_effort when enable_thinking=False (None = omit; Qwen4 requires "off").
EFFORT_OFF: str | None = None
THINKING_ANSWER_RESERVE = 1024   # TOB-33: Reserve für die Antwort (--thinking-answer-reserve), mind. 25 % von max_tokens
SCRIPTS = ("cjk",)               # Schriften-Sperre: bekannte Schriften (tobu-fnx CONFIG ban_scripts)
DEFAULT_BAN_SCRIPTS: list[str] = []   # Server-Standard ohne ban_scripts in der Anfrage (--ban-scripts), [] = keine
# Looped-Adapter (T je Anfrage, nur mit TOBU_FNX_LOOP_SLOTS): Aufwand -> Kerndurchgänge T. Nur mit --loop-effort-map on
# (sonst zählt nur das ausdrückliche tobu_loop_t bzw. X-Tobu-Loop-T); ohne Angabe T 1 (Normalweg, bitgleich).
LOOP_EFFORT_MAP = False
# David 02.12.: high bleibt T 1, xhigh/max -> T 2; T 3 nur ausdrücklich (tobu_loop_t / X-Tobu-Loop-T)
LOOP_EFFORT_T = {"none": 1, "minimal": 1, "low": 1, "medium": 1, "high": 1, "xhigh": 2, "max": 2}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


@dataclass
class Req:
    api: str                                  # "openai" | "anthropic"
    messages: list[dict]                      # OpenAI-Form
    tools: list[dict] | None                  # OpenAI-Form
    thinking: bool
    effort: str | None = None                 # reasoning_effort der Vorlage nach der Abbildung (xhigh | medium | low | none)
    kwargs: dict = field(default_factory=dict)   # weitere chat_template_kwargs (preserve_thinking, ...)
    max_tokens: int = MAX_NEW
    stop: list[str] = field(default_factory=list)
    stream: bool = False
    include_usage: bool = False
    ignored: list[str] = field(default_factory=list)
    sampling: dict | None = None              # None = greedy
    parallel: bool = True                     # mehrere Tool-Aufrufe je Antwort (parallel_tool_calls)
    prediction: str | None = None             # erwartete Ausgabe (OpenAI Predicted Outputs), nur für Entwürfe
    force: list | None = None                 # tool_choice required/any ([]) bzw. ein Werkzeug ([name])
    structured: dict | None = None            # Structured Output: {"schema": …} bzw. {"grammar": GBNF}
    gen_prompt: str = ""                      # Generierungs-Prompt der Vorlage (Prefill der Grammatik wie im Fork)
    hints: dict | None = None                 # L33 Teil D: tobu_hints des Clients (Pfade im Workspace), nur Entwürfe
    prefill: str = ""                         # TOB-12: Anthropic-Prefill, hinter den Generierungs-Prompt gehängt
    thinking_budget: int | None = None        # TOB-32: höchstens so viele Denk-Tokens (None = Server-Standard, 0 = aus)
    penalties: dict | None = None             # Strafen bei greedy, nur wenn ausdrücklich angegeben (presence_penalty …)
    ban_scripts: list[str] | None = None      # Schriften-Sperre der Anfrage (None = keine Angabe -> Server-Standard)
    loop_t: int | None = None                 # Looped-Adapter: Kerndurchgänge (None = Server-Vorgabe T 1)
    images: list | None = None                # TOB-37: [(media.Image, Offset des ersten Bild-Tokens)] nach encode()
    deferred_tools: list | None = None        # Werkzeugsuche (Claude Code): noch nicht geladene Werkzeuge – nicht im
                                              # Prompt, aber in der Grammatik (sonst bog sie einen Aufruf auf ein
                                              # gelistetes Werkzeug um, z. B. Bash; Vorfall 20.11.)
    cache_breaks: list = field(default_factory=list)   # Prefix-Cache-Marken (cache_control: "tools" | "system" | msg_idx)
    raw_prompt: str | None = None             # Legacy POST /v1/completions (roher Prompt, z. B. Qwen FIM für Zed)

    def all_tools(self) -> list | None:
        """Werkzeuge für Grammatik und Aufruf-Erkennung: gelistete + zurückgestellte."""
        t = (self.tools or []) + (self.deferred_tools or [])
        return t or None


def loop_t_of(body: dict, effort) -> int | None:
    """T der Anfrage: tobu_loop_t (ausdrücklich) vor Aufwand (nur mit LOOP_EFFORT_MAP). None = keine Angabe."""
    v = body.get("tobu_loop_t")
    if v is not None:
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 3:
            raise ApiError("tobu_loop_t must be 1, 2 or 3")
        return v
    if LOOP_EFFORT_MAP and isinstance(effort, str):
        return LOOP_EFFORT_T.get(effort.lower())
    return None


def _budget(v, where: str) -> int | None:
    """TOB-32: thinking_budget prüfen (ganze Zahl >= 0, None = keine Angabe)."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ApiError(f"{where} must be a non-negative integer")
    return v


# ------------------------------------------------------------------------------------------- Schriften-Sperre
# Dieselben Blöcke wie editions/qwen38-flash-next-gfx1151/engine/tobu/scripts.hpp (kCjk): Hangul Jamo, CJK-Radikale,
# Kangxi, Beschreibungszeichen, CJK-Satzzeichen, Kana, Bopomofo, Hangul-Kompatibilitäts-Jamo, Kanbun, CJK-Striche,
# umschlossene/Kompatibilitätszeichen, Ext A, Han, Hangul Ext A, Silben, Ext B, Kompatibilitätsideogramme, vertikale
# und Kompatibilitätsformen, Voll-/Halbbreite, Kana-Ergänzungen, Ebenen 2/3.
CJK_RE = re.compile("[\u1100-\u11ff\u2e80-\u2fdf\u2ff0-\u4dbf\u4e00-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff"
                    "\ufe10-\ufe1f\ufe30-\ufe4f\uff00-\uffef\U0001aff0-\U0001b16f\U00020000-\U0003ffff]")


def _ban_scripts(body: dict) -> list[str] | None:
    """ban_scripts der Anfrage prüfen: Liste bekannter Schriften (None = keine Angabe, [] = ausdrücklich keine)."""
    v = body.get("ban_scripts")
    if v is None:
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ApiError("ban_scripts must be a list of strings")
    bad = [x for x in v if x not in SCRIPTS]
    if bad:
        raise ApiError(f"ban_scripts: unknown script {bad[0]!r} (known: {', '.join(SCRIPTS)})")
    return sorted(set(v))


def _texts(m: dict):
    c = m.get("content")
    if isinstance(c, str):
        yield c
    elif isinstance(c, list):
        yield from (p.get("text", "") for p in c if isinstance(p, dict))


def ban_scripts_for(req: Req) -> list[str]:
    """Wirksame Schriften-Sperre: ban_scripts der Anfrage, sonst der Server-Standard – aber nicht, wenn die Nachrichten
    der Anfrage selbst CJK enthalten (System, Nutzer, Werkzeug-Ergebnisse: wer CJK schreibt oder liest, bekommt es auch
    zurück, z. B. für Edits an Dateien mit CJK-Text). Assistant-Nachrichten zählen nicht: das ist die eigene Ausgabe des
    Modells, und gerade ein dorthin abgedriftetes Chinesisch soll die Sperre nicht abschalten."""
    if req.ban_scripts is not None:
        return list(req.ban_scripts)
    if not DEFAULT_BAN_SCRIPTS:
        return []
    if req.raw_prompt is not None:
        return [] if CJK_RE.search(req.raw_prompt) else list(DEFAULT_BAN_SCRIPTS)
    for m in req.messages:
        if m.get("role") != "assistant" and any(CJK_RE.search(t or "") for t in _texts(m)):
            return []
    return list(DEFAULT_BAN_SCRIPTS)


# ------------------------------------------------------------------------------------------------------ Bilder
VISION = False      # TOB-37: der Server setzt True, wenn die Engine einen Vision-Turm hat (tobu-fnx --mmproj)


def _image_part(img) -> dict:
    """Bild als Inhaltsteil: die Vorlage rendert {"type": "image"} als <|vision_start|><|image_pad|><|vision_end|>."""
    return {"type": "image", "image": img}


def _media(fn, *a):
    import media

    try:
        return fn(*a)
    except media.MediaError as e:
        raise ApiError(str(e)) from e


def images_of(messages: list[dict]) -> list:
    """Bilder in Render-Reihenfolge (Nachrichten, darin Inhaltsteile) – so stehen ihre <|image_pad|> im Prompt."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            out += [p["image"] for p in c if isinstance(p, dict) and p.get("type") == "image" and "image" in p]
    return out


# ------------------------------------------------------------------------------------------------------ OpenAI
def _oa_content(c, role: str):
    if c is None or isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for it in c:
            if VISION and role in ("user", "tool") and isinstance(it, dict) and it.get("type") == "image_url":
                import media

                iu = it.get("image_url")
                iu = {"url": iu} if isinstance(iu, str) else (iu or {})
                out.append(_image_part(_media(media.from_url, iu.get("url"), iu.get("detail"))))
                continue
            if not isinstance(it, dict) or it.get("type", "text") != "text" or "text" not in it:
                raise ApiError(f"message ({role}): only text content is supported, not {it.get('type') if isinstance(it, dict) else it!r}")
            out.append({"type": "text", "text": it["text"]})
        return out
    raise ApiError(f"message ({role}): content must be a string or a list of text parts")


def _effort_supported() -> set:
    """Stufen, die die aktive Vorlage nach der Abbildung kennt: EFFORT_SUPPORTED plus die vom Server konfigurierten
    Ziele (EFFORT_TEMPLATE-Werte, EFFORT_DEFAULT, EFFORT_OFF) – Qwen4 kennt z. B. high/off statt medium/none."""
    out = set(EFFORT_SUPPORTED) | {v for v in EFFORT_TEMPLATE.values() if isinstance(v, str)}
    out |= {v for v in (EFFORT_DEFAULT, EFFORT_OFF) if isinstance(v, str)}
    return out


def parse_openai(body: dict) -> Req:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ApiError("messages is missing or empty")
    if (body.get("n") or 1) != 1:
        raise ApiError("n > 1 is not supported")
    if body.get("logprobs") or body.get("top_logprobs"):
        raise ApiError("logprobs are not supported")
    tools = body.get("tools") or None
    structured = _structured_openai(body, tools)
    for t in tools or []:
        if t.get("type", "function") != "function" or "function" not in t:
            raise ApiError(f"tool type {t.get('type')} is not supported (only function)")
    tc = body.get("tool_choice")
    force = None                                  # erzwungener Tool-Aufruf: [] = irgendein Werkzeug, [name] = dieses
    if tc in (None, "auto"):
        pass
    elif tc == "none":
        tools = None
    elif tc == "required" and tools:
        force = []
    elif isinstance(tc, dict) and tc.get("type") == "function" and tools:
        force = [(tc.get("function") or {}).get("name")]
    else:
        raise ApiError(f"tool_choice {tc!r} is not supported")
    out = []
    for m in msgs:
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ApiError(f"role {role!r} is not supported")
        m = dict(m)
        m["content"] = _oa_content(m.get("content"), role)
        out.append(m)
    cbreaks: list = []
    if _has(body.get("tools"), "cache_control"):
        cbreaks.append("tools")
    for idx, raw_m in enumerate(body.get("messages") or []):
        if isinstance(raw_m, dict) and (raw_m.get("cache_control") or _has(raw_m.get("content"), "cache_control")):
            cbreaks.append(idx)
    kw = dict(body.get("chat_template_kwargs") or {})
    thinking = kw.pop("enable_thinking", DEFAULT_THINKING)
    effort = kw.pop("reasoning_effort", None)
    tb = kw.pop("thinking_budget", None)          # TOB-32: in chat_template_kwargs oder oben in der Anfrage
    tb = tb if tb is not None else body.get("thinking_budget")
    if tb is None and body.get("max_thinking_tokens") is not None:
        # halogen-Feld (kwfix auf dem Produktionsrechner schreibt thinking_budget dorthin um): gleiche Bedeutung, tobu nimmt es auch an
        tb = body.get("max_thinking_tokens")
    tb = _budget(tb, "thinking_budget")
    re_ = body.get("reasoning_effort")
    raw_effort = re_ if re_ is not None else effort
    if re_ is not None:
        if re_ in ("none", "off"):
            thinking = False
            effort = EFFORT_OFF
        elif re_ == "minimal":
            if EFFORT_OFF is not None and "minimal" in EFFORT_TEMPLATE:
                effort = re_
            else:
                thinking = False
        else:
            effort = re_
    if isinstance(effort, str):
        if effort in ("none", "off"):
            thinking = False
            effort = EFFORT_OFF
        else:
            effort = EFFORT_TEMPLATE.get(effort, effort)
    if effort is not None and (not isinstance(effort, str) or effort not in _effort_supported()):
        # TOB-89: unbekannte Stufe lief bis in die Vorlage (jinja2 TemplateError "Unexpected reasoning effort" -> 500)
        raise ApiError(f"reasoning_effort {raw_effort!r} is not supported "
                       "(use none, minimal, low, medium, high, xhigh or max)")
    if effort is not None and EFFORT_OFF is not None and effort == EFFORT_OFF:
        thinking = False
    if not thinking and EFFORT_OFF is not None:
        effort = EFFORT_OFF
    elif not thinking:
        effort = None
    elif effort is None and thinking:
        effort = EFFORT_DEFAULT
    if tb is None and isinstance(raw_effort, str) and raw_effort in EFFORT_BUDGET:
        tb = EFFORT_BUDGET[raw_effort]
    stop = body.get("stop") or []
    stop = [stop] if isinstance(stop, str) else list(stop)
    mt = body.get("max_completion_tokens") or body.get("max_tokens") or (MAX_NEW_THINK if thinking else MAX_NEW)
    so = body.get("stream_options") or {}
    return Req("openai", out, tools, bool(thinking), effort, kw, int(mt), stop, bool(body.get("stream")),
               bool(so.get("include_usage")), [k for k in UNSUPPORTED if body.get(k)],
               sampling.resolve(body, bool(thinking)), hints=_hints(body),
               parallel=body.get("parallel_tool_calls") is not False, prediction=_prediction(body), force=force,
               structured=structured, thinking_budget=tb, penalties=sampling.greedy_penalties(body),
               ban_scripts=_ban_scripts(body), cache_breaks=cbreaks, loop_t=loop_t_of(body, raw_effort))


def parse_openai_completion(body: dict) -> Req:
    """OpenAI Legacy POST /v1/completions (z. B. Zed Edit Predictions mit Qwen FIM): Prompt roh, kein Chat-Template,
    kein Denken. Standard-presence_penalty 0.0 (nicht Chat-1.5), damit Code-Infill Einrückungen/Bezeichner nicht meidet."""
    if not isinstance(body, dict):
        raise ApiError("request body must be a JSON object")
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        if len(prompt) != 1 or not isinstance(prompt[0], str):
            raise ApiError("prompt list must contain a single string")
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt:
        raise ApiError("prompt is missing or empty")
    if (body.get("n") or 1) != 1:
        raise ApiError("n > 1 is not supported")
    if (body.get("best_of") or 1) != 1:
        raise ApiError("best_of > 1 is not supported")
    if body.get("logprobs") not in (None, False, 0):
        raise ApiError("logprobs are not supported")
    if body.get("echo"):
        raise ApiError("echo is not supported")
    suffix = body.get("suffix")
    if suffix is not None:
        if not isinstance(suffix, str):
            raise ApiError("suffix must be a string")
        if suffix and "<|fim_prefix|>" not in prompt:
            prompt = f"<|fim_prefix|>{prompt}<|fim_suffix|>{suffix}<|fim_middle|>"
    mt_raw = body.get("max_tokens")
    if mt_raw is None:
        mt = 256
    else:
        if isinstance(mt_raw, bool) or not isinstance(mt_raw, int) or mt_raw < 1:
            raise ApiError("max_tokens must be a positive integer")
        mt = mt_raw
    stop_raw = body.get("stop")
    if stop_raw is None:
        stop: list[str] = []
    elif isinstance(stop_raw, str):
        stop = [stop_raw]
    elif isinstance(stop_raw, list) and all(isinstance(x, str) for x in stop_raw):
        stop = list(stop_raw)
    else:
        raise ApiError("stop must be a string or a list of strings")
    sbody = dict(body)
    if sbody.get("presence_penalty") is None:
        sbody["presence_penalty"] = 0.0
    so = body.get("stream_options") or {}
    return Req("openai_completion", [], None, False, None, {}, int(mt), stop, bool(body.get("stream")),
               bool(so.get("include_usage")), [k for k in UNSUPPORTED if body.get(k)],
               sampling.resolve(sbody, False), thinking_budget=0, penalties=sampling.greedy_penalties(sbody),
               ban_scripts=_ban_scripts(body), raw_prompt=prompt)


# --------------------------------------------------------------------------------------------------- Anthropic
BILLING = "x-anthropic-billing-header:"     # Claude Code: Abrechnungs-Kennung als erster System-Block (L35)
OMIT = {"image": "[image omitted: text-only model]", "document": "[document omitted: text-only model]"}
REJECT = ("mcp_servers", "container")       # TOB-12: Fähigkeiten, die tobu nicht hat -> 400 statt still weglassen
NOTE = ("metadata", "service_tier")         # TOB-12: ohne Wirkung auf die Antwort -> nur in tobu.ignored
AN_ERRORS = {"invalid_request_error", "authentication_error", "permission_error", "not_found_error",
             "request_too_large", "rate_limit_error", "api_error", "overloaded_error", "billing_error",
             "timeout_error"}
AN_STATUS = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
             404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error", 529: "overloaded_error"}


def search_result_text(b: dict) -> str:
    """TOB-12: search_result-Block (Anthropic, RAG) als Text: Titel, Quelle, Inhalt der Text-Blöcke. citations am Block
    wirken nicht (tobu zitiert nicht)."""
    body = "\n".join(x.get("text", "") for x in (b.get("content") or []) if isinstance(x, dict) and x.get("type") == "text")
    return f"Search result: {b.get('title', '')}\nSource: {b.get('source', '')}\n{body}\n\n"


def _has(obj, key: str) -> bool:
    """Kommt key (mit Wert) irgendwo in obj vor (Blöcke, Listen)?"""
    if isinstance(obj, dict):
        return obj.get(key) not in (None, False, {}, []) or any(_has(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_has(v, key) for v in obj)
    return False


def _num(body: dict, k: str, lo: float, hi: float | None, integer: bool = False):
    v = body.get(k)
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and isinstance(v, float) and not v.is_integer()):
        raise ApiError(f"{k}: Input should be a valid {'integer' if integer else 'number'}")
    if v < lo or (hi is not None and v > hi):
        raise ApiError(f"{k}: must be {'>= ' + str(lo) if hi is None else f'between {lo} and {hi}'}, got {v}")


def check_params(body: dict):
    """TOB-12: Grenzen wie die Anthropic-API, nur für /v1/messages (Chat Completions unverändert)."""
    if body.get("max_tokens") is None:
        raise ApiError("max_tokens is required")
    _num(body, "max_tokens", 1, None, integer=True)
    _num(body, "temperature", 0.0, 1.0)
    _num(body, "top_p", 0.0, 1.0)
    _num(body, "top_k", 0, None, integer=True)


def _an_text(blocks, where: str, ign: list | None = None) -> str:
    """Text-Blöcke -> Text. Mit ign (L35, Claude Code): Bilder/Dokumente werden zu einem kurzen Platzhalter (statt 400,
    das bräche die Agent-Schleife ab, z. B. Read auf ein PNG), tool_reference (Werkzeugsuche) zu einer Textzeile;
    vermerkt in tobu.ignored."""
    if isinstance(blocks, str):
        return blocks
    out = []
    for b in blocks or []:
        t = b.get("type")
        if t == "text":
            out.append(b.get("text", ""))
        elif ign is not None and t in OMIT:
            out.append(OMIT[t])
            ign.append(f"{where}.{t}")
        elif ign is not None and t == "tool_reference":
            out.append(f"Tool {b.get('tool_name', '')} loaded.")
        elif ign is not None and t == "search_result":
            out.append(search_result_text(b))
        else:
            raise ApiError(f"{where}: block type {t!r} is not supported (only text)")
    return "".join(out)


def _an_system(system, ign: list) -> str:
    """System-Blöcke -> Text. Die Abrechnungs-Kennung von Claude Code (ändert sich je Sitzung mit dem ersten Prompt)
    gehört nicht zum Prompt: weg damit, sonst unterscheiden sich Prompts verschiedener Sitzungen schon ab Token ~5
    (Prefix-Cache)."""
    if isinstance(system, list):
        keep = [b for b in system if not (b.get("type") == "text" and b.get("text", "").startswith(BILLING))]
        if len(keep) < len(system):
            ign.append("system.billing_header")
        system = keep
    return _an_text(system, "system")


def _prefill(last: dict, body: dict) -> str:
    """TOB-12: letzte Nachricht assistant = Prefill. Nur Text; mit Denken oder Structured Output 400 (Anthropic: Prefill
    geht mit beidem nicht). Endet er auf Leerraum: 400 wie bei Anthropic (sonst zerfällt die Tokenisierung)."""
    c = last.get("content")
    if isinstance(c, list):
        if any(not isinstance(b, dict) or b.get("type") != "text" for b in c):
            raise ApiError("assistant prefill: only text blocks are supported in the final assistant message")
        c = "".join(b.get("text", "") for b in c)
    if not isinstance(c, str):
        raise ApiError("assistant prefill: content must be a string or a list of text blocks")
    if not c:
        return ""
    th = body.get("thinking") or {}
    if th.get("type") in ("enabled", "adaptive"):
        raise ApiError("assistant prefill is not supported with thinking enabled")
    if body.get("output_format") or (body.get("output_config") or {}).get("format"):
        raise ApiError("assistant prefill is not supported with structured outputs (output_format)")
    if c != c.rstrip():
        raise ApiError("final assistant content cannot end with trailing whitespace")
    return c


def parse_anthropic(body: dict, count: bool = False) -> Req:
    """count = True: /v1/messages/count_tokens (ohne max_tokens und ohne Prüfung der Sampling-Parameter)."""
    if not count:
        check_params(body)
    for k in REJECT:
        if body.get(k):
            raise ApiError(f"{k}: not supported by tobu")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ApiError("messages is missing or empty")
    prefill = ""
    if isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant":
        prefill = _prefill(msgs[-1], body)
        msgs = msgs[:-1]
    out: list[dict] = []
    cbreaks: list = []
    ign: list[str] = [k for k in NOTE if body.get(k) is not None]
    if _has([body.get("system"), body.get("messages"), body.get("tools"), body.get("cache_control")], "cache_control"):
        ign.append("cache_control")
        if _has(body.get("tools"), "cache_control"):
            cbreaks.append("tools")
        if _has(body.get("system"), "cache_control"):
            cbreaks.append("system")
    if _has(body.get("messages"), "citations"):
        ign.append("citations")
    if body.get("system"):
        s = _an_system(body["system"], ign)
        if s:
            out.append({"role": "system", "content": s})
    for m in msgs:
        role, c = m.get("role"), m.get("content")
        has_cc = bool(m.get("cache_control") or _has(c, "cache_control"))
        if role == "system":
            # Claude Code (L35): Umgebung, Skills usw. als role "system" mitten im Verlauf (nach der ersten
            # Nutzernachricht). Die Bonsai-Vorlage erlaubt System nur am Anfang -> an die Nutzernachricht davor
            # anhängen (die Stelle bleibt über die Runden gleich, Prefix-Cache); vor jeder Nachricht in den
            # System-Prompt, nach Assistant/Tool als eigene Nutzernachricht.
            s = _an_text(c, "system", ign)
            if not s:
                continue
            if all(x["role"] == "system" for x in out):
                if out:
                    out[0] = {"role": "system", "content": out[0]["content"] + "\n\n" + s}
                else:
                    out.append({"role": "system", "content": s})
            elif out[-1]["role"] == "user" and isinstance(out[-1]["content"], str):
                out[-1] = {"role": "user", "content": out[-1]["content"] + "\n\n" + s}
            else:
                out.append({"role": "user", "content": s})
            if has_cc and out:
                cbreaks.append("system" if out[-1]["role"] == "system" else len(out) - 1)
            continue
        if role == "user":
            if isinstance(c, str):
                out.append({"role": "user", "content": c})
                if has_cc:
                    cbreaks.append(len(out) - 1)
                continue
            text = []
            for b in c or []:
                t = b.get("type")
                if t == "tool_result":
                    bc = b.get("content") or ""
                    if VISION and isinstance(bc, list) and any(isinstance(x, dict) and x.get("type") == "image"
                                                               for x in bc):
                        # Werkzeug-Ergebnis mit Bild (Claude Code: Read auf ein PNG, Screenshot): Teile in Reihenfolge
                        parts = [{"type": "text", "text": "Error: "}] if b.get("is_error") else []
                        for x in bc:
                            if x.get("type") == "image":
                                import media

                                parts.append(_image_part(_media(media.from_anthropic, x.get("source") or {})))
                            else:
                                parts.append({"type": "text", "text": _an_text([x], "tool_result", ign)})
                        out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": parts})
                        continue
                    rc = _an_text(bc, "tool_result", ign)
                    out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"),
                                "content": ("Error: " + rc) if b.get("is_error") else rc})
                elif t == "text":
                    text.append(b.get("text", ""))
                elif t == "image" and VISION:
                    import media

                    text.append(_image_part(_media(media.from_anthropic, b.get("source") or {})))
                elif t in OMIT:
                    text.append(OMIT[t])
                    ign.append(f"user.{t}")
                elif t == "search_result":
                    text.append(search_result_text(b))
                else:
                    raise ApiError(f"user: block type {t!r} is not supported (only text, tool_result, search_result)")
            if text and any(isinstance(x, dict) for x in text):      # mit Bildern: Inhaltsteile in Reihenfolge
                out.append({"role": "user", "content": [x if isinstance(x, dict) else {"type": "text", "text": x}
                                                        for x in text]})
            elif text:
                out.append({"role": "user", "content": "".join(text)})
            if has_cc and out:
                cbreaks.append(len(out) - 1)
        elif role == "assistant":
            if isinstance(c, str):
                out.append({"role": "assistant", "content": c})
                if has_cc:
                    cbreaks.append(len(out) - 1)
                continue
            text, think, calls = [], [], []
            for b in c or []:
                t = b.get("type")
                if t == "text":
                    text.append(b.get("text", ""))
                elif t == "thinking":
                    think.append(b.get("thinking", ""))
                elif t == "redacted_thinking":
                    continue
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b["name"],
                                               "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
                else:
                    raise ApiError(f"assistant: block type {t!r} is not supported")
            msg = {"role": "assistant", "content": "".join(text)}
            if think:
                msg["reasoning_content"] = "".join(think)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            if has_cc:
                cbreaks.append(len(out) - 1)
        else:
            raise ApiError(f"role {role!r} is not supported (user, assistant, system)")
    tools, deferred = None, []
    if body.get("tools"):
        tools = []
        loaded = _referenced_tools(body.get("messages"))
        for t in body["tools"]:
            if t.get("type") not in (None, "custom") or "input_schema" not in t:
                raise ApiError(f"tool {t.get('name')!r}: server/built-in tools are not supported")
            fn = {"name": t["name"]}
            if t.get("description"):
                fn["description"] = t["description"]
            fn["parameters"] = t["input_schema"]
            if t.get("defer_loading") and t["name"] not in loaded:
                # Werkzeugsuche: erst nach tool_reference im Prompt sichtbar; bis dahin nur in der Grammatik
                ign.append("tools.defer_loading")
                deferred.append({"type": "function", "function": fn})
                continue
            tools.append({"type": "function", "function": fn})
        tools = tools or None
    tcb = body.get("tool_choice") or {}
    tc = tcb.get("type", "auto")
    force = None
    if tc == "none":
        tools = None
    elif tc == "any" and tools:
        force = []
    elif tc == "tool" and tools:
        force = [tcb.get("name")]
    elif tc != "auto":
        raise ApiError(f"tool_choice {tc} is not supported")
    th = body.get("thinking") or {}
    thinking = th.get("type") in ("enabled", "adaptive")
    tb = _budget(th.get("budget_tokens") if thinking and th.get("type") == "enabled" else None,
                 "thinking.budget_tokens")       # TOB-32: wirkt als Denk-Budget (vorher ignoriert)
    if tb is None:
        tb = _budget(body.get("thinking_budget"), "thinking_budget")
    an_raw_effort = (body.get("output_config") or {}).get("effort") or th.get("effort")
    an_effort: str | None = None
    if not thinking:
        an_effort = EFFORT_OFF
    elif isinstance(an_raw_effort, str):
        if an_raw_effort in ("none", "off"):
            # Off-Aliase vor der Vorlagenprüfung auflösen (Flash-Next/Bonsai lehnt "none" bei enable_thinking=True ab)
            thinking = False
            an_effort = EFFORT_OFF
        else:
            mapped = EFFORT_TEMPLATE.get(an_raw_effort, an_raw_effort)
            if EFFORT_OFF is not None and mapped == EFFORT_OFF:
                thinking = False
                an_effort = EFFORT_OFF
            else:
                an_effort = mapped
    elif EFFORT_OFF is not None:
        an_effort = EFFORT_DEFAULT
    if an_effort is not None and (an_effort not in _effort_supported() or (thinking and an_effort == "none")):
        # TOB-89: unbekannte Stufe nicht in die Vorlage geben (sonst jinja2-Fehler -> 500); Standard der Vorlage gilt
        an_effort = EFFORT_DEFAULT if EFFORT_OFF is not None else None
    if tb is None and thinking and isinstance(an_raw_effort, str) and an_raw_effort in EFFORT_BUDGET:
        tb = EFFORT_BUDGET[an_raw_effort]
    ign = sorted(set(ign))
    return Req("anthropic", out, tools, thinking, an_effort, {}, int(body.get("max_tokens") or 1),
               list(body.get("stop_sequences") or []), bool(body.get("stream")), True, ign,
               sampling.resolve(body, thinking), hints=_hints(body),
               parallel=not (body.get("tool_choice") or {}).get("disable_parallel_tool_use"),
               prediction=_prediction(body), force=force, structured=_structured_anthropic(body, tools),
               prefill=prefill, thinking_budget=tb, penalties=sampling.greedy_penalties(body),
               ban_scripts=_ban_scripts(body), deferred_tools=deferred or None, cache_breaks=cbreaks,
               loop_t=loop_t_of(body, an_raw_effort))


def _referenced_tools(obj) -> set:
    """Namen aus tool_reference-Blöcken (Ergebnis der Werkzeugsuche) irgendwo im Verlauf: diese zurückgestellten
    Werkzeuge sind geladen und gehören wie in der Anthropic-API in die Werkzeugliste."""
    out, stack = set(), [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if o.get("type") == "tool_reference" and isinstance(o.get("tool_name"), str):
                out.add(o["tool_name"])
            stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
        elif isinstance(o, list):
            stack.extend(x for x in o if isinstance(x, (dict, list)))
    return out


def _schema_ok(schema) -> dict:
    import tool_format
    if not isinstance(schema, dict):
        raise ApiError("json_schema: the schema must be an object")
    try:
        text = tool_format.format_gbnf(schema)     # Schema-Konverter des Forks; Fehler wie dort -> 400
    except tool_format.SchemaError as e:
        raise ApiError("JSON schema conversion failed: " + str(e)[:300])
    _gbnf_ok(text)
    return {"schema": schema}


def _gbnf_ok(text: str):
    """Lädt der Fork die Grammatik nicht (Syntax, Linksrekursion), meldet er 400 „failed to parse grammar“."""
    import tool_format
    try:
        tool_format.Grammar(text)
    except (ValueError, IndexError, AttributeError, RecursionError) as e:
        raise ApiError("Failed to initialize samplers: failed to parse grammar (" + str(e)[:200] + ")")


def _structured_openai(body: dict, tools) -> dict | None:
    """OpenAI response_format (json_object / json_schema inkl. strict) und die Felder des llama.cpp-Servers
    `json_schema` und `grammar`. Wie im Fork: json_object ohne Schema ergibt keine Grammatik (leeres Schema), mit
    Tools ist eine eigene Grammatik nicht erlaubt."""
    rf = body.get("response_format") or {}
    t = rf.get("type", "text") if isinstance(rf, dict) else "text"
    if t not in ("text", "json_object", "json_schema"):
        raise ApiError(f"response_format {t} is not supported")
    schema = None
    if t == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema")
    elif t == "json_object":
        schema = rf.get("schema") or None
    if body.get("json_schema") is not None:
        schema = body["json_schema"]
    if body.get("grammar"):
        if tools:
            raise ApiError("Cannot use custom grammar constraints with tools.")
        if not isinstance(body["grammar"], str):
            raise ApiError("grammar must be GBNF text")
        _gbnf_ok(body["grammar"])
        return {"grammar": body["grammar"]}
    return _schema_ok(schema) if schema else None


def _structured_anthropic(body: dict, tools) -> dict | None:
    """Anthropic Structured Outputs: output_format {"type": "json_schema", "schema": …} (sinngemäß wie OpenAI); neuere
    Form output_config.format (Claude Code 2.1.304: Sitzungstitel {title}, L35)."""
    of = body.get("output_format") or (body.get("output_config") or {}).get("format") or {}
    if not of:
        return None
    if of.get("type") != "json_schema" or not of.get("schema"):
        raise ApiError(f"output_format {of.get('type')} is not supported (only json_schema)")
    return _schema_ok(of["schema"])


def _prediction(body: dict) -> str | None:
    """OpenAI Predicted Outputs {"type": "content", "content": str | [{"type": "text", "text"}]}. Für /v1/messages
    dasselbe Feld `prediction` (eigene Erweiterung). Geht nur in den Entwurf, nie in den Prompt."""
    pr = body.get("prediction")
    if not isinstance(pr, dict) or pr.get("type", "content") != "content":
        return None
    c = pr.get("content")
    if isinstance(c, list):
        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c if isinstance(c, str) and c else None


def _hints(body: dict) -> dict | None:
    """tobu_hints (L33 Teil D, Erweiterung von `tobu pi`): {"files", "recent", "diff", "mentioned": [relative Pfade]}.
    Nur Listen von Strings werden übernommen (begrenzt); falsche Form = ignorieren (die Hinweise sind nur Entwürfe)."""
    h = body.get("tobu_hints")
    if not isinstance(h, dict):
        return None
    out = {}
    for k, n in (("files", 2000), ("recent", 20), ("diff", 50), ("mentioned", 20)):
        v = h.get(k)
        if isinstance(v, list):
            out[k] = [x for x in v[:n] if isinstance(x, str) and 0 < len(x) < 512]
    return out or None


# ------------------------------------------------------------------------------------------- Tokens -> Ereignisse
class Detok:
    """Inkrementelles Dekodieren (byte-level BPE): Stücke erst ausgeben, wenn sie nicht mitten in einem UTF-8-Zeichen
    enden. decode(a + b) == decode(a) + decode(b), sobald a auf einer Zeichengrenze endet."""

    def __init__(self, tok, skip: set[int]):
        self.tok, self.skip = tok, skip
        self.pend: list[int] = []

    def feed(self, ids: list[int]) -> str:
        self.pend += [t for t in ids if t not in self.skip]
        s = self.tok.decode(self.pend) if self.pend else ""
        if s.endswith("�"):
            return ""
        self.pend = []
        return s

    def flush(self) -> str:
        s = self.tok.decode(self.pend) if self.pend else ""
        self.pend = []
        return s


def _hold(buf: str, tags) -> int:
    """Länge des längsten Endes von buf, das Anfang eines der tags ist (zurückhalten, bis klar ist, ob es ein Tag wird)."""
    best = 0
    for tag in tags:
        for n in range(min(len(tag) - 1, len(buf)), best, -1):
            if buf.endswith(tag[:n]):
                best = n
                break
    return best


class StopFilter:
    """Stopp-Zeichenketten (OpenAI stop, Anthropic stop_sequences) im erzeugten Text: Text bis davor, dann Ende."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.buf = ""
        self.hit: str | None = None

    def feed(self, s: str) -> str:
        if not self.stops or self.hit is not None:
            return s if self.hit is None else ""
        self.buf += s
        first = None
        for st in self.stops:
            i = self.buf.find(st)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, st)
        if first:
            self.hit = first[1]
            out, self.buf = self.buf[: first[0]], ""
            return out
        k = _hold(self.buf, self.stops)
        out, self.buf = self.buf[: len(self.buf) - k], self.buf[len(self.buf) - k:]
        return out

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out if self.hit is None else ""


_CALL_OPEN = re.compile(r"<tool_call>\s*<function=([^>\n]+)>")
_PARAM_OPEN = re.compile(r"<parameter=([^>\n]+)>")
_ENDS = ("</parameter>", "</tool_call>", "</function>")


def _jstr(s: str) -> str:
    """JSON-Escape eines Stücks Zeichenkette (wie json.dumps, ensure_ascii=False, ohne Anführungszeichen). Das Escape
    wirkt je Zeichen, also gilt escape(a + b) == escape(a) + escape(b) – Grundlage des stückweisen Stroms."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


class _ArgStream:
    """Werkzeug-Argumente schon während des Decodierens (20.11.: opencode stand bei großen write/edit still).

    Liest den wachsenden Tool-Teil (Splitter.tbuf) im Qwen-Format <tool_call><function=N><parameter=K>…</parameter>
    und liefert ("tool_open", {i, id, name}) und ("tool_args", {i, s}) – Stücke von genau dem JSON, das am Ende
    json.dumps(input) ergibt (gleiche Reihenfolge, gleiches Escape). Regeln wie chat.TOOL_RE/PARAM_RE/OPEN_RE:
    Wert ohne ein führendes \n, Ende am ersten </parameter> (ohne ein \n davor), fehlt es, am Ende des Funktionskörpers.
    Gestreamt wird nur, was in jeder Lesart sicher zum Wert gehört; Nicht-Zeichenketten erst am Parameterende
    (json.loads wie Splitter._calls). Ungewöhnliches (doppelter Parameter, Text zwischen Parametern, Zeilenumbruch im
    Namen) friert den Strom dieses Aufrufs ein – den Rest schickt der Ausgabe-Teil am Ende aus dem fertigen Aufruf.
    Nur mit Werkzeug-Grammatik eingeschaltet (dort sind Reihenfolge und Form garantiert)."""

    def __init__(self, schemas: dict):
        self.schemas = schemas
        self.pos = 0                 # bis hierhin in tbuf verarbeitet
        self.calls: list[dict] = []  # je geöffnetem Aufruf: id, name, keys, frozen
        self.cur: dict | None = None
        self.phase = "seek"          # seek | call | value
        self.val: dict | None = None

    def _open_call(self, tbuf: str, ev: list) -> bool:
        m = _CALL_OPEN.search(tbuf, self.pos)
        if not m:
            return False
        c = {"i": len(self.calls), "id": uuid.uuid4().hex[:24], "name": m.group(1).strip(), "keys": [],
             "frozen": False, "body": m.end()}
        unknown = c["name"] not in self.schemas     # TOB-59: Name in keiner Liste -> Fehler am Ende, nichts streamen
        if tbuf[c["body"]: c["body"] + 1] == "\n":
            c["body"] += 1
        self.calls.append(c)
        self.cur, self.pos, self.phase = c, m.end(), "call"
        self.gap = c["body"]     # Ende des letzten Parameters (bzw. Körperanfang) für die OPEN_RE-Bedingung
        if unknown:
            c["frozen"] = True
        else:
            ev.append(("tool_open", {"i": c["i"], "id": c["id"], "name": c["name"]}))
        return True

    def _send(self, s: str, ev: list):
        if s and not self.cur["frozen"]:
            ev.append(("tool_args", {"i": self.cur["i"], "s": s}))

    def _key(self, k: str, ev: list):
        self._send(("{" if not self.cur["keys"] else ", ") + json.dumps(k, ensure_ascii=False) + ": ", ev)
        self.cur["keys"].append(k)

    def feed(self, tbuf: str) -> list:
        ev: list = []
        while True:
            if self.phase == "seek":
                if not self._open_call(tbuf, ev):
                    return ev
                continue
            if self.phase == "call":
                ip, ie = tbuf.find("<parameter=", self.pos), tbuf.find("</tool_call>", self.pos)
                if ie >= 0 and (ip < 0 or ie < ip):          # Aufruf zu Ende: weiter mit dem nächsten
                    self.pos, self.phase, self.cur = ie + len("</tool_call>"), "seek", None
                    continue
                if ip < 0:
                    return ev
                m = _PARAM_OPEN.match(tbuf, ip)
                if not m:
                    if "\n" in tbuf[ip:] or tbuf.find(">", ip) >= 0:   # kein gültiger Name: nicht mehr sicher
                        self.cur["frozen"] = True
                        self.pos = ip + 1
                        continue
                    return ev                                  # Name noch unvollständig
                k = m.group(1).strip()
                if tbuf[self.gap: ip].strip() or k in self.cur["keys"]:
                    self.cur["frozen"] = True              # Text zwischen Parametern / doppelt: Form nicht garantiert
                vs = m.end()
                if vs >= len(tbuf):
                    return ev                              # ob ein \n folgt, ist noch offen
                if tbuf[vs] == "\n":
                    vs += 1
                string = chat.is_strictly_string_param(self.schemas, self.cur["name"], k)
                self.val = {"k": k, "start": vs, "sent": vs, "scan": vs, "string": string}
                if string:
                    self._key(k, ev)
                    self._send('"', ev)
                self.pos, self.phase = vs, "value"
                continue
            # Wert: erstes Ende suchen (</parameter>; sonst Körperende über </function>\s*</tool_call> oder </tool_call>)
            v = self.val
            end = None
            j = v["scan"]
            while True:
                hits = [(tbuf.find(t, j), t) for t in _ENDS]
                hits = [(i, t) for i, t in hits if i >= 0]
                if not hits:
                    break
                i, t = min(hits)
                if t == "</parameter>":
                    end, after = i, i + len(t)
                    break
                if t == "</tool_call>":
                    end, after = i, i                      # Körperende; der Aufruf endet dort (Phase call findet es)
                    break
                rest = tbuf[i + len(t):]                    # </function>: nur Körperende, wenn \s*</tool_call> folgt
                st = rest.lstrip()
                if st.startswith("</tool_call>"):
                    end, after = i, i
                    break
                if not st or "</tool_call>".startswith(st):
                    v["scan"] = max(v["scan"], i - 16)
                    return self._partial(tbuf, i, ev)      # noch offen: bis vor </function> sicher
                j = i + 1                                   # Teil des Werts
            if end is None:
                v["scan"] = max(v["scan"], len(tbuf) - 16)
                hold = 0
                for t in _ENDS:                             # Ende des Puffers könnte ein Endmarker beginnen
                    for n in range(min(len(t) - 1, len(tbuf)), 0, -1):
                        if t.startswith(tbuf[-n:]):
                            hold = max(hold, n)
                            break
                return self._partial(tbuf, len(tbuf) - hold, ev)
            stop = end - 1 if end > v["start"] and tbuf[end - 1] == "\n" else end
            value = tbuf[v["start"]: stop]
            if v["string"]:
                self._send(_jstr(tbuf[v["sent"]: stop]), ev)
                self._send('"', ev)
            else:
                x = chat.coerce_param(value, self.schemas, self.cur["name"], v["k"], from_xml=True)
                self._key(v["k"], ev)
                self._send(json.dumps(x, ensure_ascii=False), ev)
            self.val, self.pos, self.phase, self.gap = None, after, "call", after

    def _partial(self, tbuf: str, upto: int, ev: list) -> list:
        """Zeichenkettenwert bis `upto` senden, ein \n am Ende zurückhalten (könnte das weggelassene vor dem Ende sein)."""
        v = self.val
        if v["string"]:
            upto = max(v["sent"], upto)
            if upto > v["sent"] and tbuf[upto - 1] == "\n":
                upto -= 1
            if upto > v["sent"]:
                self._send(_jstr(tbuf[v["sent"]: upto]), ev)
                v["sent"] = upto
        return ev


class RawSplitter:
    """Passthrough für rohe Completions (/v1/completions): kein <think>/<tool_call>-Parsing, kein \\n-Trimmen."""

    phase = ("text", None)
    malformed = None

    def feed(self, s: str) -> list:
        return [("text", s)] if s else []

    def finish(self) -> list:
        return []


class Splitter:
    """Modell-Ausgabe (Text ab dem Generierungs-Prompt) -> Ereignisse, gleiche Zerlegung wie chat.parse."""

    def __init__(self, tools: list[dict] | None, thinking: bool, stream_args: bool = False):
        self.tools = tools
        self.state = "think" if thinking else "text"
        self.buf = ""
        self.started = False        # im aktuellen Abschnitt schon Text ausgegeben (führende \n weg)
        self.pend_nl = ""           # zurückgehaltene \n am Abschnittsende (strip("\n"))
        self.at_start = True        # ganz am Anfang der Ausgabe: "<think>" wird entfernt (removeprefix)
        self.tbuf, self.tdone, self.xml_done = "", 0, 0
        self.schemas = chat._tool_schemas(tools)
        self.names = set(self.schemas)
        self.required = chat._required(tools)
        self.missing: list[str] = []          # "Werkzeug.Parameter" fehlender Pflichtfelder
        self.args = _ArgStream(self.schemas) if (stream_args and tools) else None   # Argumente im Strom

    def _emit(self, kind: str, s: str, ev: list):
        if not s:
            return
        if not self.started:
            s = s.lstrip("\n")
            if not s:
                return
            self.started = True
        body = s.rstrip("\n")
        if body:
            ev.append((kind, self.pend_nl + body))
            self.pend_nl = s[len(body):]
        else:
            self.pend_nl += s

    def _section(self, state: str):
        self.state, self.started, self.pend_nl = state, False, ""

    def _calls(self, final: bool, ev: list):
        ms = list(chat.ANY_TOOL_RE.finditer(self.tbuf))
        for m in ms[self.tdone:]:
            body = m.group(1)
            xm = chat._XML_BODY_RE.match(body)
            if xm:
                name, args = xm.group(1).strip(), {}
                for k, v in chat.params(xm.group(2)):
                    if self.args is not None and k in args:
                        # doppelter Parameter (die Grammatik erlaubt optionale mehrfach): im Strom gilt der erste – der
                        # Client hat ihn schon; ohne Strom wie bisher der letzte
                        continue
                    args[k] = chat.coerce_param(v, self.schemas, name, k, from_xml=True)
                op = self.args.calls[self.xml_done] if (self.args is not None and self.xml_done < len(self.args.calls)) else None
                self.xml_done += 1
            else:
                jp = chat.parse_json_tool_body(body)
                if jp is None:
                    continue
                name, raw_args = jp
                args = chat.coerce_args(raw_args, self.schemas, name, from_xml=False)
                op = None
            self.missing += [f"{name}.{k}" for k in self.required.get(name, []) if k not in args]
            ev.append(("tool", {"id": op["id"] if op else uuid.uuid4().hex[:24], "name": name, "input": args,
                                **({"streamed": op["i"]} if op else {})}))
        self.tdone = len(ms)

    def feed(self, s: str) -> list:
        ev: list = []
        self.buf += s
        while True:
            if self.state == "think":
                if self.at_start:
                    if len(self.buf) < 7 and "<think>".startswith(self.buf):
                        return ev
                    self.buf = self.buf.removeprefix("<think>")
                    self.at_start = False
                tag = "</think>"
            elif self.state == "text":
                self.at_start = False
                if not self.tools:
                    self._emit("text", self.buf, ev)
                    self.buf = ""
                    return ev
                tag = "<tool_call>"
            else:
                self.tbuf += self.buf
                self.buf = ""
                if self.args is not None:
                    ev += self.args.feed(self.tbuf)
                self._calls(False, ev)
                return ev
            i = self.buf.find(tag)
            if self.state == "think" and self.tools:         # wie der Fork: <tool_call> beendet das Denken auch
                j = self.buf.find("<tool_call>")
                if j >= 0 and (i < 0 or j < i):
                    self._emit("think", self.buf[:j], ev)
                    self.buf = self.buf[j:]
                    self._section("tools")
                    continue
            if i >= 0:
                self._emit(self.state, self.buf[:i], ev)
                if self.state == "think":
                    self.buf = self.buf[i + len(tag):]
                    self._section("text")
                else:
                    self.buf = self.buf[i:]
                    self._section("tools")
                continue
            k = _hold(self.buf, [tag, "<tool_call>"] if (self.state == "think" and self.tools) else [tag])
            self._emit(self.state, self.buf[: len(self.buf) - k], ev)
            self.buf = self.buf[len(self.buf) - k:]
            return ev

    def finish(self) -> list:
        ev: list = []
        if self.state == "think" and self.at_start:
            self.buf = self.buf.removeprefix("<think>")
        if self.state in ("think", "text"):
            self._emit(self.state, self.buf, ev)
        else:
            self.tbuf += self.buf
            if self.args is not None:
                ev += self.args.feed(self.tbuf)
            self._calls(True, ev)
        self.buf = ""
        return ev

    @property
    def phase(self) -> tuple[str, str | None]:
        """Laufende Phase für /tobu/metrics: think | text | tool (+ Name des Werkzeugs, sobald bekannt)."""
        if self.state != "tools":
            return self.state, None
        cur = self.args.cur if self.args is not None else None
        if cur is None:                          # ohne Argument-Strom: letzter <function=…>-Kopf (je Runde, nicht je Token)
            i = self.tbuf.rfind("<function=")
            j = self.tbuf.find(">", i) if i >= 0 else -1
            return "tool", (self.tbuf[i + 10: j].strip() if j > i >= 0 else None)
        return "tool", cur["name"]

    @property
    def malformed(self) -> str | None:
        """Tool-Teil, der kein vollständiger Aufruf ist (oder ein unbekanntes Tool) -> Fehlermeldung."""
        if self.state != "tools":
            return None
        complete = 0
        heads = [m.group(1).strip() for m in _CALL_OPEN.finditer(self.tbuf)]
        for m in chat.ANY_TOOL_RE.finditer(self.tbuf):
            body = m.group(1)
            if chat._XML_BODY_RE.match(body):
                complete += 1
            else:
                jp = chat.parse_json_tool_body(body)
                if jp is not None:
                    complete += 1
                    heads.append(jp[0])
        # TOB-59: auch Aufruf-Köpfe ohne vollständigen Aufruf – der Ausweg der Werkzeug-Grammatik beendet die Ausgabe
        # nach dem Kopf eines Namens in keiner Liste; das ist ein unbekanntes Werkzeug, kein „kaputter“ Aufruf
        unknown = [n for n in heads if n not in self.names]
        if unknown:
            return f"model called an unknown tool: {unknown[0]} (not in tools)"
        if not complete:
            return "model output contains <tool_call> but no complete call"
        if self.missing:
            return "tool call without required parameter: " + ", ".join(self.missing)
        return None


# -------------------------------------------------------------------------------------------------- Ausgaben
STREAM_MISMATCH = [0]     # Zähler: gestreamte Argumente waren kein Präfix des fertigen Aufrufs (darf nie vorkommen)


def _rest(sent: str, call: dict) -> str:
    """Rest der Argumente nach dem schon gestreamten Teil. Der Strom liefert per Bauart ein Präfix von json.dumps(input);
    wäre er es nicht, kann ein Client die Stücke nicht mehr zu gültigem JSON zusammensetzen – dann gezählt und
    gemeldet (Tests prüfen, dass das nie passiert)."""
    full = json.dumps(call["input"], ensure_ascii=False)
    if full.startswith(sent):
        return full[len(sent):]
    STREAM_MISMATCH[0] += 1
    print(f"Werkzeug-Strom: Argumente weichen ab ({len(sent)} gesendet, Aufruf {call.get('name')})", flush=True)
    return ""


def _sse(obj: dict, event: str | None = None) -> bytes:
    head = f"event: {event}\n".encode() if event else b""
    return head + b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


@dataclass
class Done:
    finish: str                  # stop | length | tool_calls | stop_sequence
    stop_sequence: str | None
    prompt_n: int
    cached: int
    completion_n: int
    timings: dict
    tobu: dict
    reasoning_n: int | None = None    # TOB-32: Tokens im Denkblock (None = Denken aus)


class OpenAIOut:
    keepalive = b": keepalive\n\n"

    def __init__(self, model: str, req: Req):
        self.model, self.req = model, req
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.reasoning, self.content, self.calls = [], [], []

    def _chunk(self, delta: dict, finish=None, extra=None) -> bytes:
        d = {"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if extra:
            d.update(extra)
        return _sse(d)

    @staticmethod
    def usage(d: Done) -> dict:
        u = {"prompt_tokens": d.prompt_n, "completion_tokens": d.completion_n,
             "total_tokens": d.prompt_n + d.completion_n, "prompt_tokens_details": {"cached_tokens": d.cached}}
        if d.reasoning_n is not None:            # TOB-32: wie OpenAI (completion_tokens_details.reasoning_tokens)
            u["completion_tokens_details"] = {"reasoning_tokens": d.reasoning_n}
        if (d.tobu or {}).get("usage_tobu"):     # Kennzahlen je Anfrage (tobu-link/opencode-Fußzeile), Zusatzfeld
            u["tobu"] = d.tobu["usage_tobu"]
        return u

    @staticmethod
    def finish(d: Done) -> str:
        return "stop" if d.finish == "stop_sequence" else d.finish

    def call(self, c: dict) -> dict:
        return {"id": "call_" + c["id"], "type": "function",
                "function": {"name": c["name"], "arguments": json.dumps(c["input"], ensure_ascii=False)}}

    # Stream
    def start(self, info: dict) -> bytes:
        return self._chunk({"role": "assistant", "content": ""})

    def event(self, kind: str, x) -> bytes:
        if kind == "think":
            self.reasoning.append(x)
            return self._chunk({"reasoning_content": x})
        if kind == "text":
            self.content.append(x)
            return self._chunk({"content": x})
        if kind == "tool_open":                  # Argumente im Strom: Aufruf ankündigen, dann Stücke
            self.sent = getattr(self, "sent", {})
            self.sent[x["i"]] = ""
            return self._chunk({"tool_calls": [{"index": x["i"], "id": "call_" + x["id"], "type": "function",
                                                "function": {"name": x["name"], "arguments": ""}}]})
        if kind == "tool_args":
            self.sent[x["i"]] += x["s"]
            return self._chunk({"tool_calls": [{"index": x["i"], "function": {"arguments": x["s"]}}]})
        i = len(self.calls)
        self.calls.append(x)
        if "streamed" in x and x["streamed"] in getattr(self, "sent", {}):
            rest = _rest(self.sent.pop(x["streamed"]), x)
            return self._chunk({"tool_calls": [{"index": x["streamed"], "function": {"arguments": rest}}]}) if rest \
                else b""
        return self._chunk({"tool_calls": [{"index": i, **self.call(x)}]})

    def end(self, d: Done) -> bytes:
        out = self._chunk({}, self.finish(d), {"usage": self.usage(d), "timings": d.timings, "tobu": d.tobu})
        if self.req.include_usage:
            out += _sse({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                         "model": self.model, "choices": [], "usage": self.usage(d)})
        return out + b"data: [DONE]\n\n"

    def error(self, e: ApiError) -> bytes:
        return _sse({"error": {"message": str(e), "type": e.kind}}) + b"data: [DONE]\n\n"

    # Nicht-Stream: dieselben Ereignisse, zusammengesetzt
    def body(self, d: Done) -> dict:
        msg = {"role": "assistant", "content": "".join(self.content) or None,
               "reasoning_content": "".join(self.reasoning) or None}
        if self.calls:
            msg["tool_calls"] = [self.call(c) for c in self.calls]
        return {"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                "choices": [{"index": 0, "message": msg, "finish_reason": self.finish(d)}],
                "usage": self.usage(d), "timings": d.timings, "tobu": d.tobu}

    @staticmethod
    def error_body(e: ApiError) -> dict:
        return {"error": {"message": str(e), "type": e.kind}}


class OpenAICompletionOut:
    """OpenAI Legacy Text Completions (POST /v1/completions, object='text_completion')."""

    keepalive = b": keepalive\n\n"

    def __init__(self, model: str, req: Req):
        self.model, self.req = model, req
        self.id = "cmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.content: list[str] = []

    def _chunk(self, text: str, finish=None, extra=None) -> bytes:
        d = {"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
             "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}]}
        if extra:
            d.update(extra)
        return _sse(d)

    def start(self, info: dict) -> bytes:
        return b""

    def event(self, kind: str, x) -> bytes:
        if kind == "text":
            self.content.append(x)
            return self._chunk(x)
        return b""

    def end(self, d: Done) -> bytes:
        out = self._chunk("", OpenAIOut.finish(d), {"usage": OpenAIOut.usage(d), "timings": d.timings, "tobu": d.tobu})
        if self.req.include_usage:
            out += _sse({"id": self.id, "object": "text_completion", "created": self.created,
                         "model": self.model, "choices": [], "usage": OpenAIOut.usage(d)})
        return out + b"data: [DONE]\n\n"

    def error(self, e: ApiError) -> bytes:
        return _sse({"error": {"message": str(e), "type": e.kind}}) + b"data: [DONE]\n\n"

    def body(self, d: Done) -> dict:
        return {"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
                "choices": [{"text": "".join(self.content), "index": 0, "logprobs": None,
                             "finish_reason": OpenAIOut.finish(d)}],
                "usage": OpenAIOut.usage(d), "timings": d.timings, "tobu": d.tobu}

    @staticmethod
    def error_body(e: ApiError) -> dict:
        return {"error": {"message": str(e), "type": e.kind}}


class AnthropicOut:
    keepalive = _sse({"type": "ping"}, "ping")

    def __init__(self, model: str, req: Req):
        self.model, self.req = model, req
        self.id = "msg_" + uuid.uuid4().hex[:24]
        self.blocks: list[dict] = []
        self.open: str | None = None          # Typ des offenen Blocks im Stream
        self.request_id: str | None = None    # TOB-12: auch im Fehler-Ereignis des Streams

    @staticmethod
    def usage(d: Done | None, info: dict | None = None) -> dict:
        p, c = (d.prompt_n, d.cached) if d else (info["prompt_n"], info["cached"])
        u = {"input_tokens": p - c, "cache_creation_input_tokens": 0, "cache_read_input_tokens": c,
             "output_tokens": d.completion_n if d else 1}
        if d is not None and (d.tobu or {}).get("usage_tobu"):     # Kennzahlen je Anfrage (Zusatzfeld)
            u["tobu"] = d.tobu["usage_tobu"]
        return u

    @staticmethod
    def stop_reason(d: Done) -> str:
        return {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use",
                "stop_sequence": "stop_sequence"}[d.finish]

    def _msg(self) -> dict:
        return {"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
                "stop_reason": None, "stop_sequence": None}

    def _close(self) -> bytes:
        if self.open is None:
            return b""
        i = len(self.blocks) - 1
        out = b""
        if self.open == "thinking":           # wie Anthropic: signature_delta vor dem Ende (tobu signiert nicht: "")
            out = _sse({"type": "content_block_delta", "index": i,
                        "delta": {"type": "signature_delta", "signature": self.blocks[i]["signature"]}},
                       "content_block_delta")
        self.open = None
        return out + _sse({"type": "content_block_stop", "index": i}, "content_block_stop")

    # Stream
    def start(self, info: dict) -> bytes:
        return _sse({"type": "message_start", "message": {**self._msg(), "usage": self.usage(None, info)}},
                    "message_start")

    def event(self, kind: str, x) -> bytes:
        out = b""
        if kind in ("think", "text"):
            t = "thinking" if kind == "think" else "text"
            if self.open != t:
                out += self._close()
                self.blocks.append({"type": t, t: ""} if t == "text" else {"type": t, t: "", "signature": ""})
                self.open = t
                out += _sse({"type": "content_block_start", "index": len(self.blocks) - 1,
                             "content_block": dict(self.blocks[-1])}, "content_block_start")
            self.blocks[-1][t] += x
            out += _sse({"type": "content_block_delta", "index": len(self.blocks) - 1,
                         "delta": {"type": t + "_delta", t: x}}, "content_block_delta")
            return out
        if kind == "tool_open":                  # Argumente im Strom: tool_use-Block öffnen, dann input_json_delta
            out += self._close()
            self.blocks.append({"type": "tool_use", "id": "toolu_" + x["id"], "name": x["name"], "input": {}})
            self.open = "tool_use"
            self.sent = getattr(self, "sent", {})
            self.sent[x["i"]] = (len(self.blocks) - 1, "")
            return out + _sse({"type": "content_block_start", "index": len(self.blocks) - 1,
                               "content_block": {"type": "tool_use", "id": "toolu_" + x["id"], "name": x["name"],
                                                 "input": {}}}, "content_block_start")
        if kind == "tool_args":
            bi, sent = self.sent[x["i"]]
            self.sent[x["i"]] = (bi, sent + x["s"])
            return _sse({"type": "content_block_delta", "index": bi,
                         "delta": {"type": "input_json_delta", "partial_json": x["s"]}}, "content_block_delta")
        if "streamed" in x and x["streamed"] in getattr(self, "sent", {}):
            bi, sent = self.sent.pop(x["streamed"])
            self.blocks[bi]["input"] = x["input"]
            rest = _rest(sent, x)
            if rest:
                out += _sse({"type": "content_block_delta", "index": bi,
                             "delta": {"type": "input_json_delta", "partial_json": rest}}, "content_block_delta")
            return out + self._close()
        out += self._close()
        blk = {"type": "tool_use", "id": "toolu_" + x["id"], "name": x["name"], "input": x["input"]}
        self.blocks.append(blk)
        i = len(self.blocks) - 1
        out += _sse({"type": "content_block_start", "index": i,
                     "content_block": {"type": "tool_use", "id": blk["id"], "name": blk["name"], "input": {}}},
                    "content_block_start")
        out += _sse({"type": "content_block_delta", "index": i,
                     "delta": {"type": "input_json_delta", "partial_json": json.dumps(x["input"], ensure_ascii=False)}},
                    "content_block_delta")
        out += _sse({"type": "content_block_stop", "index": i}, "content_block_stop")
        return out

    def end(self, d: Done) -> bytes:
        out = self._close()
        out += _sse({"type": "message_delta", "delta": {"stop_reason": self.stop_reason(d), "stop_sequence": d.stop_sequence},
                     "usage": self.usage(d), "tobu": d.tobu}, "message_delta")
        return out + _sse({"type": "message_stop"}, "message_stop")

    def error(self, e: ApiError) -> bytes:
        return _sse(self.error_body(e, self.request_id), "error")

    def body(self, d: Done) -> dict:
        return {**self._msg(), "content": self.blocks, "stop_reason": self.stop_reason(d),
                "stop_sequence": d.stop_sequence, "usage": self.usage(d), "tobu": d.tobu}

    @staticmethod
    def error_body(e: ApiError, request_id: str | None = None) -> dict:
        """Fehlertyp aus der Anthropic-Liste (eigene Typen wie tool_call_error -> nach Status, sonst api_error)."""
        kind = e.kind if e.kind in AN_ERRORS else AN_STATUS.get(e.status, "api_error")
        d = {"type": "error", "error": {"type": kind, "message": str(e)}}
        if request_id:
            d["request_id"] = request_id
        return d
