"""Exact NemoChonk-Nano chat template renderer, Anthropic<->OpenAI adapter, and token-ID stream parser.

Matches the GGUF tokenizer.chat_template verbatim:
  <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
  [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
  [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
  [INST]...[/INST]
  [THINK]...[/THINK]text[TOOL_CALLS]name[ARGS]{...}</s>
  [TOOL_RESULTS]...[/TOOL_RESULTS]
"""
from __future__ import annotations

import base64
import json
import secrets
import string
from dataclasses import dataclass, field
from typing import Any, Callable

from tekken_tok import TekkenTokenizer, Utf8StreamDecoder

# Exact NemoChonk GGUF control token IDs
TOK_BOS = 1
TOK_EOS = 2
TOK_INST = 3
TOK_INST_END = 4
TOK_AVAIL_TOOLS = 5
TOK_AVAIL_TOOLS_END = 6
TOK_TOOL_RESULTS = 7
TOK_TOOL_RESULTS_END = 8
TOK_TOOL_CALLS = 9
TOK_IMG = 10
TOK_IMG_BREAK = 12
TOK_IMG_END = 13
TOK_SYSTEM = 17
TOK_SYSTEM_END = 18
TOK_ARGS = 32
TOK_CALL_ID = 33
TOK_THINK = 34
TOK_THINK_END = 35
TOK_MODEL_SETTINGS = 36
TOK_MODEL_SETTINGS_END = 37

IMAGE_OMITTED_TEXT = "[image omitted: this model has no vision encoder]"
IMAGE_UNREADABLE_TEXT = "[image omitted: unsupported or unreadable image data]"
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def _decode_image_part(part: dict[str, Any]) -> bytes | None:
    """Extract raw image bytes from OpenAI image_url (data:...;base64,...) or Anthropic image (source.base64)."""
    ptype = part.get("type", "")
    b64_data: str | None = None
    if ptype == "image_url":
        iu = part.get("image_url")
        url = iu.get("url", "") if isinstance(iu, dict) else (iu if isinstance(iu, str) else "")
        if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
            b64_data = url.split(";base64,", 1)[1]
    elif ptype == "image":
        src = part.get("source")
        if isinstance(src, dict) and src.get("type") == "base64" and isinstance(src.get("data"), str):
            b64_data = src["data"]
        elif isinstance(part.get("data"), str):
            b64_data = part["data"]
        elif isinstance(part.get("image_url"), dict):
            url = part["image_url"].get("url", "")
            if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                b64_data = url.split(";base64,", 1)[1]
    if not b64_data:
        return None
    # Rough pre-check before base64 decode
    if len(b64_data) > (MAX_IMAGE_BYTES * 4 // 3) + 64:
        return None
    try:
        raw = base64.b64decode(b64_data, validate=False)
    except Exception:
        return None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        return None
    return raw


def make_vision_token_ids(img_id: int, n_vis: int) -> list[int]:
    """Synthetic negative token IDs for cached vision embeddings followed by [IMG_END] (13)."""
    base = int(img_id) << 16
    ids = [-((base | k) + 1) for k in range(int(n_vis))]
    ids.append(TOK_IMG_END)
    return ids

_ALNUM = string.ascii_letters + string.digits


def make_call_id() -> str:
    return "call_" + "".join(secrets.choice(_ALNUM) for _ in range(9))


def _render_content(msg: dict[str, Any], state: dict[str, Any], allow_vision: bool = False) -> str:
    sep = "\n\n" if state["text"] else ""
    content = msg.get("content")
    role = msg.get("role", "")
    parts_out: list[str] = []
    if isinstance(content, str) and content:
        parts_out.append(sep + content)
        state["text"] = True
    elif isinstance(content, list):
        cur_sep = sep
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "text":
                txt = part.get("text", "")
                if txt:
                    parts_out.append(cur_sep + txt)
                    cur_sep = ""
                    state["text"] = True
            elif ptype in ("image", "image_url") and role in ("user", "tool"):
                if allow_vision:
                    parts_out.append("[IMG]")
                    cur_sep = ""
                    state["text"] = False
                else:
                    parts_out.append(cur_sep + IMAGE_OMITTED_TEXT)
                    cur_sep = ""
                    state["text"] = True
            elif ptype == "thinking" and role == "assistant":
                thinking = part.get("thinking", "")
                parts_out.append("[THINK]" + thinking)
                cur_sep = ""
                state["text"] = False
                if part.get("closed", True):
                    parts_out.append("[/THINK]")
    return "".join(parts_out)


def _emit_content_segments(
    segs: list[int | str],
    msg: dict[str, Any],
    state: dict[str, Any],
    allow_vision: bool = False,
    image_encoder: Callable[[bytes], tuple[int, int] | None] | None = None,
) -> None:
    """Append structured (token_id | plain_text) segments so untrusted text never parses as control tokens."""
    sep = "\n\n" if state["text"] else ""
    content = msg.get("content")
    role = msg.get("role", "")
    if isinstance(content, str) and content:
        segs.append(sep + content)
        state["text"] = True
    elif isinstance(content, list):
        cur_sep = sep
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "text":
                txt = part.get("text", "")
                if txt:
                    segs.append(cur_sep + txt)
                    cur_sep = ""
                    state["text"] = True
            elif ptype in ("image", "image_url") and role in ("user", "tool"):
                if image_encoder is not None:
                    raw = _decode_image_part(part)
                    enc = image_encoder(raw) if raw is not None else None
                    if enc is not None and enc[1] > 0:
                        segs.extend(make_vision_token_ids(enc[0], enc[1]))
                        cur_sep = ""
                        state["text"] = False
                    else:
                        segs.append(cur_sep + IMAGE_UNREADABLE_TEXT)
                        cur_sep = ""
                        state["text"] = True
                elif allow_vision:
                    segs.append(TOK_IMG)
                    cur_sep = ""
                    state["text"] = False
                else:
                    segs.append(cur_sep + IMAGE_OMITTED_TEXT)
                    cur_sep = ""
                    state["text"] = True
            elif ptype == "thinking" and role == "assistant":
                thinking = part.get("thinking", "")
                segs.append(TOK_THINK)
                if thinking:
                    segs.append(thinking)
                cur_sep = ""
                state["text"] = False
                if part.get("closed", True):
                    segs.append(TOK_THINK_END)


NO_THINK_EFFORTS = ("none", "off", "minimal")


def _resolve_effort(reasoning_effort: Any) -> tuple[str, bool]:
    """(effort for [MODEL_SETTINGS], no_think). The chat template only knows low/high/max and has no off switch:
    none/off/minimal keep the default settings (shared system prefix cache) and prefill an empty [THINK][/THINK]."""
    e = str(reasoning_effort or "high").lower().strip()
    if e in NO_THINK_EFFORTS:
        return "high", True
    return (e if e in ("low", "high", "max") else "high"), False


def _needs_empty_think(msg: dict[str, Any]) -> bool:
    """Assistant turn without reasoning: in no-think mode it was generated after an empty think block, so history
    repeats the block (otherwise the prefix cache misses on every follow-up turn)."""
    if msg.get("reasoning_content"):
        return False
    c = msg.get("content")
    return not (isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "thinking" for x in c))


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        nm = dict(m)
        nm["role"] = role
        out.append(nm)
    return out


def format_nemochonk_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "high",
    json_schema: dict[str, Any] | None = None,
    allow_vision: bool = False,
) -> tuple[str, int]:
    """Render exact NemoChonk GGUF chat template.

    Returns (rendered_prompt_without_leading_bos, prefix_checkpoint_char_offset).
    Caller encodes with add_bos=True (matching `{{- bos_token -}}` in the GGUF template).
    prefix_checkpoint_char_offset marks the end of [SYSTEM_PROMPT]+[AVAILABLE_TOOLS]+[MODEL_SETTINGS]
    so the prefix cache can snapshot the shared agent system+tools preamble on Turn 1.
    """
    msgs = _normalize_messages(messages)
    effort, no_think = _resolve_effort(reasoning_effort)

    chunks: list[str] = []
    first_user = True
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    state = {"text": False}
    prefix_ckpt_chars = 0

    def emit_preamble():
        nonlocal prefix_ckpt_chars
        if tools:
            chunks.append("[AVAILABLE_TOOLS][")
            for idx, tool in enumerate(tools):
                fn = tool.get("function", tool) if isinstance(tool, dict) else {}
                spec = {
                    "name": fn.get("name", ""),
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                }
                chunks.append(json.dumps({"type": "function", "function": spec}, ensure_ascii=False))
                if idx + 1 < len(tools):
                    chunks.append(", ")
            chunks.append("][/AVAILABLE_TOOLS]")
        settings: dict[str, Any] = {}
        if json_schema is not None:
            settings["json_schema"] = json_schema
        settings["reasoning_effort"] = effort
        chunks.append("[MODEL_SETTINGS]" + json.dumps(settings, ensure_ascii=False) + "[/MODEL_SETTINGS]")
        prefix_ckpt_chars = sum(len(c) for c in chunks)

    n = len(msgs)
    for i, msg in enumerate(msgs):
        role = msg["role"]
        first = (i == 0) or (msgs[i - 1]["role"] != role)
        last = (i == n - 1) or (msgs[i + 1]["role"] != role)
        if first or role == "system":
            state["text"] = False

        if role == "system":
            chunks.append("[SYSTEM_PROMPT]" + _render_content(msg, state, allow_vision=allow_vision) + "[/SYSTEM_PROMPT]")
        elif role == "user":
            if first_user:
                first_user = False
                emit_preamble()
            if first:
                chunks.append("[INST]")
            chunks.append(_render_content(msg, state, allow_vision=allow_vision))
            if last:
                chunks.append("[/INST]")
        elif role == "assistant":
            rc = msg.get("reasoning_content")
            if rc:
                chunks.append("[THINK]" + str(rc) + "[/THINK]")
                state["text"] = False
            elif no_think and first and _needs_empty_think(msg):
                chunks.append("[THINK][/THINK]")
            chunks.append(_render_content(msg, state, allow_vision=allow_vision))
            if first:
                calls = []
            calls = calls + list(msg.get("tool_calls") or [])
            if last:
                for call in calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments")
                    if args is None:
                        args_str = "{}"
                    elif isinstance(args, str):
                        args_str = args
                    else:
                        args_str = json.dumps(args, ensure_ascii=False)
                    chunks.append("[TOOL_CALLS]" + name + "[ARGS]" + args_str)
                if not msg.get("prefix"):
                    chunks.append("</s>")
        elif role == "tool":
            results.append(msg)
            if last:
                ids = [c.get("id") for c in calls if c.get("id")]
                emitted_indices: set[int] = set()
                for cid in ids:
                    for r_idx, res in enumerate(results):
                        if res.get("tool_call_id") == cid:
                            chunks.append("[TOOL_RESULTS]" + _render_content(res, {"text": False}, allow_vision=allow_vision) + "[/TOOL_RESULTS]")
                            emitted_indices.add(r_idx)
                for r_idx, res in enumerate(results):
                    if r_idx not in emitted_indices:
                        chunks.append("[TOOL_RESULTS]" + _render_content(res, {"text": False}, allow_vision=allow_vision) + "[/TOOL_RESULTS]")
                results = []
                calls = []

    if first_user:
        # Edge case: system-only prompt
        emit_preamble()
    if no_think and not (msgs and msgs[-1]["role"] == "assistant"):
        chunks.append("[THINK][/THINK]")

    return "".join(chunks), prefix_ckpt_chars


def encode_nemochonk_prompt(
    tok: TekkenTokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "high",
    json_schema: dict[str, Any] | None = None,
    allow_vision: bool = False,
    image_encoder: Callable[[bytes], tuple[int, int] | None] | None = None,
) -> tuple[list[int], int]:
    """Encode exact NemoChonk GGUF chat template safely by token ID.

    Structural control tokens are emitted directly by token ID while all user/assistant/tool/system
    text is encoded with parse_special=False, preventing literal strings like `</s>`, `[INST]`, or
    `[IMG]` in code/logs/tool outputs from turning into control tokens.
    """
    msgs = _normalize_messages(messages)
    effort, no_think = _resolve_effort(reasoning_effort)

    segs: list[int | str] = [TOK_BOS]
    first_user = True
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    state = {"text": False}
    ckpt_seg_idx = 0

    def emit_preamble():
        nonlocal ckpt_seg_idx
        if tools:
            segs.append(TOK_AVAIL_TOOLS)
            tparts = ["["]
            for idx, tool in enumerate(tools):
                fn = tool.get("function", tool) if isinstance(tool, dict) else {}
                spec = {
                    "name": fn.get("name", ""),
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                }
                tparts.append(json.dumps({"type": "function", "function": spec}, ensure_ascii=False))
                if idx + 1 < len(tools):
                    tparts.append(", ")
            tparts.append("]")
            segs.append("".join(tparts))
            segs.append(TOK_AVAIL_TOOLS_END)
        settings: dict[str, Any] = {}
        if json_schema is not None:
            settings["json_schema"] = json_schema
        settings["reasoning_effort"] = effort
        segs.append(TOK_MODEL_SETTINGS)
        segs.append(json.dumps(settings, ensure_ascii=False))
        segs.append(TOK_MODEL_SETTINGS_END)
        ckpt_seg_idx = len(segs)

    n = len(msgs)
    for i, msg in enumerate(msgs):
        role = msg["role"]
        first = (i == 0) or (msgs[i - 1]["role"] != role)
        last = (i == n - 1) or (msgs[i + 1]["role"] != role)
        if first or role == "system":
            state["text"] = False

        if role == "system":
            segs.append(TOK_SYSTEM)
            _emit_content_segments(segs, msg, state, allow_vision=allow_vision, image_encoder=image_encoder)
            segs.append(TOK_SYSTEM_END)
        elif role == "user":
            if first_user:
                first_user = False
                emit_preamble()
            if first:
                segs.append(TOK_INST)
            _emit_content_segments(segs, msg, state, allow_vision=allow_vision, image_encoder=image_encoder)
            if last:
                segs.append(TOK_INST_END)
        elif role == "assistant":
            rc = msg.get("reasoning_content")
            if rc:
                segs.append(TOK_THINK)
                segs.append(str(rc))
                segs.append(TOK_THINK_END)
                state["text"] = False
            elif no_think and first and _needs_empty_think(msg):
                segs.extend((TOK_THINK, TOK_THINK_END))
            _emit_content_segments(segs, msg, state, allow_vision=allow_vision, image_encoder=image_encoder)
            if first:
                calls = []
            calls = calls + list(msg.get("tool_calls") or [])
            if last:
                for call in calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments")
                    if args is None:
                        args_str = "{}"
                    elif isinstance(args, str):
                        args_str = args
                    else:
                        args_str = json.dumps(args, ensure_ascii=False)
                    segs.append(TOK_TOOL_CALLS)
                    if name:
                        segs.append(name)
                    segs.append(TOK_ARGS)
                    segs.append(args_str)
                if not msg.get("prefix"):
                    segs.append(TOK_EOS)
        elif role == "tool":
            results.append(msg)
            if last:
                ids = [c.get("id") for c in calls if c.get("id")]
                emitted_indices: set[int] = set()
                for cid in ids:
                    for r_idx, res in enumerate(results):
                        if res.get("tool_call_id") == cid:
                            segs.append(TOK_TOOL_RESULTS)
                            _emit_content_segments(segs, res, {"text": False}, allow_vision=allow_vision, image_encoder=image_encoder)
                            segs.append(TOK_TOOL_RESULTS_END)
                            emitted_indices.add(r_idx)
                for r_idx, res in enumerate(results):
                    if r_idx not in emitted_indices:
                        segs.append(TOK_TOOL_RESULTS)
                        _emit_content_segments(segs, res, {"text": False}, allow_vision=allow_vision, image_encoder=image_encoder)
                        segs.append(TOK_TOOL_RESULTS_END)
                results = []
                calls = []

    if first_user:
        emit_preamble()
    if no_think and not (msgs and msgs[-1]["role"] == "assistant"):
        segs.extend((TOK_THINK, TOK_THINK_END))

    # Coalesce adjacent string segments (preserving exact ckpt_seg_idx boundary) so BPE matches verbatim
    prompt_ids: list[int] = []
    sys_prefix_len = 0
    buf: list[str] = []

    def flush_buf():
        if buf:
            prompt_ids.extend(tok.encode("".join(buf), add_bos=False, parse_special=False))
            buf.clear()

    for idx, seg in enumerate(segs):
        if idx == ckpt_seg_idx and ckpt_seg_idx > 0:
            flush_buf()
            sys_prefix_len = len(prompt_ids)
        if isinstance(seg, int):
            flush_buf()
            prompt_ids.append(seg)
        elif seg:
            buf.append(seg)
    flush_buf()
    if ckpt_seg_idx == len(segs) and ckpt_seg_idx > 0:
        sys_prefix_len = len(prompt_ids)

    return prompt_ids, sys_prefix_len


def anthropic_to_canonical(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, dict[str, Any] | None]:
    """Convert an Anthropic /v1/messages request into canonical OpenAI-shape (messages, tools, effort, schema)."""
    messages: list[dict[str, Any]] = []

    # 1) System prompt (string or list of {"type": "text", "text": ...})
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val:
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_texts = [p.get("text", "") for p in sys_val if isinstance(p, dict) and p.get("type") == "text" and p.get("text")]
        if sys_texts:
            messages.append({"role": "system", "content": "\n\n".join(sys_texts)})

    # 2) Messages (handle user tool_result blocks & assistant thinking/text/tool_use blocks)
    for m in req.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            think_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type", "")
                if btype == "thinking":
                    t = blk.get("thinking", "")
                    if t:
                        think_parts.append(t)
                elif btype == "text":
                    t = blk.get("text", "")
                    if t:
                        text_parts.append(t)
                elif btype == "tool_use":
                    cid = blk.get("id") or make_call_id()
                    name = blk.get("name", "")
                    inp = blk.get("input", {})
                    args_str = inp if isinstance(inp, str) else json.dumps(inp, ensure_ascii=False)
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })
            amsg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if think_parts:
                amsg["reasoning_content"] = "\n".join(think_parts)
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        else:
            # User turn may contain tool_result blocks (map to role="tool") and/or text blocks
            tool_res_msgs: list[dict[str, Any]] = []
            user_parts: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type", "")
                if btype == "tool_result":
                    rc = blk.get("content", "")
                    is_err = bool(blk.get("is_error"))
                    if isinstance(rc, list):
                        # Preserve image blocks intact so vision-enabled servers can encode them,
                        # while non-vision mode renders IMAGE_OMITTED_TEXT cleanly!
                        tr_list: list[dict[str, Any]] = []
                        has_img = False
                        for p in rc:
                            if not isinstance(p, dict):
                                continue
                            pt = p.get("type", "")
                            if pt == "text":
                                txt = p.get("text", "")
                                if txt:
                                    tr_list.append({"type": "text", "text": txt})
                            elif pt in ("image", "image_url"):
                                has_img = True
                                tr_list.append(p)
                        if has_img:
                            if is_err:
                                tr_list.insert(0, {"type": "text", "text": "[ERROR] "})
                            content_val: Any = tr_list
                        else:
                            s = "\n".join(p["text"] for p in tr_list)
                            content_val = f"[ERROR] {s}" if is_err else s
                    elif isinstance(rc, str):
                        content_val = f"[ERROR] {rc}" if is_err else rc
                    else:
                        s = json.dumps(rc, ensure_ascii=False)
                        content_val = f"[ERROR] {s}" if is_err else s
                    tool_res_msgs.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", ""),
                        "content": content_val,
                    })
                elif btype == "text":
                    user_parts.append({"type": "text", "text": blk.get("text", "")})
                elif btype == "image":
                    user_parts.append(blk)
            messages.extend(tool_res_msgs)
            if user_parts:
                if all(p["type"] == "text" for p in user_parts):
                    messages.append({"role": "user", "content": "\n\n".join(p["text"] for p in user_parts if p["text"])})
                else:
                    messages.append({"role": "user", "content": user_parts})

    # 3) Tools (Anthropic input_schema -> OpenAI function parameters)
    tools: list[dict[str, Any]] = []
    for t in req.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if "function" in t:
            tools.append(t)
        else:
            tools.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description") or "",
                    "parameters": t.get("input_schema") or {},
                },
            })

    # 4) Reasoning effort mapping
    effort = req.get("reasoning_effort") or "high"
    thinking_cfg = req.get("thinking")
    if isinstance(thinking_cfg, dict):
        ttype = thinking_cfg.get("type", "")
        if ttype == "disabled":
            effort = "none"
        elif ttype == "enabled":
            budget = int(thinking_cfg.get("budget_tokens", 0) or 0)
            if budget >= 16000:
                effort = "max"
            elif budget > 0 and budget <= 2048:
                effort = "low"
            else:
                effort = "high"

    return messages, tools, effort, None


@dataclass
class ParsedToolCall:
    index: int
    id: str
    name: str
    arguments: str = ""


class NemoStreamParser:
    """Deterministic token-ID state machine separating [THINK], text, and [TOOL_CALLS]...[ARGS]..."""

    STATE_TEXT = 0
    STATE_THINK = 1
    STATE_TOOL_NAME = 2
    STATE_TOOL_CALL_ID = 3
    STATE_TOOL_ARGS = 4

    def __init__(self, tok: TekkenTokenizer, stop_sequences: list[str] | None = None):
        self.tok = tok
        self.state = self.STATE_TEXT
        self.dec = Utf8StreamDecoder(tok)
        self.stop_sequences = [s for s in (stop_sequences or []) if s]
        self._max_stop = max((len(s) for s in self.stop_sequences), default=0)
        self._text_hold = ""
        self.stopped_by_seq: str | None = None

        self.reasoning_parts: list[str] = []
        self.text_parts: list[str] = []
        self.tool_calls: list[ParsedToolCall] = []

        self._cur_name_buf: list[str] = []
        self._cur_id_buf: list[str] = []
        self._cur_args_buf: list[str] = []
        self._cur_call: ParsedToolCall | None = None

    def _emit_text_with_stop(self, piece: str, events: list[tuple[str, Any]], final: bool = False):
        if not piece and not final:
            return
        if not self.stop_sequences:
            if piece:
                self.text_parts.append(piece)
                events.append(("text", piece))
            return
        self._text_hold += piece
        for seq in self.stop_sequences:
            idx = self._text_hold.find(seq)
            if idx >= 0:
                emit = self._text_hold[:idx]
                self._text_hold = ""
                self.stopped_by_seq = seq
                if emit:
                    self.text_parts.append(emit)
                    events.append(("text", emit))
                return
        if final:
            if self._text_hold:
                self.text_parts.append(self._text_hold)
                events.append(("text", self._text_hold))
                self._text_hold = ""
        else:
            keep = self._max_stop - 1
            if len(self._text_hold) > keep:
                emit = self._text_hold[: len(self._text_hold) - keep]
                self._text_hold = self._text_hold[len(self._text_hold) - keep :]
                if emit:
                    self.text_parts.append(emit)
                    events.append(("text", emit))

    def _finalize_tool(self, events: list[tuple[str, Any]]):
        tail = self.dec.flush()
        if self.state in (self.STATE_TOOL_NAME, self.STATE_TOOL_CALL_ID):
            if tail:
                if self.state == self.STATE_TOOL_NAME:
                    self._cur_name_buf.append(tail)
                else:
                    self._cur_id_buf.append(tail)
            name = "".join(self._cur_name_buf).strip()
            if name:
                cid = "".join(self._cur_id_buf).strip() or make_call_id()
                tc = ParsedToolCall(index=len(self.tool_calls), id=cid, name=name, arguments="{}")
                self.tool_calls.append(tc)
                events.append(("tool_start", {"index": tc.index, "id": tc.id, "name": tc.name}))
                events.append(("tool_args", {"index": tc.index, "delta": "{}"}))
                events.append(("tool_end", {"index": tc.index, "id": tc.id, "name": tc.name, "arguments": "{}"}))
        elif self.state == self.STATE_TOOL_ARGS and self._cur_call is not None:
            if tail:
                self._cur_args_buf.append(tail)
                events.append(("tool_args", {"index": self._cur_call.index, "delta": tail}))
            self._cur_call.arguments = "".join(self._cur_args_buf).strip() or "{}"
            events.append(("tool_end", {
                "index": self._cur_call.index,
                "id": self._cur_call.id,
                "name": self._cur_call.name,
                "arguments": self._cur_call.arguments,
            }))
        self._cur_name_buf = []
        self._cur_id_buf = []
        self._cur_args_buf = []
        self._cur_call = None

    def push(self, tid: int) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if tid == TOK_EOS:
            events.extend(self.finish())
            return events

        if tid == TOK_THINK:
            tail = self.dec.flush()
            if tail and self.state == self.STATE_TEXT:
                self._emit_text_with_stop(tail, events, final=False)
            self.state = self.STATE_THINK
            return events

        if tid == TOK_THINK_END:
            tail = self.dec.flush()
            if tail and self.state == self.STATE_THINK:
                self.reasoning_parts.append(tail)
                events.append(("thinking", tail))
            self.state = self.STATE_TEXT
            return events

        if tid == TOK_TOOL_CALLS:
            if self.state in (self.STATE_TOOL_NAME, self.STATE_TOOL_CALL_ID, self.STATE_TOOL_ARGS):
                self._finalize_tool(events)
            else:
                tail = self.dec.flush()
                if tail:
                    if self.state == self.STATE_THINK:
                        self.reasoning_parts.append(tail)
                        events.append(("thinking", tail))
                    else:
                        self._emit_text_with_stop(tail, events, final=True)
                elif self.state == self.STATE_TEXT:
                    self._emit_text_with_stop("", events, final=True)
            self._cur_name_buf = []
            self._cur_id_buf = []
            self._cur_args_buf = []
            self._cur_call = None
            self.state = self.STATE_TOOL_NAME
            return events

        if tid == TOK_CALL_ID and self.state == self.STATE_TOOL_NAME:
            tail = self.dec.flush()
            if tail:
                self._cur_name_buf.append(tail)
            self.state = self.STATE_TOOL_CALL_ID
            return events

        if tid == TOK_ARGS and self.state in (self.STATE_TOOL_NAME, self.STATE_TOOL_CALL_ID):
            tail = self.dec.flush()
            if tail:
                if self.state == self.STATE_TOOL_NAME:
                    self._cur_name_buf.append(tail)
                else:
                    self._cur_id_buf.append(tail)
            name = "".join(self._cur_name_buf).strip()
            cid = "".join(self._cur_id_buf).strip() or make_call_id()
            tc = ParsedToolCall(index=len(self.tool_calls), id=cid, name=name, arguments="")
            self.tool_calls.append(tc)
            self._cur_call = tc
            self._cur_args_buf = []
            events.append(("tool_start", {"index": tc.index, "id": tc.id, "name": tc.name}))
            self.state = self.STATE_TOOL_ARGS
            return events

        # Ignore any other special/control tokens cleanly
        if tid in self.tok.special_ids:
            return events

        piece = self.dec.push(tid)
        if not piece:
            return events

        if self.state == self.STATE_THINK:
            self.reasoning_parts.append(piece)
            events.append(("thinking", piece))
        elif self.state == self.STATE_TEXT:
            self._emit_text_with_stop(piece, events, final=False)
        elif self.state == self.STATE_TOOL_NAME:
            self._cur_name_buf.append(piece)
        elif self.state == self.STATE_TOOL_CALL_ID:
            self._cur_id_buf.append(piece)
        elif self.state == self.STATE_TOOL_ARGS:
            self._cur_args_buf.append(piece)
            if self._cur_call is not None:
                events.append(("tool_args", {"index": self._cur_call.index, "delta": piece}))
        return events

    def finish(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if self.state in (self.STATE_TOOL_NAME, self.STATE_TOOL_CALL_ID, self.STATE_TOOL_ARGS):
            self._finalize_tool(events)
        else:
            tail = self.dec.flush()
            if self.state == self.STATE_THINK:
                if tail:
                    self.reasoning_parts.append(tail)
                    events.append(("thinking", tail))
            else:
                self._emit_text_with_stop(tail, events, final=True)
        self.state = self.STATE_TEXT
        return events
