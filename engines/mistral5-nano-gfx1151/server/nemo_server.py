#!/usr/bin/env python3
"""tobu-mistral5-nano: Production OpenAI + Anthropic Messages server for Mistral 5 Nano (gfx1151).

Exposes BOTH APIs behind a single tobu-nemochonk HIP engine and shared multi-entry LRU prefix cache:
  - OpenAI:    GET /v1/models, POST /v1/chat/completions (streaming SSE + non-streaming, tools, reasoning_content)
  - Anthropic: POST /v1/messages (streaming SSE + non-streaming, thinking/text/tool_use/tool_result),
               POST /v1/messages/count_tokens
  - Ops:       GET /health, GET /metrics, GET /tobu/metrics (halo-top HT-1 schema), GET /props

Zero third-party Python dependencies (Python 3 stdlib only). Host-independent.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import select
import signal
import socket
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nemo_engine import ClientDisconnectedError, NemoEngineClient, SyncStats
from nemo_format import (
    NemoStreamParser,
    anthropic_to_canonical,
    encode_nemochonk_prompt,
    format_nemochonk_prompt,
)
from tekken_tok import TekkenTokenizer

SERVER_VERSION = "0.6"


def _rand_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def _parse_json_obj(s: str) -> dict[str, Any]:
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {"value": v}
    except Exception:
        return {"raw": s}


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def _infer_harness(headers) -> str:
    h = headers.get("X-Tobu-Harness") or headers.get("X-Client-Name") or ""
    if h:
        return h.strip()[:64]
    ua = (headers.get("User-Agent") or "").strip()
    if not ua:
        return "unknown"
    low = ua.lower()
    for tag in ("opencode", "claude-code", "claude-cli", "cursor", "cline", "aider", "codex", "open-webui", "curl"):
        if tag in low:
            return tag
    # Fall back to first token before '/' or space
    tok = ua.split()[0].split("/")[0]
    return tok[:48] if tok else "unknown"


def _is_socket_closed(sock: socket.socket | None) -> bool:
    """Non-blocking check whether the remote HTTP peer has closed/reset the TCP socket."""
    if sock is None:
        return False
    try:
        r, _, _ = select.select([sock], [], [], 0.0)
        if not r:
            return False
        data = sock.recv(1, socket.MSG_PEEK)
        return len(data) == 0
    except (OSError, ValueError):
        return True


@dataclass
class LiveRequest:
    request_id: str
    client_ip: str
    harness: str
    api: str
    req_class: str = "chat"
    state: str = "queued"          # "queued" | "prefill" | "decode"
    t_enqueue: float = field(default_factory=time.time)
    t_start: float = 0.0
    mono_start: float = 0.0
    tokens: int = 0
    prefill_done: int = 0
    prefill_total: int = 0
    tok_s: float = 0.0
    _dec_win: deque[tuple[float, int]] = field(default_factory=lambda: deque(maxlen=16))


class RequestTracker:
    """Strict FIFO single-slot queue + lock-free-friendly telemetry for /health and /tobu/metrics (HT-1)."""

    def __init__(self, model_id: str, preset_name: str):
        self.model_id = model_id
        self.preset_name = preset_name
        self._lock = threading.Lock()
        self._active: LiveRequest | None = None
        self._queue: deque[tuple[LiveRequest, threading.Event]] = deque()
        self._recent: deque[dict[str, Any]] = deque(maxlen=200)
        self._wait_samples: deque[float] = deque(maxlen=200)
        self._gone_count = 0
        self._rejected_count = 0

    def acquire_slot(self, req: LiveRequest, cancel_cb: Callable[[], bool]) -> float:
        """Strictly FIFO acquire the single engine slot; drops out cleanly if client disconnects while waiting."""
        ev = threading.Event()
        t_q0 = time.perf_counter()
        with self._lock:
            if self._active is None and not self._queue:
                req.state = "prefill"
                req.t_start = time.time()
                req.mono_start = time.perf_counter()
                self._active = req
                self._wait_samples.append(0.0)
                return 0.0
            self._queue.append((req, ev))

        # Wait FIFO until granted the slot or client disconnects
        try:
            while True:
                if ev.wait(timeout=0.15):
                    wait_s = time.perf_counter() - t_q0
                    with self._lock:
                        self._wait_samples.append(wait_s)
                    return wait_s
                if cancel_cb():
                    with self._lock:
                        # Might have just been promoted right before we acquired _lock!
                        if self._active is req:
                            self._promote_next_locked()
                            self._gone_count += 1
                            raise ClientDisconnectedError("client disconnected right as slot became free")
                        removed = False
                        new_q: deque[tuple[LiveRequest, threading.Event]] = deque()
                        for item in self._queue:
                            if item[0] is req:
                                removed = True
                            else:
                                new_q.append(item)
                        self._queue = new_q
                        if removed:
                            self._gone_count += 1
                    raise ClientDisconnectedError("client disconnected while queued")
        except BaseException:
            # Ensure we never leave a stale waiter or stuck active slot
            with self._lock:
                if self._active is req:
                    self._promote_next_locked()
                else:
                    self._queue = deque(item for item in self._queue if item[0] is not req)
            raise

    def _promote_next_locked(self):
        if self._queue:
            nxt_req, nxt_ev = self._queue.popleft()
            nxt_req.state = "prefill"
            nxt_req.t_start = time.time()
            nxt_req.mono_start = time.perf_counter()
            self._active = nxt_req
            nxt_ev.set()
        else:
            self._active = None

    def update_prefill(self, req: LiveRequest, done: int, total: int):
        with self._lock:
            if self._active is req:
                req.state = "prefill"
                req.prefill_done = done
                req.prefill_total = total

    def update_decode(self, req: LiveRequest, total_tokens: int, cycle_tokens: int, now_mono: float):
        with self._lock:
            if self._active is req:
                req.state = "decode"
                req.tokens = total_tokens
                req._dec_win.append((now_mono, cycle_tokens))
                if len(req._dec_win) >= 2:
                    dt = req._dec_win[-1][0] - req._dec_win[0][0]
                    if dt > 0.02:
                        # Sum all cycles strictly after window start timestamp
                        toks = sum(c for _, c in list(req._dec_win)[1:])
                        req.tok_s = round(toks / dt, 2)
                elif req.mono_start > 0:
                    dt = max(now_mono - req.mono_start, 1e-3)
                    req.tok_s = round(total_tokens / dt, 2)

    def finish_request(self, req: LiveRequest, record: dict[str, Any] | None = None):
        with self._lock:
            if record is not None:
                self._recent.appendleft(record)
            if self._active is req:
                self._promote_next_locked()

    def health_summary(self) -> dict[str, int]:
        with self._lock:
            busy = 1 if self._active is not None else 0
            qdepth = len(self._queue)
            return {
                "slots_busy": busy,
                "slots_total": 1,
                "active_requests": busy,
                "queue_depth": qdepth,
            }

    def tobu_metrics(
        self,
        since: float | None = None,
        client_ip: str | None = None,
        harness: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        now = time.time()
        now_mono = time.perf_counter()
        with self._lock:
            active = self._active
            q_items = list(self._queue)
            recent_all = list(self._recent)
            waits = list(self._wait_samples)
            gone = self._gone_count
            rejected = self._rejected_count

            live_reqs: list[dict[str, Any]] = []
            tok_s_now = 0.0
            if active is not None:
                elapsed = max(0.0, now_mono - active.mono_start) if active.mono_start else 0.0
                if active.state == "decode":
                    tok_s_now = active.tok_s
                eta_s = None
                if active.state == "prefill" and active.prefill_total > active.prefill_done and elapsed > 0.1 and active.prefill_done > 0:
                    rate = active.prefill_done / elapsed
                    if rate > 1.0:
                        eta_s = round((active.prefill_total - active.prefill_done) / rate, 1)
                live_reqs.append({
                    "request_id": active.request_id,
                    "client_ip": active.client_ip,
                    "harness": active.harness,
                    "class": active.req_class,
                    "state": active.state,
                    "tokens": active.tokens,
                    "elapsed_s": round(elapsed, 2),
                    "tok_s": active.tok_s if active.state == "decode" else 0.0,
                    "prefill_done": active.prefill_done,
                    "prefill_total": active.prefill_total,
                    "prefill_eta_s": eta_s,
                    "queue_pos": 0,
                })
            for idx, (qreq, _ev) in enumerate(q_items, start=1):
                live_reqs.append({
                    "request_id": qreq.request_id,
                    "client_ip": qreq.client_ip,
                    "harness": qreq.harness,
                    "class": qreq.req_class,
                    "state": "queued",
                    "tokens": 0,
                    "elapsed_s": round(max(0.0, now - qreq.t_enqueue), 2),
                    "tok_s": 0.0,
                    "prefill_done": 0,
                    "prefill_total": qreq.prefill_total,
                    "prefill_eta_s": None,
                    "queue_pos": idx,
                })

            slots_busy = 1 if active is not None else 0
            waiting = len(q_items)
            classes = {
                "chat": {
                    "running": slots_busy,
                    "waiting": waiting,
                    "p50_wait_s": _percentile(waits, 50.0),
                    "p95_wait_s": _percentile(waits, 95.0),
                    "rejected": rejected,
                    "gone": gone,
                }
            }

        filtered: list[dict[str, Any]] = []
        for r in recent_all:
            if since is not None and (r.get("t") or 0.0) < since:
                continue
            if client_ip and r.get("client_ip") != client_ip:
                continue
            if harness and r.get("harness") != harness:
                continue
            filtered.append(r)
            if len(filtered) >= limit:
                break

        return {
            "t": round(now, 3),
            "model": self.model_id,
            "engine": f"tobu-mistral5-nano {SERVER_VERSION}",
            "preset": self.preset_name,
            "live": {
                "slots_busy": slots_busy,
                "slots_total": 1,
                "active_requests": slots_busy,
                "queue_depth": waiting,
                "tok_s_now": tok_s_now,
                "requests": live_reqs,
                "classes": classes,
            },
            "classes": classes,
            "requests": filtered,
        }


class ServerState:
    def __init__(self, engine: NemoEngineClient, tok: TekkenTokenizer, model_id: str, preset_name: str):
        self.engine = engine
        self.tok = tok
        self.model_id = model_id
        self.preset_name = preset_name
        self.created_ts = int(time.time())
        self.tracker = RequestTracker(model_id=model_id, preset_name=preset_name)


class NemoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], state: ServerState):
        super().__init__(addr, NemoRequestHandler)
        self.state = state


class NemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args):
        sys.stderr.write(f"[tobu-mistral5-nano] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _client_ip(self) -> str:
        xff = self.headers.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
        return self.client_address[0] if self.client_address else "unknown"

    def _is_disconnected(self) -> bool:
        return _is_socket_closed(getattr(self, "connection", None))

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")

    def _send_json(self, status: int, obj: dict[str, Any]):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_error_json(self, status: int, msg: str, etype: str = "invalid_request_error", anthropic: bool = False):
        if anthropic:
            self._send_json(status, {"type": "error", "error": {"type": etype, "message": msg}})
        else:
            self._send_json(status, {"error": {"message": msg, "type": etype, "code": status}})

    def _begin_sse(self):
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse_chunk(self, payload: str):
        data = payload.encode("utf-8")
        if not data:
            return
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _end_sse(self):
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass

    def _read_json_body(self) -> dict[str, Any]:
        cl = int(self.headers.get("Content-Length", "0") or "0")
        if cl <= 0:
            return {}
        raw = self.rfile.read(cl)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        if path in ("/health", "/v1/health"):
            hs = st.tracker.health_summary()
            self._send_json(200, {
                "status": "ok",
                "model": st.model_id,
                "preset": st.preset_name,
                "engine": f"tobu-mistral5-nano {SERVER_VERSION}",
                "context_length": st.engine.max_ctx,
                "draft_depth": st.engine.draft_depth,
                "vision": st.engine.has_vision,
                **hs,
                "prefix_cache": st.engine.telemetry(),
            })
        elif path == "/metrics":
            hs = st.tracker.health_summary()
            self._send_json(200, {
                "model": st.model_id,
                "preset": st.preset_name,
                "engine": f"tobu-mistral5-nano {SERVER_VERSION}",
                "context_length": st.engine.max_ctx,
                "draft_depth": st.engine.draft_depth,
                "vision": st.engine.has_vision,
                **hs,
                **st.engine.telemetry(),
            })
        elif path == "/tobu/metrics":
            qs = parse_qs(parsed.query)
            since = None
            if "since" in qs and qs["since"][0]:
                try:
                    since = float(qs["since"][0])
                except ValueError:
                    since = None
            cip = (qs.get("client_ip") or [""])[0] or None
            har = (qs.get("harness") or [""])[0] or None
            lim = 50
            if "limit" in qs and qs["limit"][0]:
                try:
                    lim = max(1, min(200, int(qs["limit"][0])))
                except ValueError:
                    lim = 50
            self._send_json(200, st.tracker.tobu_metrics(since=since, client_ip=cip, harness=har, limit=lim))
        elif path == "/props":
            self._send_json(200, {
                "build_info": f"tobu-mistral5-nano {SERVER_VERSION}",
                "model_path": st.model_id,
                "total_slots": 1,
                "default_generation_settings": {
                    "n_ctx": st.engine.max_ctx,
                },
            })
        elif path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": st.model_id,
                    "object": "model",
                    "created": st.created_ts,
                    "owned_by": "tobu-nemochonk",
                    "max_model_len": st.engine.max_ctx,
                }],
            })
        else:
            self._send_error_json(404, f"Not found: {path}")

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path == "/v1/chat/completions":
                self._handle_openai_chat()
            elif path == "/v1/messages":
                self._handle_anthropic_messages()
            elif path == "/v1/messages/count_tokens":
                self._handle_anthropic_count_tokens()
            else:
                self._send_error_json(404, f"Not found: {path}")
        except (BrokenPipeError, ConnectionResetError, ClientDisconnectedError):
            pass
        except ValueError as e:
            self._send_error_json(400, str(e), anthropic=path.startswith("/v1/messages"))
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            self._send_error_json(500, str(e), etype="api_error", anthropic=path.startswith("/v1/messages"))

    # -------------------- Sampling Parameter Extraction --------------------

    @staticmethod
    def _extract_sampling(req: dict[str, Any]) -> dict[str, Any]:
        eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
        temp = req.get("temperature")
        if temp is None:
            temp = 1.0  # Mistral 5 Nano model card default
        top_p = req.get("top_p")
        if top_p is None:
            top_p = 1.0
        min_p = req.get("min_p")
        if min_p is None:
            min_p = eb.get("min_p", 0.005)
        top_k = req.get("top_k")
        if top_k is None:
            top_k = eb.get("top_k", 0)
        seed = req.get("seed")
        if seed is None:
            seed = 0
        max_tok = req.get("max_completion_tokens") or req.get("max_tokens") or 8192
        stop = req.get("stop") or req.get("stop_sequences") or []
        if isinstance(stop, str):
            stop = [stop]
        draft_ov = req.get("draft_depth")
        if draft_ov is None:
            draft_ov = eb.get("draft_depth", -1)
        pres_pen = req.get("presence_penalty")
        if pres_pen is None:
            pres_pen = eb.get("presence_penalty", 0.0)
        freq_pen = req.get("frequency_penalty")
        if freq_pen is None:
            freq_pen = eb.get("frequency_penalty", 0.0)
        rep_pen = req.get("repeat_penalty")
        if rep_pen is None:
            rep_pen = req.get("repetition_penalty")
        if rep_pen is None:
            rep_pen = eb.get("repeat_penalty", eb.get("repetition_penalty", 1.0))
        rep_last_n = req.get("repeat_last_n")
        if rep_last_n is None:
            rep_last_n = eb.get("repeat_last_n", 64)
        return {
            "temperature": float(temp),
            "top_p": float(top_p),
            "min_p": float(min_p),
            "top_k": int(top_k),
            "seed": int(seed),
            "max_tokens": max(1, int(max_tok)),
            "stop": list(stop),
            "draft_depth": int(draft_ov),
            "presence_penalty": float(pres_pen),
            "frequency_penalty": float(freq_pen),
            "repeat_penalty": max(0.01, float(rep_pen)),
            "repeat_last_n": max(0, int(rep_last_n)),
        }

    def _encode_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        effort: str,
        json_schema: dict[str, Any] | None,
        use_vision: bool = False,
    ) -> tuple[list[int], int]:
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        img_enc = st.engine.encode_image_locked if (use_vision and st.engine.has_vision) else None
        return encode_nemochonk_prompt(
            st.tok, messages, tools, effort, json_schema,
            allow_vision=False, image_encoder=img_enc,
        )

    def _maybe_dump_req(self, req_id: str, api: str, req: dict[str, Any], prompt_ids: list[int]) -> None:
        dump_dir = os.environ.get("TOBU_NEMO_DUMP_REQS")
        if not dump_dir:
            return
        try:
            st: ServerState = self.server.state  # type: ignore[attr-defined]
            p = Path(dump_dir)
            p.mkdir(parents=True, exist_ok=True)
            tail_ids = prompt_ids[-64:]
            payload = {
                "request_id": req_id,
                "api": api,
                "t": round(time.time(), 3),
                "prompt_tokens": len(prompt_ids),
                "prompt_tail_ids": tail_ids,
                "prompt_tail_text": st.tok.decode(tail_ids, skip_special=False),
                "request": req,
            }
            (p / f"{req_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[tobu-mistral5-nano] dump failed for {req_id}: {e}", file=sys.stderr, flush=True)

    # -------------------- OpenAI /v1/chat/completions --------------------

    def _handle_openai_chat(self):
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        req = self._read_json_body()
        messages = req.get("messages") or []
        tools = req.get("tools")
        eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
        effort = req.get("reasoning_effort") or eb.get("reasoning_effort") or "high"
        json_schema = None
        rf = req.get("response_format")
        if isinstance(rf, dict) and rf.get("type") == "json_schema":
            js = rf.get("json_schema")
            if isinstance(js, dict):
                json_schema = js.get("schema", js)

        sp = self._extract_sampling(req)
        stream = bool(req.get("stream", False))
        stream_opts = req.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", True))

        cmpl_id = _rand_id("chatcmpl")
        created = int(time.time())
        model_name = req.get("model") or st.model_id
        prompt_ids: list[int] = []

        live_req = LiveRequest(
            request_id=cmpl_id,
            client_ip=self._client_ip(),
            harness=_infer_harness(self.headers),
            api="openai",
            prefill_total=0,
        )
        st.tracker.acquire_slot(live_req, self._is_disconnected)
        rec: dict[str, Any] | None = None
        try:
            with st.engine.lock:
                t_req0 = time.perf_counter()
                prompt_ids, sys_prefix_len = self._encode_prompt(
                    messages, tools, effort, json_schema, use_vision=st.engine.has_vision
                )
                self._maybe_dump_req(cmpl_id, "openai", req, prompt_ids)
                sync_st: SyncStats = st.engine.prepare_prompt_locked(
                    prompt_ids,
                    sys_prefix_len,
                    progress_cb=lambda d, tot: st.tracker.update_prefill(live_req, d, tot),
                    cancel_cb=self._is_disconnected,
                )
                parser = NemoStreamParser(st.tok, stop_sequences=sp["stop"])

                if stream:
                    self._begin_sse()
                    self._write_sse_chunk("data: " + json.dumps({
                        "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }, ensure_ascii=False) + "\n\n")

                t_gen0 = time.perf_counter()
                ttft_ms: float | None = None
                comp_tokens = 0
                thinking_tokens = 0
                req_drafted = 0
                req_accepted = 0
                hit_eos = False
                aborted = False

                def emit_oai_events(evts: list[tuple[str, Any]]):
                    nonlocal aborted
                    if not stream or aborted:
                        return
                    for etype, payload in evts:
                        delta: dict[str, Any] = {}
                        if etype == "thinking":
                            delta = {"reasoning_content": payload}
                        elif etype == "text":
                            delta = {"content": payload}
                        elif etype == "tool_start":
                            delta = {"tool_calls": [{
                                "index": payload["index"],
                                "id": payload["id"],
                                "type": "function",
                                "function": {"name": payload["name"], "arguments": ""},
                            }]}
                        elif etype == "tool_args":
                            delta = {"tool_calls": [{
                                "index": payload["index"],
                                "function": {"arguments": payload["delta"]},
                            }]}
                        else:
                            continue
                        try:
                            self._write_sse_chunk("data: " + json.dumps({
                                "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }, ensure_ascii=False) + "\n\n")
                        except (BrokenPipeError, ConnectionResetError):
                            aborted = True
                            return

                raw_head_ids: list[int] = []
                for toks, stopped, meta in st.engine.stream_cycles_locked(
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    min_p=sp["min_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    draft_depth=sp["draft_depth"],
                    presence_penalty=sp["presence_penalty"],
                    frequency_penalty=sp["frequency_penalty"],
                    repeat_penalty=sp["repeat_penalty"],
                    repeat_last_n=sp["repeat_last_n"],
                ):
                    now_m = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = (now_m - t_req0) * 1000.0
                    req_drafted += int(meta.get("drafted", 0))
                    req_accepted += int(meta.get("accepted", 0))
                    for tid in toks:
                        comp_tokens += 1
                        if len(raw_head_ids) < 24:
                            raw_head_ids.append(tid)
                        evts = parser.push(tid)
                        if parser.state == NemoStreamParser.STATE_THINK:
                            thinking_tokens += 1
                        emit_oai_events(evts)
                        if aborted or parser.stopped_by_seq is not None:
                            break
                    st.tracker.update_decode(live_req, comp_tokens, len(toks), now_m)
                    if not aborted and self._is_disconnected():
                        aborted = True
                    if stopped:
                        hit_eos = True
                        break
                    if aborted or parser.stopped_by_seq is not None:
                        break

                emit_oai_events(parser.finish())
                gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                if not aborted:
                    st.engine.finish_turn_locked()
                    if comp_tokens > 0 and not parser.text_parts and not parser.reasoning_parts and not parser.tool_calls:
                        print(
                            f"[tobu-mistral5-nano] WARN empty parsed output req={cmpl_id} api=openai "
                            f"comp_tokens={comp_tokens} head_ids={raw_head_ids}",
                            file=sys.stderr, flush=True,
                        )

                if aborted:
                    finish_reason = "aborted"
                elif parser.tool_calls:
                    finish_reason = "tool_calls"
                elif hit_eos or parser.stopped_by_seq is not None:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                prefill_tps = (
                    round(sync_st.prefill_tokens / max(sync_st.prefill_ms / 1000.0, 1e-6), 1)
                    if sync_st.prefill_tokens >= 64 and sync_st.prefill_ms > 0
                    else None
                )
                decode_tps = round(comp_tokens / gen_s, 2) if comp_tokens > 0 else None
                rec = {
                    "request_id": cmpl_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "api": "openai",
                    "finish": finish_reason,
                    "prompt_tokens": sync_st.prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "ttft_ms": round(ttft_ms or 0.0, 2),
                    "prefill_tps": prefill_tps,
                    "decode_tps": decode_tps,
                    "thinking_tokens": thinking_tokens,
                    "mtp_accept": round(req_accepted / req_drafted, 4) if req_drafted > 0 else None,
                    "concurrency": 1,
                    "cache_hit_tokens": sync_st.cached_tokens,
                    "sampling": {
                        "temperature": sp["temperature"],
                        "top_p": sp["top_p"],
                        "min_p": sp["min_p"],
                        "top_k": sp["top_k"],
                        "presence_penalty": sp["presence_penalty"],
                        "frequency_penalty": sp["frequency_penalty"],
                        "repeat_penalty": sp["repeat_penalty"],
                        "reasoning_effort": effort,
                    },
                }

                usage = {
                    "prompt_tokens": sync_st.prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": sync_st.prompt_tokens + comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": sync_st.cached_tokens},
                    "completion_tokens_details": {"reasoning_tokens": thinking_tokens},
                }
                timings = {
                    "cache_hit": sync_st.hit_type,
                    "cached_tokens": sync_st.cached_tokens,
                    "prefill_tokens": sync_st.prefill_tokens,
                    "load_ms": round(sync_st.load_ms, 2),
                    "prefill_ms": round(sync_st.prefill_ms, 2),
                    "prefill_tok_s": round(sync_st.prefill_tokens / max(sync_st.prefill_ms / 1000.0, 1e-6), 1)
                        if sync_st.prefill_tokens > 0 else None,
                    "ttft_ms": round(ttft_ms or 0.0, 2),
                    "decode_tok_s": round(comp_tokens / gen_s, 2),
                }

                if stream:
                    if not aborted:
                        self._write_sse_chunk("data: " + json.dumps({
                            "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }, ensure_ascii=False) + "\n\n")
                        if include_usage:
                            self._write_sse_chunk("data: " + json.dumps({
                                "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [], "usage": usage, "timings": timings,
                            }, ensure_ascii=False) + "\n\n")
                        self._write_sse_chunk("data: [DONE]\n\n")
                    self._end_sse()
                    return

                if aborted:
                    return

                msg_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(parser.text_parts) if parser.text_parts else (None if parser.tool_calls else ""),
                }
                rc = "".join(parser.reasoning_parts)
                if rc:
                    msg_obj["reasoning_content"] = rc
                if parser.tool_calls:
                    msg_obj["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in parser.tool_calls
                    ]
                self._send_json(200, {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": timings,
                })
        except (BrokenPipeError, ConnectionResetError, ClientDisconnectedError):
            if rec is None:
                rec = {
                    "request_id": cmpl_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "api": "openai",
                    "finish": "aborted",
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": live_req.tokens,
                    "ttft_ms": None,
                    "prefill_tps": None,
                    "decode_tps": None,
                    "thinking_tokens": 0,
                    "mtp_accept": None,
                    "concurrency": 1,
                    "cache_hit_tokens": 0,
                }
            raise
        finally:
            st.tracker.finish_request(live_req, rec)

    # -------------------- Anthropic /v1/messages & /v1/messages/count_tokens --------------------

    def _handle_anthropic_count_tokens(self):
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        req = self._read_json_body()
        messages, tools, effort, schema = anthropic_to_canonical(req)
        if st.engine.has_vision:
            with st.engine.lock:
                prompt_ids, _ = self._encode_prompt(messages, tools, effort, schema, use_vision=True)
        else:
            prompt_ids, _ = self._encode_prompt(messages, tools, effort, schema, use_vision=False)
        self._send_json(200, {"input_tokens": len(prompt_ids)})

    def _handle_anthropic_messages(self):
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        req = self._read_json_body()
        messages, tools, effort, schema = anthropic_to_canonical(req)
        sp = self._extract_sampling(req)
        stream = bool(req.get("stream", False))
        msg_id = _rand_id("msg")
        model_name = req.get("model") or st.model_id
        prompt_ids: list[int] = []

        live_req = LiveRequest(
            request_id=msg_id,
            client_ip=self._client_ip(),
            harness=_infer_harness(self.headers),
            api="anthropic",
            prefill_total=0,
        )
        st.tracker.acquire_slot(live_req, self._is_disconnected)
        rec: dict[str, Any] | None = None
        try:
            with st.engine.lock:
                t_req0 = time.perf_counter()
                prompt_ids, sys_prefix_len = self._encode_prompt(
                    messages, tools, effort, schema, use_vision=st.engine.has_vision
                )
                self._maybe_dump_req(msg_id, "anthropic", req, prompt_ids)
                sync_st: SyncStats = st.engine.prepare_prompt_locked(
                    prompt_ids,
                    sys_prefix_len,
                    progress_cb=lambda d, tot: st.tracker.update_prefill(live_req, d, tot),
                    cancel_cb=self._is_disconnected,
                )
                parser = NemoStreamParser(st.tok, stop_sequences=sp["stop"])

                def send_anth_event(event_name: str, data_obj: dict[str, Any]):
                    self._write_sse_chunk(
                        f"event: {event_name}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
                    )

                if stream:
                    self._begin_sse()
                    send_anth_event("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model_name,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": sync_st.prefill_tokens,
                                "cache_creation_input_tokens": sync_st.prefill_tokens if sync_st.prefill_tokens > 0 else 0,
                                "cache_read_input_tokens": sync_st.cached_tokens,
                                "output_tokens": 0,
                            },
                        },
                    })

                t_gen0 = time.perf_counter()
                ttft_ms: float | None = None
                comp_tokens = 0
                thinking_tokens = 0
                req_drafted = 0
                req_accepted = 0
                hit_eos = False
                aborted = False

                cur_blk_idx = -1
                cur_blk_type: str | None = None  # "thinking" | "text" | "tool_use"

                def close_open_block():
                    nonlocal cur_blk_type
                    if cur_blk_type is not None and stream and not aborted:
                        send_anth_event("content_block_stop", {"type": "content_block_stop", "index": cur_blk_idx})
                    cur_blk_type = None

                def emit_anth_events(evts: list[tuple[str, Any]]):
                    nonlocal cur_blk_idx, cur_blk_type, aborted
                    if not stream or aborted:
                        return
                    try:
                        for etype, payload in evts:
                            if etype == "thinking":
                                if cur_blk_type != "thinking":
                                    close_open_block()
                                    cur_blk_idx += 1
                                    cur_blk_type = "thinking"
                                    send_anth_event("content_block_start", {
                                        "type": "content_block_start", "index": cur_blk_idx,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    })
                                send_anth_event("content_block_delta", {
                                    "type": "content_block_delta", "index": cur_blk_idx,
                                    "delta": {"type": "thinking_delta", "thinking": payload},
                                })
                            elif etype == "text":
                                if cur_blk_type != "text":
                                    close_open_block()
                                    cur_blk_idx += 1
                                    cur_blk_type = "text"
                                    send_anth_event("content_block_start", {
                                        "type": "content_block_start", "index": cur_blk_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    })
                                send_anth_event("content_block_delta", {
                                    "type": "content_block_delta", "index": cur_blk_idx,
                                    "delta": {"type": "text_delta", "text": payload},
                                })
                            elif etype == "tool_start":
                                close_open_block()
                                cur_blk_idx += 1
                                cur_blk_type = "tool_use"
                                send_anth_event("content_block_start", {
                                    "type": "content_block_start", "index": cur_blk_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": payload["id"],
                                        "name": payload["name"],
                                        "input": {},
                                    },
                                })
                            elif etype == "tool_args":
                                if cur_blk_type == "tool_use":
                                    send_anth_event("content_block_delta", {
                                        "type": "content_block_delta", "index": cur_blk_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": payload["delta"]},
                                    })
                            elif etype == "tool_end":
                                close_open_block()
                    except (BrokenPipeError, ConnectionResetError):
                        aborted = True

                raw_head_ids: list[int] = []
                for toks, stopped, meta in st.engine.stream_cycles_locked(
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    min_p=sp["min_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    draft_depth=sp["draft_depth"],
                    presence_penalty=sp["presence_penalty"],
                    frequency_penalty=sp["frequency_penalty"],
                    repeat_penalty=sp["repeat_penalty"],
                    repeat_last_n=sp["repeat_last_n"],
                ):
                    now_m = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = (now_m - t_req0) * 1000.0
                    req_drafted += int(meta.get("drafted", 0))
                    req_accepted += int(meta.get("accepted", 0))
                    for tid in toks:
                        comp_tokens += 1
                        if len(raw_head_ids) < 24:
                            raw_head_ids.append(tid)
                        evts = parser.push(tid)
                        if parser.state == NemoStreamParser.STATE_THINK:
                            thinking_tokens += 1
                        emit_anth_events(evts)
                        if aborted or parser.stopped_by_seq is not None:
                            break
                    st.tracker.update_decode(live_req, comp_tokens, len(toks), now_m)
                    if not aborted and self._is_disconnected():
                        aborted = True
                    if stopped:
                        hit_eos = True
                        break
                    if aborted or parser.stopped_by_seq is not None:
                        break

                emit_anth_events(parser.finish())
                close_open_block()
                gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                if not aborted:
                    st.engine.finish_turn_locked()
                    if comp_tokens > 0 and not parser.text_parts and not parser.reasoning_parts and not parser.tool_calls:
                        print(
                            f"[tobu-mistral5-nano] WARN empty parsed output req={msg_id} api=anthropic "
                            f"comp_tokens={comp_tokens} head_ids={raw_head_ids}",
                            file=sys.stderr, flush=True,
                        )

                if aborted:
                    stop_reason = "aborted"
                elif parser.tool_calls:
                    stop_reason = "tool_use"
                elif parser.stopped_by_seq is not None:
                    stop_reason = "stop_sequence"
                elif hit_eos:
                    stop_reason = "end_turn"
                else:
                    stop_reason = "max_tokens"

                prefill_tps = (
                    round(sync_st.prefill_tokens / max(sync_st.prefill_ms / 1000.0, 1e-6), 1)
                    if sync_st.prefill_tokens >= 64 and sync_st.prefill_ms > 0
                    else None
                )
                decode_tps = round(comp_tokens / gen_s, 2) if comp_tokens > 0 else None
                rec = {
                    "request_id": msg_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "api": "anthropic",
                    "finish": stop_reason,
                    "prompt_tokens": sync_st.prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "ttft_ms": round(ttft_ms or 0.0, 2),
                    "prefill_tps": prefill_tps,
                    "decode_tps": decode_tps,
                    "thinking_tokens": thinking_tokens,
                    "mtp_accept": round(req_accepted / req_drafted, 4) if req_drafted > 0 else None,
                    "concurrency": 1,
                    "cache_hit_tokens": sync_st.cached_tokens,
                    "sampling": {
                        "temperature": sp["temperature"],
                        "top_p": sp["top_p"],
                        "min_p": sp["min_p"],
                        "top_k": sp["top_k"],
                        "presence_penalty": sp["presence_penalty"],
                        "frequency_penalty": sp["frequency_penalty"],
                        "repeat_penalty": sp["repeat_penalty"],
                        "reasoning_effort": effort,
                    },
                }

                if stream:
                    if not aborted:
                        send_anth_event("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": parser.stopped_by_seq},
                            "usage": {"output_tokens": comp_tokens},
                        })
                        send_anth_event("message_stop", {"type": "message_stop"})
                    self._end_sse()
                    return

                if aborted:
                    return

                content_blocks: list[dict[str, Any]] = []
                rc = "".join(parser.reasoning_parts)
                if rc:
                    content_blocks.append({"type": "thinking", "thinking": rc})
                txt = "".join(parser.text_parts)
                if txt:
                    content_blocks.append({"type": "text", "text": txt})
                for tc in parser.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": _parse_json_obj(tc.arguments),
                    })

                self._send_json(200, {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": parser.stopped_by_seq,
                    "usage": {
                        "input_tokens": sync_st.prefill_tokens,
                        "cache_creation_input_tokens": sync_st.prefill_tokens if sync_st.prefill_tokens > 0 else 0,
                        "cache_read_input_tokens": sync_st.cached_tokens,
                        "output_tokens": comp_tokens,
                    },
                })
        except (BrokenPipeError, ConnectionResetError, ClientDisconnectedError):
            if rec is None:
                rec = {
                    "request_id": msg_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "api": "anthropic",
                    "finish": "aborted",
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": live_req.tokens,
                    "ttft_ms": None,
                    "prefill_tps": None,
                    "decode_tps": None,
                    "thinking_tokens": 0,
                    "mtp_accept": None,
                    "concurrency": 1,
                    "cache_hit_tokens": 0,
                }
            raise
        finally:
            st.tracker.finish_request(live_req, rec)


def main():
    ap = argparse.ArgumentParser(description="tobu-mistral5-nano OpenAI + Anthropic server")
    ap.add_argument("--bin", required=True, help="Path to tobu-nemochonk binary")
    ap.add_argument("--model", required=True, help="Path to NemoChonk-Nano MXFP4 GGUF")
    ap.add_argument("--mmproj", default=None, help="Optional path to mmproj-NemoChonk-Nano-*-BF16.gguf for Pixtral vision")
    ap.add_argument("--model-id", default="mistral5-nano", help="Exposed model ID")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--context", type=int, default=262144, help="Max context tokens (e.g. 65536, 262144, 524288)")
    ap.add_argument("--batch", type=int, default=4096, help="Prefill chunk size (2048 or 4096)")
    ap.add_argument("--draft", type=int, default=3, help="MTP draft depth (0..5, >=3 uses PlanTree2, default 3)")
    ap.add_argument("--fast", action="store_true", help="Enable validated T5_planar fast mode")
    ap.add_argument("--bf16-nonexp", action="store_true", help="Exact BF16 non-experts reference mode")
    ap.add_argument("--no-docker", action="store_true", help="Run tobu-nemochonk directly on host without Docker")
    ap.add_argument("--docker-image", default="tobu-build:gfx1151")
    ap.add_argument("--cache-max-gb", type=float, default=20.0, help="Prefix snapshot LRU RAM budget in GiB")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[tobu-mistral5-nano] Loading tekken-num3 tokenizer from {args.model}...", file=sys.stderr, flush=True)
    tok = TekkenTokenizer.from_gguf(args.model)
    print(f"[tobu-mistral5-nano] Tokenizer ready in {time.perf_counter()-t0:.2f}s (vocab={tok.vocab_size})", file=sys.stderr, flush=True)

    preset = "bf16-ref" if args.bf16_nonexp else ("fast" if args.fast else "q8-default")
    engine = NemoEngineClient(
        bin_path=args.bin,
        model_path=args.model,
        context_length=args.context,
        batch_size=args.batch,
        draft_depth=args.draft,
        fast_mode=args.fast,
        bf16_nonexp=args.bf16_nonexp,
        use_docker=not args.no_docker,
        docker_image=args.docker_image,
        cache_max_gb=args.cache_max_gb,
        mmproj_path=args.mmproj,
    )
    print(
        f"[tobu-mistral5-nano] Starting engine (preset={preset}, ctx={args.context}, batch={args.batch}, draft={args.draft}, cache={args.cache_max_gb} GiB)...",
        file=sys.stderr, flush=True,
    )
    engine.start()
    print(f"[tobu-mistral5-nano] Engine ready in {time.perf_counter()-t0:.2f}s!", file=sys.stderr, flush=True)

    state = ServerState(engine=engine, tok=tok, model_id=args.model_id, preset_name=preset)
    srv = NemoHTTPServer((args.host, args.port), state)

    def _shutdown(signum, _frame):
        print(f"[tobu-mistral5-nano] Caught signal {signum}, shutting down...", file=sys.stderr, flush=True)
        srv.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"[tobu-mistral5-nano] Listening on http://{args.host}:{args.port} (model_id={args.model_id}, OpenAI + Anthropic + /tobu/metrics)", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        engine.stop()
        print("[tobu-mistral5-nano] Clean exit.", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
