#!/usr/bin/env python3
"""tobu-mistral5-nano: Production multi-slot OpenAI + Anthropic Messages server for Mistral 5 Nano (gfx1151).

Feature parity with the Qwen4 serving stack:
  - Multi-slot continuous batching (default 4 slots, configurable --slots / TOBU_SLOTS, up to 512K/slot)
  - Shared paged KV pool (11.25 KiB/tok, queue instead of OOM, zero deadlocks)
  - In-RAM + SSD persistent prefix cache (--disk-dir / TOBU_NEMO_DISK_DIR, survives server restarts)
  - Priority lanes & classes (reuses server/lanes.py: judge > customer > chat > batch > background, reserved
    --priority-slots, PriorityAuth, WFQ, aging, 429/529 + Retry-After)
  - Optional API auth (--token / TOBU_API_KEY, Bearer / x-api-key / HttpOnly /chat cookie)
  - Thinking-loop brake (reuses server/loop_brake.py, TOBU_LOOP_BRAKE=1)
  - OpenAI (/v1/chat/completions, /v1/models, /models), Anthropic (/v1/messages, /v1/messages/count_tokens),
    Browser chat (/, /chat, /chat/info, /chat/ready/tobu), Ops (/health, /props, /metrics, /tobu/metrics)

Zero third-party Python dependencies (Python 3 stdlib only). Host-independent.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hmac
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
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
SHARED_SERVER = REPO_ROOT / "server"   # lanes.py, loop_brake.py, chat.html; a flat deploy has them next to this file
for p in (str(SHARED_SERVER), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import lanes       # noqa: E402
import loop_brake  # noqa: E402
import nemo_card  # noqa: E402
from nemo_engine import ClientDisconnectedError, EngineDiedError, NemoEngineClient, RequestHandle, SyncStats  # noqa: E402
from nemo_format import (  # noqa: E402
    NemoStreamParser,
    anthropic_to_canonical,
    encode_nemochonk_prompt,
)
from tekken_tok import TekkenTokenizer  # noqa: E402

SERVER_VERSION = "0.7"
CHAT_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:"


def _rand_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def _parse_json_obj(s: str) -> dict[str, Any]:
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {"value": v}
    except Exception:
        return {"raw": s}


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
    """Multi-slot request tracker + priority-lane telemetry for /health and /tobu/metrics (HT-1)."""

    def __init__(self, model_id: str, preset_name: str, total_slots: int, lane_mgr: lanes.Lanes, engine: NemoEngineClient):
        self.model_id = model_id
        self.preset_name = preset_name
        self.total_slots = max(1, int(total_slots))
        self.lane_mgr = lane_mgr
        self.engine = engine
        self._lock = threading.Lock()
        self._active: dict[str, LiveRequest] = {}
        self._queued: dict[str, LiveRequest] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=200)
        self.loop_brake_stats = {"fired": 0, "line": 0, "window": 0}

    def mark_queued(self, req: LiveRequest):
        with self._lock:
            req.state = "queued"
            self._queued[req.request_id] = req

    def mark_active(self, req: LiveRequest):
        with self._lock:
            self._queued.pop(req.request_id, None)
            req.state = "prefill"
            req.t_start = time.time()
            req.mono_start = time.perf_counter()
            self._active[req.request_id] = req

    def update_prefill(self, req: LiveRequest, done: int, total: int):
        with self._lock:
            if req.request_id in self._active:
                req.state = "prefill"
                req.prefill_done = done
                req.prefill_total = total

    def update_decode(self, req: LiveRequest, total_tokens: int, cycle_tokens: int, now_mono: float):
        with self._lock:
            if req.request_id in self._active:
                req.state = "decode"
                req.tokens = total_tokens
                req._dec_win.append((now_mono, cycle_tokens))
                if len(req._dec_win) >= 2:
                    dt = req._dec_win[-1][0] - req._dec_win[0][0]
                    if dt > 0.02:
                        toks = sum(c for _, c in list(req._dec_win)[1:])
                        req.tok_s = round(toks / dt, 2)
                elif req.mono_start > 0:
                    dt = max(now_mono - req.mono_start, 1e-3)
                    req.tok_s = round(total_tokens / dt, 2)

    def finish_request(self, req: LiveRequest, record: dict[str, Any] | None = None):
        with self._lock:
            self._queued.pop(req.request_id, None)
            self._active.pop(req.request_id, None)
            if record is not None:
                self._recent.appendleft(record)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            busy = len(self._active)
            qdepth = len(self._queued)
        return {
            "slots_busy": busy,
            "slots_total": self.total_slots,
            "active_requests": busy,
            "queue_depth": qdepth,
            "slots": self.engine.slot_info(),
            "kv_pool": self.engine.kv_pool_info(),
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
            actives = list(self._active.values())
            queued = sorted(self._queued.values(), key=lambda r: (lanes.CLASSES.index(r.req_class) if r.req_class in lanes.CLASSES else 2, r.t_enqueue))
            recent_all = list(self._recent)
            lb = dict(self.loop_brake_stats)

        live_reqs: list[dict[str, Any]] = []
        tok_s_now = 0.0
        for act in actives:
            elapsed = max(0.0, now_mono - act.mono_start) if act.mono_start else 0.0
            if act.state == "decode":
                tok_s_now += act.tok_s
            eta_s = None
            if act.state == "prefill" and act.prefill_total > act.prefill_done and elapsed > 0.1 and act.prefill_done > 0:
                rate = act.prefill_done / elapsed
                if rate > 1.0:
                    eta_s = round((act.prefill_total - act.prefill_done) / rate, 1)
            live_reqs.append({
                "request_id": act.request_id,
                "client_ip": act.client_ip,
                "harness": act.harness,
                "class": act.req_class,
                "state": act.state,
                "tokens": act.tokens,
                "elapsed_s": round(elapsed, 2),
                "tok_s": act.tok_s if act.state == "decode" else 0.0,
                "prefill_done": act.prefill_done,
                "prefill_total": act.prefill_total,
                "prefill_eta_s": eta_s,
                "queue_pos": 0,
            })
        for idx, qreq in enumerate(queued, start=1):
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

        lane_snap = self.lane_mgr.info()
        classes = lane_snap.get("classes", {})
        slots_busy = len(actives)
        waiting = len(queued)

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
                "slots_total": self.total_slots,
                "active_requests": slots_busy,
                "queue_depth": waiting,
                "tok_s_now": round(tok_s_now, 2),
                "requests": live_reqs,
                "classes": classes,
                "slots": self.engine.slot_info(),
                "kv_pool": self.engine.kv_pool_info(),
                "prefix_cache": self.engine.telemetry(),
                "loop_brake": lb,
            },
            "lanes": lane_snap,
            "classes": classes,
            "requests": filtered,
        }


# Switches of the engine process, handed into its container (edition README, "Switches")
ENGINE_SWITCHES = ("TOBU_NEMO_HEAD_CUT", "TOBU_NEMO_DOWN_COL")
# Switches that only count together with a Radeon AI PRO R9700 (preset "r9700"). Without the card none of them is used.
CARD_SWITCHES = (
    "TOBU_NEMO_SPLIT_R9700", "TOBU_NEMO_SPLIT_HOT_EXPERTS_GB", "TOBU_NEMO_SPLIT_ROUTE_FILE", "TOBU_NEMO_SPLIT_ROUTE_SAVE",
    "TOBU_NEMO_SPLIT_DYNAMIC_LB", "TOBU_NEMO_SPLIT_EXACT_REDUCE", "TOBU_NEMO_SPLIT_LB_IGPU_US", "TOBU_NEMO_SPLIT_LB_DENSE_SUB_US",
    "TOBU_NEMO_SPLIT_PF_BF16", "TOBU_NEMO_SPLIT_PF_I2R_BF16", "TOBU_NEMO_SPLIT_PF_OVERLAP", "TOBU_NEMO_SPLIT_PF_CARD",
    "TOBU_NEMO_SPLIT_PROF", "TOBU_NEMO_MTP_CAP_DEPTH", "TOBU_NEMO_HEAD_ROW_CUT", "TOBU_NEMO_BATCH_SPEC",
)
ENGINE_CALL_LIMIT_S = 120.0     # with the card: the engine is given up after this silence (longest real answer: about 25 s)


def _on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "no", "off")


def engine_settings(args: argparse.Namespace, card: bool) -> dict[str, Any]:
    """What NemoEngineClient gets for this machine: with the card, or on Strix Halo alone."""
    names = ENGINE_SWITCHES + (CARD_SWITCHES if card else ())
    env = {k: os.environ[k] for k in names if os.environ.get(k)}
    out: dict[str, Any] = {"extra_env": env, "draft_depth": args.draft, "kv_pool_tokens": args.kv_pool_tokens}
    if card:
        route = Path(env.get("TOBU_NEMO_SPLIT_ROUTE_FILE") or HERE.parent / "data" / "expert_counts.bin")
        if route.is_file():
            env["TOBU_NEMO_SPLIT_ROUTE_FILE"] = str(route.resolve())
        if env.get("TOBU_NEMO_SPLIT_ROUTE_SAVE"):
            env["TOBU_NEMO_SPLIT_ROUTE_SAVE"] = str(Path(env["TOBU_NEMO_SPLIT_ROUTE_SAVE"]).resolve())
        out["kv_pool_tokens"] = args.kv_pool_tokens or args.context    # the card has no room for the pool of 1M tokens
        out["batch_spec"] = _on("TOBU_NEMO_BATCH_SPEC")
        out["call_limit_s"] = ENGINE_CALL_LIMIT_S
        return out
    out["drop_env"] = CARD_SWITCHES
    if _on("TOBU_NEMO_SPLIT_R9700"):
        out["draft_depth"] = min(args.draft, 3)     # the default without the card
    igpu = nemo_card.igpu_index()                   # more than one GPU: the model has to go to the built-in one
    if igpu is not None and not os.environ.get("ROCR_VISIBLE_DEVICES") and not os.environ.get("HIP_VISIBLE_DEVICES"):
        env["ROCR_VISIBLE_DEVICES"] = str(igpu)
    return out


def check_card(args: argparse.Namespace) -> nemo_card.Report:
    """Look before the start whether the card can be used, and say it."""
    r = nemo_card.check(args.kv_pool_tokens or args.context, float(os.environ.get("TOBU_NEMO_SPLIT_HOT_EXPERTS_GB") or 0),
                        os.environ.get("TOBU_NEMO_SPLIT_ROUTE_FILE", ""))
    print("[tobu-mistral5-nano] Strix Halo + Radeon AI PRO R9700:\n" + "\n".join(r.lines()), file=sys.stderr, flush=True)
    return r


def without_card(why: str) -> None:
    print(f"[tobu-mistral5-nano] THE CARD IS NOT USED: {why}\n"
          "[tobu-mistral5-nano] Going on with Strix Halo alone: same answers, about half the speed. Guide: docs/R9700.md",
          file=sys.stderr, flush=True)


class ServerState:
    def __init__(
        self,
        engine: NemoEngineClient,
        tok: TekkenTokenizer,
        model_id: str,
        preset_name: str,
        lane_mgr: lanes.Lanes,
        prio_auth: lanes.PriorityAuth,
        default_class: str = "chat",
        api_token: str = "",
        lb_cfg: loop_brake.Config | None = None,
        trust_class_header: bool = False,
    ):
        self.engine = engine
        self.tok = tok
        self.model_id = model_id
        self.preset_name = preset_name
        self.lane_mgr = lane_mgr
        self.prio_auth = prio_auth
        self.default_class = default_class if default_class in lanes.CLASSES else "chat"
        self.api_token = api_token
        self.card: dict[str, Any] = {"wanted": False, "used": False}   # Radeon AI PRO R9700, set by main()
        self.chat_cookie = secrets.token_hex(24) if api_token else ""
        self.lb_cfg = lb_cfg or loop_brake.Config.from_env()
        self.trust_class_header = trust_class_header
        self.created_ts = int(time.time())
        self.ready = True
        self.tracker = RequestTracker(
            model_id=model_id,
            preset_name=preset_name,
            total_slots=lane_mgr.total,
            lane_mgr=lane_mgr,
            engine=engine,
        )
        chat_path = next((d / "chat.html" for d in (HERE, SHARED_SERVER) if (d / "chat.html").is_file()), HERE / "chat.html")
        self.chat_html = chat_path.read_text(encoding="utf-8") if chat_path.is_file() else "<h1>tobu-mistral5-nano</h1>"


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

    def _peer_ip(self) -> str:
        return self.client_address[0] if self.client_address else "unknown"

    def _client_ip(self) -> str:
        xff = self.headers.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
        return self._peer_ip()

    def _is_disconnected(self) -> bool:
        return _is_socket_closed(getattr(self, "connection", None))

    def _check_auth(self, path: str, qs: dict[str, list[str]]) -> tuple[bool, bool]:
        """Returns (authorized, should_set_chat_cookie). /health is open."""
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        if not st.api_token or path in ("/health", "/v1/health"):
            return True, False
        auth = self.headers.get("Authorization") or ""
        tok = ""
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
        if not tok:
            tok = (self.headers.get("x-api-key") or "").strip()
        if tok and hmac.compare_digest(tok, st.api_token):
            return True, False
        # /chat cookie auth or ?token=
        ck_hdr = self.headers.get("Cookie") or ""
        if ck_hdr and st.chat_cookie:
            ck = SimpleCookie()
            try:
                ck.load(ck_hdr)
                if "tobu_chat" in ck and hmac.compare_digest(ck["tobu_chat"].value, st.chat_cookie):
                    return True, False
            except Exception:
                pass
        if path in ("", "/", "/chat"):
            qtok = (qs.get("token") or [""])[0]
            if qtok and hmac.compare_digest(qtok, st.api_token):
                return True, True
        return False, False

    def _resolve_class(self) -> tuple[str, str]:
        """Returns (client_key, req_class)."""
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        peer = self._peer_ip()
        label = (self.headers.get("X-Tobu-Priority") or self.headers.get("X-Tobu-Class") or "").strip()
        pkey = (self.headers.get("X-Tobu-Priority-Key") or "").strip()
        name, cls = st.prio_auth.identify(label, pkey, peer, default_class=st.default_class)
        if not cls and st.trust_class_header and label.lower() in lanes.CLASSES:
            cls = label.lower()
            name = name or peer
        if not cls:
            cls = st.default_class
        return (name or peer), cls

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, "
            "X-Tobu-Priority, X-Tobu-Priority-Key, X-Tobu-Class, X-Tobu-Sampling, X-Tobu-Harness",
        )

    def _send_json(self, status: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_error_json(
        self,
        status: int,
        msg: str,
        etype: str = "invalid_request_error",
        anthropic: bool = False,
        extra_headers: dict[str, str] | None = None,
    ):
        if anthropic:
            self._send_json(status, {"type": "error", "error": {"type": etype, "message": msg}}, extra_headers)
        else:
            self._send_json(status, {"error": {"message": msg, "type": etype, "code": status}}, extra_headers)

    def _begin_sse(self):
        self._sse_open = True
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

    def _sse_error(self, msg: str, code: int, anthropic: bool) -> bool:
        """The error as the last event of a stream that has begun. -> False: nothing has been sent yet."""
        if not self._sse_open:
            return False
        if anthropic:
            ev = "event: error\ndata: " + json.dumps({"type": "error", "error": {"type": "api_error", "message": msg}}, ensure_ascii=False)
        else:
            ev = "data: " + json.dumps({"error": {"message": msg, "type": "server_error", "code": code}}, ensure_ascii=False)
        try:
            self._write_sse_chunk(ev + "\n\n")
            self._end_sse()
        except OSError:
            pass
        return True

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
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)
        st: ServerState = self.server.state  # type: ignore[attr-defined]

        ok, set_ck = self._check_auth(path, qs)
        if not ok:
            self._send_error_json(401, "unauthorized", etype="authentication_error", anthropic=path.startswith("/v1/messages"))
            return

        if path in ("/", "/chat"):
            body = st.chat_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CHAT_CSP)
            if set_ck and st.chat_cookie:
                self.send_header("Set-Cookie", f"tobu_chat={st.chat_cookie}; HttpOnly; SameSite=Strict; Path=/")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        if path == "/chat/info":
            self._send_json(200, {
                "tokens_fit": st.engine.max_ctx,
                "model_max_context": st.engine.max_ctx,
                "memory_pressure": 1,
            })
            return
        if path == "/chat/ready" or path.startswith("/chat/ready/"):
            if not st.ready or not st.engine.alive():
                self._send_json(503, {"error": {"message": "tobu is still starting", "type": "unavailable"}})
            else:
                self._send_json(200, {"ready": True})
            return

        if path in ("/health", "/v1/health"):
            if not st.engine.alive():
                self._send_json(503, {"status": "engine_dead", "model": st.model_id})
                return
            hs = st.tracker.health_summary()
            tel = st.engine.telemetry()
            self._send_json(200, {
                "status": "ok",
                "model": st.model_id,
                "preset": st.preset_name,
                "engine": f"tobu-mistral5-nano {SERVER_VERSION}",
                "context_length": st.engine.max_ctx,
                "draft_depth": st.engine.draft_depth,
                "vision": st.engine.has_vision,
                **hs,
                "prefix_cache": tel,
                **({"card": {**st.card, **st.engine.card}} if st.card.get("wanted") else {}),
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
                "model_alias": st.model_id,
                "model_path": st.model_id,
                "n_ctx": st.engine.max_ctx,
                "total_slots": st.lane_mgr.total,
                "default_generation_settings": {
                    "n_ctx": st.engine.max_ctx,
                },
                "modalities": {"vision": st.engine.has_vision, "audio": False},
            })
        elif path in ("/v1/models", "/models"):
            if self.headers.get("anthropic-version"):
                data = [{
                    "type": "model",
                    "id": st.model_id,
                    "display_name": st.model_id,
                    "created_at": "2026-12-19T00:00:00Z",
                }]
                self._send_json(200, {"data": data, "has_more": False, "first_id": data[0]["id"], "last_id": data[-1]["id"]})
            else:
                data = [{
                    "id": st.model_id,
                    "object": "model",
                    "created": st.created_ts,
                    "owned_by": "tobu",
                    "max_model_len": st.engine.max_ctx,
                    "capabilities": {
                        "vision": st.engine.has_vision,
                    },
                }]
                self._send_json(200, {"object": "list", "data": data})
        else:
            self._send_error_json(404, f"Not found: {path}")

    _sse_open = False

    def do_POST(self):
        self._sse_open = False
        parsed = urlsplit(self.path)
        path = parsed.path.rstrip("/")
        qs = parse_qs(parsed.query)
        ok, _ = self._check_auth(path, qs)
        if not ok:
            self._send_error_json(401, "unauthorized", etype="authentication_error", anthropic=path.startswith("/v1/messages"))
            return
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
        except EngineDiedError as e:
            if not self._sse_error(str(e), 503, path.startswith("/v1/messages")):
                self._send_error_json(503, str(e), etype="api_error", anthropic=path.startswith("/v1/messages"))
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            if not self._sse_error(str(e), 500, path.startswith("/v1/messages")):
                self._send_error_json(500, str(e), etype="api_error", anthropic=path.startswith("/v1/messages"))

    # -------------------- Sampling Parameter Extraction --------------------

    @staticmethod
    def _extract_sampling(req: dict[str, Any], headers=None) -> dict[str, Any]:
        eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
        temp = req.get("temperature")
        if temp is None:
            xs = (headers.get("X-Tobu-Sampling") or "").strip().lower() if headers else ""
            temp = 0.0 if xs == "greedy" else 1.0  # Mistral 5 Nano model card default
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
        img_enc = st.engine.encode_image if (use_vision and st.engine.has_vision) else None
        return encode_nemochonk_prompt(
            st.tok, messages, tools, effort, json_schema,
            allow_vision=False, image_encoder=img_enc,
        )

    def _acquire_lane(
        self, live_req: LiveRequest, client_key: str, req_class: str, anthropic: bool
    ) -> threading.Event | None:
        """Acquire a slot through server/lanes.py. Returns done_ev to set on completion, or None if 429/529 sent."""
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        admitted_ev = threading.Event()
        done_ev = threading.Event()
        dropped: list[str | None] = [None]
        st.tracker.mark_queued(live_req)

        def _worker():
            admitted_ev.set()
            done_ev.wait()

        def _on_drop(why: str):
            dropped[0] = why
            admitted_ev.set()

        try:
            st.lane_mgr.submit(_worker, cls=req_class, client=client_key, tag=live_req.request_id, on_drop=_on_drop)
        except lanes.QueueFull as qf:
            st.tracker.finish_request(live_req, None)
            ra = str(st.lane_mgr.retry_after(req_class))
            status = 529 if anthropic else 429
            etype = "overloaded_error" if anthropic else "rate_limit_error"
            self._send_error_json(status, str(qf), etype=etype, anthropic=anthropic, extra_headers={"Retry-After": ra})
            return None

        while not admitted_ev.wait(timeout=0.15):
            if self._is_disconnected():
                if st.lane_mgr.cancel(live_req.request_id):
                    st.tracker.finish_request(live_req, None)
                    raise ClientDisconnectedError("client disconnected while queued in lanes")
                # Already admitted just before cancel -> release cleanly
                admitted_ev.wait(timeout=2.0)
                done_ev.set()
                st.tracker.finish_request(live_req, None)
                raise ClientDisconnectedError("client disconnected right on lane admission")

        if dropped[0] is not None:
            st.tracker.finish_request(live_req, None)
            if dropped[0] == "wait":
                ra = str(st.lane_mgr.retry_after(req_class))
                status = 529 if anthropic else 429
                etype = "overloaded_error" if anthropic else "rate_limit_error"
                self._send_error_json(
                    status,
                    f"queue wait limit exceeded for class {req_class}",
                    etype=etype,
                    anthropic=anthropic,
                    extra_headers={"Retry-After": ra},
                )
                return None
            raise ClientDisconnectedError(f"dropped from queue: {dropped[0]}")

        st.tracker.mark_active(live_req)
        return done_ev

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

        sp = self._extract_sampling(req, self.headers)
        stream = bool(req.get("stream", False))
        stream_opts = req.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", True))

        cmpl_id = _rand_id("chatcmpl")
        created = int(time.time())
        model_name = str(req.get("model") or st.model_id)
        client_key, req_class = self._resolve_class()
        prio_rank = lanes.CLASSES.index(req_class) if req_class in lanes.CLASSES else 2

        prompt_ids, sys_prefix_len = self._encode_prompt(
            messages, tools, effort, json_schema, use_vision=st.engine.has_vision
        )
        if len(prompt_ids) >= st.engine.max_ctx:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_context {st.engine.max_ctx}")

        live_req = LiveRequest(
            request_id=cmpl_id,
            client_ip=self._client_ip(),
            harness=_infer_harness(self.headers),
            api="openai",
            req_class=req_class,
            prefill_total=len(prompt_ids),
        )
        done_ev = self._acquire_lane(live_req, client_key, req_class, anthropic=False)
        if done_ev is None:
            return

        rec: dict[str, Any] | None = None
        handle: RequestHandle | None = None
        try:
            t_req0 = time.perf_counter()
            handle = st.engine.submit_request(
                job_id=cmpl_id,
                prompt_ids=prompt_ids,
                system_prefix_len=sys_prefix_len,
                sample_params=sp,
                max_tokens=sp["max_tokens"],
                priority_rank=prio_rank,
                progress_cb=lambda d, tot: st.tracker.update_prefill(live_req, d, tot),
                cancel_cb=self._is_disconnected,
            )
            sync_st: SyncStats = handle.wait_sync()
            parser = NemoStreamParser(st.tok, stop_sequences=sp["stop"])
            brake = loop_brake.LoopBrake(st.lb_cfg) if st.lb_cfg.enabled else None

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
            brake_fired = False
            peak_conc = max(1, st.tracker.active_count())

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

            for toks, stopped, meta in handle.iter_cycles():
                now_m = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now_m - t_req0) * 1000.0
                req_drafted += int(meta.get("drafted", 0))
                req_accepted += int(meta.get("accepted", 0))
                peak_conc = max(peak_conc, int(meta.get("batch", 1)), st.tracker.active_count())
                for tid in toks:
                    comp_tokens += 1
                    evts = parser.push(tid)
                    if parser.state == NemoStreamParser.STATE_THINK:
                        thinking_tokens += 1
                    if brake is not None:
                        for et, pl in evts:
                            if et == "thinking" and brake.feed(pl):
                                brake_fired = True
                                st.tracker.loop_brake_stats["fired"] += 1
                                if brake.fired in ("line", "window"):
                                    st.tracker.loop_brake_stats[brake.fired] += 1
                                break
                    emit_oai_events(evts)
                    if aborted or brake_fired or parser.stopped_by_seq is not None:
                        break
                st.tracker.update_decode(live_req, comp_tokens, len(toks), now_m)
                if not aborted and self._is_disconnected():
                    aborted = True
                if stopped:
                    hit_eos = True
                    break
                if aborted or brake_fired or parser.stopped_by_seq is not None:
                    handle.cancel()
                    break

            emit_oai_events(parser.finish())
            gen_s = max(time.perf_counter() - t_gen0, 1e-6)

            if aborted:
                finish_reason = "aborted"
            elif parser.tool_calls:
                finish_reason = "tool_calls"
            elif hit_eos or brake_fired or parser.stopped_by_seq is not None:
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
                "class": req_class,
                "api": "openai",
                "finish": finish_reason,
                "prompt_tokens": sync_st.prompt_tokens,
                "completion_tokens": comp_tokens,
                "ttft_ms": round(ttft_ms or 0.0, 2),
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "thinking_tokens": thinking_tokens,
                "mtp_accept": round(req_accepted / req_drafted, 4) if req_drafted > 0 else None,
                "concurrency": peak_conc,
                "cache_hit_tokens": sync_st.cached_tokens,
                "cache_hit_type": sync_st.hit_type,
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
                "class": req_class,
                "concurrency": peak_conc,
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
            if handle is not None:
                handle.cancel()
            if rec is None:
                rec = {
                    "request_id": cmpl_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "class": req_class,
                    "api": "openai",
                    "finish": "aborted",
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": live_req.tokens,
                    "ttft_ms": None,
                    "prefill_tps": None,
                    "decode_tps": None,
                    "thinking_tokens": 0,
                    "mtp_accept": None,
                    "concurrency": max(1, st.tracker.active_count()),
                    "cache_hit_tokens": 0,
                }
            raise
        finally:
            st.tracker.finish_request(live_req, rec)
            done_ev.set()

    # -------------------- Anthropic /v1/messages & /v1/messages/count_tokens --------------------

    def _handle_anthropic_count_tokens(self):
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        req = self._read_json_body()
        messages, tools, effort, schema = anthropic_to_canonical(req)
        prompt_ids, _ = self._encode_prompt(messages, tools, effort, schema, use_vision=st.engine.has_vision)
        self._send_json(200, {"input_tokens": len(prompt_ids)})

    def _handle_anthropic_messages(self):
        st: ServerState = self.server.state  # type: ignore[attr-defined]
        req = self._read_json_body()
        messages, tools, effort, schema = anthropic_to_canonical(req)
        sp = self._extract_sampling(req, self.headers)
        stream = bool(req.get("stream", False))
        msg_id = _rand_id("msg")
        model_name = str(req.get("model") or st.model_id)
        client_key, req_class = self._resolve_class()
        prio_rank = lanes.CLASSES.index(req_class) if req_class in lanes.CLASSES else 2

        prompt_ids, sys_prefix_len = self._encode_prompt(
            messages, tools, effort, schema, use_vision=st.engine.has_vision
        )
        if len(prompt_ids) >= st.engine.max_ctx:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_context {st.engine.max_ctx}")

        live_req = LiveRequest(
            request_id=msg_id,
            client_ip=self._client_ip(),
            harness=_infer_harness(self.headers),
            api="anthropic",
            req_class=req_class,
            prefill_total=len(prompt_ids),
        )
        done_ev = self._acquire_lane(live_req, client_key, req_class, anthropic=True)
        if done_ev is None:
            return

        rec: dict[str, Any] | None = None
        handle: RequestHandle | None = None
        try:
            t_req0 = time.perf_counter()
            handle = st.engine.submit_request(
                job_id=msg_id,
                prompt_ids=prompt_ids,
                system_prefix_len=sys_prefix_len,
                sample_params=sp,
                max_tokens=sp["max_tokens"],
                priority_rank=prio_rank,
                progress_cb=lambda d, tot: st.tracker.update_prefill(live_req, d, tot),
                cancel_cb=self._is_disconnected,
            )
            sync_st: SyncStats = handle.wait_sync()
            parser = NemoStreamParser(st.tok, stop_sequences=sp["stop"])
            brake = loop_brake.LoopBrake(st.lb_cfg) if st.lb_cfg.enabled else None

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
            brake_fired = False
            peak_conc = max(1, st.tracker.active_count())

            cur_blk_idx = -1
            cur_blk_type: str | None = None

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

            for toks, stopped, meta in handle.iter_cycles():
                now_m = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now_m - t_req0) * 1000.0
                req_drafted += int(meta.get("drafted", 0))
                req_accepted += int(meta.get("accepted", 0))
                peak_conc = max(peak_conc, int(meta.get("batch", 1)), st.tracker.active_count())
                for tid in toks:
                    comp_tokens += 1
                    evts = parser.push(tid)
                    if parser.state == NemoStreamParser.STATE_THINK:
                        thinking_tokens += 1
                    if brake is not None:
                        for et, pl in evts:
                            if et == "thinking" and brake.feed(pl):
                                brake_fired = True
                                st.tracker.loop_brake_stats["fired"] += 1
                                if brake.fired in ("line", "window"):
                                    st.tracker.loop_brake_stats[brake.fired] += 1
                                break
                    emit_anth_events(evts)
                    if aborted or brake_fired or parser.stopped_by_seq is not None:
                        break
                st.tracker.update_decode(live_req, comp_tokens, len(toks), now_m)
                if not aborted and self._is_disconnected():
                    aborted = True
                if stopped:
                    hit_eos = True
                    break
                if aborted or brake_fired or parser.stopped_by_seq is not None:
                    handle.cancel()
                    break

            emit_anth_events(parser.finish())
            close_open_block()
            gen_s = max(time.perf_counter() - t_gen0, 1e-6)

            if aborted:
                stop_reason = "aborted"
            elif parser.tool_calls:
                stop_reason = "tool_use"
            elif parser.stopped_by_seq is not None:
                stop_reason = "stop_sequence"
            elif hit_eos or brake_fired:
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
                "class": req_class,
                "api": "anthropic",
                "finish": stop_reason,
                "prompt_tokens": sync_st.prompt_tokens,
                "completion_tokens": comp_tokens,
                "ttft_ms": round(ttft_ms or 0.0, 2),
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "thinking_tokens": thinking_tokens,
                "mtp_accept": round(req_accepted / req_drafted, 4) if req_drafted > 0 else None,
                "concurrency": peak_conc,
                "cache_hit_tokens": sync_st.cached_tokens,
                "cache_hit_type": sync_st.hit_type,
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
            if handle is not None:
                handle.cancel()
            if rec is None:
                rec = {
                    "request_id": msg_id,
                    "t": round(time.time(), 3),
                    "t_start": round(live_req.t_start, 3),
                    "client_ip": live_req.client_ip,
                    "harness": live_req.harness,
                    "class": req_class,
                    "api": "anthropic",
                    "finish": "aborted",
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": live_req.tokens,
                    "ttft_ms": None,
                    "prefill_tps": None,
                    "decode_tps": None,
                    "thinking_tokens": 0,
                    "mtp_accept": None,
                    "concurrency": max(1, st.tracker.active_count()),
                    "cache_hit_tokens": 0,
                }
            raise
        finally:
            st.tracker.finish_request(live_req, rec)
            done_ev.set()


def main():
    ap = argparse.ArgumentParser(description="tobu-mistral5-nano multi-slot OpenAI + Anthropic server")
    ap.add_argument("--bin", required=True, help="Path to tobu-mistral5-nano binary")
    ap.add_argument("--model", required=True, help="Path to NemoChonk-Nano MXFP4 GGUF")
    ap.add_argument("--mmproj", default=None, help="Optional path to mmproj-NemoChonk-Nano-*-BF16.gguf for Pixtral vision")
    ap.add_argument("--model-id", default="mistral5-nano", help="Exposed model ID")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--context", type=int, default=524288, help="Max context tokens per slot (default 524288 = 512K)")
    ap.add_argument("--slots", type=int, default=int(os.environ.get("TOBU_SLOTS", "4")), help="Normal concurrent slots (default 4)")
    ap.add_argument("--priority-slots", type=int, default=int(os.environ.get("TOBU_PRIORITY_SLOTS", "0")), help="Extra slots reserved for judge priority class")
    ap.add_argument("--kv-pool-tokens", type=int, default=int(os.environ.get("TOBU_NEMO_KV_POOL_TOKENS", "0")), help="Shared paged KV pool size in tokens (0 = auto ~1M tokens)")
    ap.add_argument("--batch", type=int, default=4096, help="Prefill chunk size (2048 or 4096)")
    ap.add_argument("--draft", type=int, default=3, help="MTP draft depth (0..5, >=3 uses PlanTree2, default 3)")
    ap.add_argument("--fast", action="store_true", help="Enable validated T5_planar fast mode")
    ap.add_argument("--bf16-nonexp", action="store_true", help="Exact BF16 non-experts reference mode")
    ap.add_argument("--no-docker", action="store_true", help="Run tobu-mistral5-nano directly on host without Docker")
    ap.add_argument("--docker-image", default="tobu-build:gfx1151")
    ap.add_argument("--cache-max-gb", type=float, default=20.0, help="Prefix snapshot LRU RAM budget in GiB")
    ap.add_argument("--disk-dir", default=os.environ.get("TOBU_NEMO_DISK_DIR") or os.environ.get("TOBU_FNX_DISK_DIR") or "", help="Optional SSD directory for persistent prefix cache snapshots")
    ap.add_argument("--disk-max-gb", type=float, default=float(os.environ.get("TOBU_NEMO_DISK_GB", "40")), help="SSD prefix cache budget in GiB")
    ap.add_argument("--token", default=os.environ.get("TOBU_API_KEY", ""), help="Optional API bearer / x-api-key token")
    ap.add_argument("--priority-keys", default=os.environ.get("TOBU_PRIORITY_KEYS", ""), help="PriorityAuth keys file (<name> <sha256> [<class>])")
    ap.add_argument("--priority-allow-ip", action="append", default=[], help="Peer IP allowed for judge priority with X-Tobu-Priority")
    ap.add_argument("--class-weights", default="", help="WFQ class weights, e.g. customer=4,chat=2,batch=1")
    ap.add_argument("--class-queue-max", default="", help="Max queue depth per class")
    ap.add_argument("--class-queue-wait", default="", help="Max queue wait seconds per class")
    ap.add_argument("--class-max-running", default="", help="Max running requests per class")
    ap.add_argument("--class-aging", type=float, default=0.0, help="Aging seconds before lower class gets promoted")
    ap.add_argument("--default-class", default="chat", help="Default request class (judge|customer|chat|batch|background)")
    ap.add_argument("--trust-class-header", action="store_true", help="Allow X-Tobu-Priority/X-Tobu-Class without PriorityAuth key (testing/trusted LAN)")
    args = ap.parse_args()

    total_slots = max(1, min(8, args.slots + max(0, args.priority_slots)))

    t0 = time.perf_counter()
    print(f"[tobu-mistral5-nano] Loading tekken-num3 tokenizer from {args.model}...", file=sys.stderr, flush=True)
    tok = TekkenTokenizer.from_gguf(args.model)
    print(f"[tobu-mistral5-nano] Tokenizer ready in {time.perf_counter()-t0:.2f}s (vocab={tok.vocab_size})", file=sys.stderr, flush=True)

    preset = "bf16-ref" if args.bf16_nonexp else ("fast" if args.fast else "q8-default")
    want_card = _on("TOBU_NEMO_SPLIT_R9700")
    card_report = check_card(args) if want_card else None
    card_state: dict[str, Any] = {"wanted": want_card, "used": False}
    use_card = card_report is not None and card_report.ok
    if card_report is not None:
        card_state.update(link=card_report.link, warnings=card_report.warnings)
        if not use_card:
            card_state["why_not"] = "; ".join(card_report.problems)
            without_card(card_state["why_not"])

    def make_engine(card: bool) -> NemoEngineClient:
        settings = engine_settings(args, card)
        print(
            f"[tobu-mistral5-nano] Starting engine (preset={preset}, slots={args.slots}+{args.priority_slots}, "
            f"ctx={args.context}, kv_pool={settings['kv_pool_tokens'] or 'auto'}, batch={args.batch}, draft={settings['draft_depth']}, "
            f"ram_cache={args.cache_max_gb} GiB, disk_dir={args.disk_dir or 'off'})...",
            file=sys.stderr, flush=True,
        )
        return NemoEngineClient(
            bin_path=args.bin,
            model_path=args.model,
            context_length=args.context,
            batch_size=args.batch,
            num_slots=total_slots,
            fast_mode=args.fast,
            bf16_nonexp=args.bf16_nonexp,
            use_docker=not args.no_docker,
            docker_image=args.docker_image,
            cache_max_gb=args.cache_max_gb,
            disk_dir=args.disk_dir or None,
            disk_max_gb=args.disk_max_gb,
            mmproj_path=args.mmproj,
            **settings,
        )

    engine = make_engine(use_card)
    watch = nemo_card.LinkWatch()
    try:
        if use_card:
            watch.start()
        engine.start()
        if use_card and not engine.card:
            raise RuntimeError("the engine does not know this card (older binary?)")
    except Exception as ex:
        engine.stop()
        if not use_card:
            raise
        use_card = False
        card_state["why_not"] = f"the engine did not start with it ({ex}); its own message is above"
        without_card(card_state["why_not"])
        engine = make_engine(False)
        engine.start()
    card_state["used"] = use_card
    link = watch.end()
    if use_card and link:                           # an idle link is slowed down, so only this value counts
        card_state["link"] = nemo_card.link_name(link)
        slow = nemo_card.slow_link(link)
        if slow and slow not in card_state["warnings"]:
            card_state["warnings"].append(slow)
        print(f"[tobu-mistral5-nano] Link to the card under load: {card_state['link']}" + (f"\n  WARNING: {slow}" if slow else ""),
              file=sys.stderr, flush=True)
    print(
        f"[tobu-mistral5-nano] Engine ready in {time.perf_counter()-t0:.2f}s! "
        f"KV pool: {engine.kv_pool_info()}",
        file=sys.stderr, flush=True,
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=total_slots, thread_name_prefix="nemo-lane")
    lane_mgr = lanes.Lanes(
        pool,
        normal=max(1, args.slots),
        reserved=max(0, args.priority_slots),
        weights=lanes.parse_class_map(args.class_weights, float, "class-weights") if args.class_weights else None,
        queue_max=lanes.parse_class_map(args.class_queue_max, int, "class-queue-max") if args.class_queue_max else None,
        queue_wait=lanes.parse_class_map(args.class_queue_wait, float, "class-queue-wait") if args.class_queue_wait else None,
        max_running=lanes.parse_class_map(args.class_max_running, int, "class-max-running") if args.class_max_running else None,
        aging_s=args.class_aging,
        default_class=args.default_class,
    )
    prio_auth = lanes.PriorityAuth(args.priority_keys, args.priority_allow_ip)

    state = ServerState(
        engine=engine,
        tok=tok,
        model_id=args.model_id,
        preset_name=preset,
        lane_mgr=lane_mgr,
        prio_auth=prio_auth,
        default_class=args.default_class,
        api_token=args.token,
        trust_class_header=args.trust_class_header,
    )
    state.card = card_state
    srv = NemoHTTPServer((args.host, args.port), state)
    stopping, lost = threading.Event(), threading.Event()

    def _watch_engine():
        """With the card a GPU that does not answer ends the engine. Without its engine the server is useless: let the
        requests end with their error, then exit with 1, so that systemd (Restart=on-failure) starts it again."""
        while engine.alive():
            if stopping.wait(0.25):
                return
        if stopping.is_set():
            return
        lost.set()
        print(f"[tobu-mistral5-nano] ENGINE LOST: {engine.fatal or 'process ended'}; the server ends", file=sys.stderr, flush=True)
        end = time.monotonic() + 5.0
        while state.tracker.active_count() and time.monotonic() < end:
            time.sleep(0.05)
        time.sleep(0.5)                             # the last answers are still being written
        srv.shutdown()

    if use_card:
        threading.Thread(target=_watch_engine, name="nemo-watch", daemon=True).start()

    def _shutdown(signum, _frame):
        stopping.set()
        print(f"[tobu-mistral5-nano] Caught signal {signum}, shutting down...", file=sys.stderr, flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(
        f"[tobu-mistral5-nano] Listening on http://{args.host}:{args.port} "
        f"(model_id={args.model_id}, slots={args.slots}+{args.priority_slots}, OpenAI + Anthropic + /chat + /tobu/metrics)",
        file=sys.stderr, flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        try:
            srv.server_close()
        finally:
            try:
                pool.shutdown(wait=False)
            finally:
                engine.stop()
        if lost.is_set():
            sys.stderr.flush()
            os._exit(1)                             # no waiting for threads that hang on the engine
        print("[tobu-mistral5-nano] Clean exit.", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
