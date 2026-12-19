#!/usr/bin/env python3
"""tobu gateway: one endpoint and port for all engines (front router of docs/MULTI-ENGINE.md, docs/GATEWAY.md).

    python3 -I server/gateway.py [--config gateway.json] [--bind 0.0.0.0] [--port 8080] [--token-file F | --no-auth]

Standard library only, no model code. Routes by the top-level `model` of

    POST /v1/chat/completions, /v1/completions          OpenAI
    POST /v1/messages, /v1/messages/count_tokens         Anthropic Messages

to a ready engine: local engines from the registry (`.tobu.d/<id>.env` installed -> 127.0.0.1:<serve.internal_port>)
and remote engines on other boxes (config `backends`, base URLs; their models come from GET /v1/models). Unknown names
go through the manifest aliases, then `aliases` (glob -> model id, "default" = default model, e.g. claude-* -> default).
The body is forwarded unchanged except for the `model` field when an alias was resolved (header
X-Tobu-Gateway-Adapted: model); responses stream through chunk by chunk, a client disconnect closes the upstream
connection (the engine frees its slot).

    GET /v1/models                       union of all engines (status ready/starting/down), Anthropic form with
                                         anthropic-version
    GET /health                          public: 200 if at least one engine is ready, else 503
    GET /tobu/gateway/metrics            live per engine: health, in flight, slots, queue, tok/s, TTFT
    GET /tobu/gateway/stats?window=day|week|14d|month|all    aggregates per model, source (client), host, day
    GET /tobu/metrics                    /tobu/metrics-compatible view (live summed over engines, requests as seen
                                         by the gateway), so existing dashboards can read the gateway unchanged

Readiness: requests go only to engines whose /health is 200. If none is ready, the request waits up to
`wait_ready_s` (an engine restarting) and then gets 503 + Retry-After with the reason. Statistics: one JSON line per
request in <stats_dir>/YYYY-MM-DD.jsonl (numbers and labels only, never prompt or response text). Auth: Bearer or
x-api-key, token from TOBU_GATEWAY_TOKEN or the token file (generated 0600 if missing); never logged.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import fnmatch
import hmac
import http.client
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = "0.1"
DEFAULTS = {
    "bind": "0.0.0.0",                 # LAN like the engines; auth is on by default
    "port": 8080,
    "auth": True,
    "token_file": "~/.config/tobu/gateway-token",
    "local_engines": "auto",           # "auto" = installed editions (.tobu.d/*.env), or a list of model ids, or []
    "local_host": "127.0.0.1",
    "local_token_file": "",            # token of the local engines, if they use one (else the client's is forwarded)
    "backends": [],                    # [{"name", "url", "host"?, "models"?, "anthropic"?, "token_env"?, "token_file"?}]
    "aliases": {"claude-*": "default"},
    "default_model": "",               # "" = registry default if served, else the first served model
    "wait_ready_s": 20.0,              # a request waits this long for an engine that is (re)starting
    "poll_s": 5.0,                     # health / models / metrics probe interval
    "connect_timeout_s": 3.0,
    "read_timeout_s": 1800.0,          # between two chunks of a response (long prefills send SSE keepalives)
    "stats_dir": "~/.local/share/tobu/gateway-stats",
    "timezone": "",                    # "" = system time zone; day files and windows use it
    "host_name": "",                   # `host` of local requests in the stats ("" = hostname)
    "client_names": {},                # client IP -> source label (only the label is stored, never the IP)
    "public_metrics": False,           # True: /tobu/gateway/* and /tobu/metrics without token (LAN dashboards)
    "max_body_mib": 256,
}
ROUTED = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens")
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "content-length", "host"}
FWD_REQ = ("content-type", "accept", "user-agent", "anthropic-version", "anthropic-beta")
LABEL_RE = re.compile(r"[^a-z0-9._-]+")
WINDOWS = {"day": 1, "week": 7, "14d": 14, "month": 30}
MAX_DECODE_TPS = 1000                  # like haus-dashboard inference-stats.mjs (HD-22): above = measuring artefact


def log(msg: str):
    print(f"gateway: {msg}", file=sys.stderr, flush=True)


def label(s: str, n: int = 48) -> str:
    return LABEL_RE.sub("-", (s or "").strip().lower()).strip("-")[:n]


# ---------------------------------------------------------------------------------------------------------- backends
class Backend:
    """One engine endpoint (local or remote). `token` is a secret: never logged, never in a response."""

    def __init__(self, name, url, *, host="", models=(), anthropic=None, token="", local=False, slots=0):
        u = urllib.parse.urlsplit(url.rstrip("/"))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"backend {name}: url must be http(s)://host:port")
        self.name, self.url, self.local = name, f"{u.scheme}://{u.netloc}{u.path}", local
        self.scheme, self.hostname, self.port, self.prefix = u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80), u.path
        self.netloc = u.netloc
        self.host = host or name
        self.declared = set(models)
        self.models: set[str] = set(models)
        self.anthropic = anthropic         # None = forward and let the engine answer
        self.token = token
        self.health, self.reason = "unknown", "not probed yet"
        self.last_ok = 0.0
        self.last_probe = 0.0
        self.in_flight = 0
        self.served = 0
        self.slots_total = slots
        self.live: dict = {}
        self.recent = collections.deque(maxlen=50)   # (ttft_ms, decode_tps) measured by the gateway
        self.lock = threading.Lock()
        self.probe_lock = threading.Lock()

    def conn(self, timeout: float):
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.hostname, self.port, timeout=timeout)

    def get_json(self, path: str, timeout: float = 2.0):
        c = self.conn(timeout)
        try:
            h = {"Host": self.netloc, "Accept": "application/json"}
            if self.token:
                h["Authorization"] = "Bearer " + self.token
            c.request("GET", self.prefix + path, headers=h)
            r = c.getresponse()
            body = r.read(4 << 20)
            try:
                obj = json.loads(body) if body else None
            except ValueError:
                obj = None
            return r.status, obj
        finally:
            c.close()

    def probe(self, timeout: float = 2.0):
        """GET /health (readiness), /v1/models (discovery), /tobu/metrics (live). One at a time per backend."""
        if not self.probe_lock.acquire(blocking=False):
            return
        try:
            self.last_probe = time.time()
            try:
                st, obj = self.get_json("/health", timeout)
            except (OSError, http.client.HTTPException) as e:
                self.set_health("down", f"unreachable ({type(e).__name__})")
                return
            if st == 200:
                self.set_health("ready", "")
            elif st == 503:
                s = (obj or {}).get("status") if isinstance(obj, dict) else None
                self.set_health("starting", f"engine not ready ({s or 'starting'})")
            elif st in (401, 403):
                self.set_health("down", f"health check refused ({st}, check the backend token)")
            else:
                self.set_health("down", f"health check HTTP {st}")
            if isinstance(obj, dict) and obj.get("model") and not self.local:
                self.models.add(str(obj["model"]))
            if self.health != "ready":
                return
            try:
                st, obj = self.get_json("/v1/models", timeout)
                if st == 200 and isinstance(obj, dict):
                    ids = {str(m.get("id")) for m in obj.get("data") or [] if isinstance(m, dict) and m.get("id")}
                    if ids:
                        self.models = ids | self.declared
            except (OSError, http.client.HTTPException):
                pass
            try:
                st, obj = self.get_json("/tobu/metrics?limit=1", timeout)
                if st == 200 and isinstance(obj, dict) and isinstance(obj.get("live"), dict):
                    self.live = obj["live"]
                    if obj["live"].get("slots_total"):
                        self.slots_total = int(obj["live"]["slots_total"])
            except (OSError, http.client.HTTPException, ValueError, TypeError):
                pass
        finally:
            self.probe_lock.release()

    def set_health(self, h: str, reason: str):
        if h != self.health:
            log(f"engine {self.name}: {self.health} -> {h}{' (' + reason + ')' if reason else ''}")
        self.health, self.reason = h, reason
        if h == "ready":
            self.last_ok = time.time()

    def snapshot(self) -> dict:
        lv = self.live or {}
        rec = list(self.recent)
        ttft = [t for t, _ in rec if t is not None]
        tps = [p for _, p in rec if p is not None]
        return {"name": self.name, "host": self.host, "local": self.local, "models": sorted(self.models),
                "health": self.health, "reason": self.reason or None,
                "last_ok": round(self.last_ok, 3) or None, "in_flight": self.in_flight, "served": self.served,
                "slots_busy": lv.get("slots_busy"), "slots_total": self.slots_total or lv.get("slots_total"),
                "queue_depth": lv.get("queue_depth", sum(1 for r in lv.get("requests") or []
                                                         if isinstance(r, dict) and r.get("state") == "queued")),
                "tok_s_now": lv.get("tok_s_now"),
                "ttft_ms_recent": round(sum(ttft) / len(ttft), 1) if ttft else None,
                "decode_tps_recent": round(sum(tps) / len(tps), 1) if tps else None}


def read_token(env: str = "", path: str = "", create: bool = False) -> str:
    if env and os.environ.get(env):
        return os.environ[env].strip()
    if not path:
        return ""
    p = Path(path).expanduser()
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    if not create:
        return ""
    tok = secrets.token_urlsafe(24)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        os.fchmod(fh.fileno(), 0o600)
        fh.write(tok + "\n")
    log(f"generated a token in {p}")
    return tok


def local_backends(cfg: dict, root: Path = ROOT) -> tuple[list[Backend], dict[str, str], str]:
    """Local engines from the registry: (backends, alias -> model id of all editions, registry default)."""
    sys.path.insert(0, str(root / "scripts"))
    try:
        import engines as reg                  # scripts/engines.py, stdlib only
    finally:
        sys.path.pop(0)
    eroot = root / "engines"
    aliases, out = {}, []
    try:
        pairs = reg.entries(eroot)
        default = reg.load_registry(eroot).get("default", "")
    except (OSError, ValueError, KeyError) as e:
        log(f"registry not readable ({e}); no local engines")
        return [], {}, ""
    want = cfg.get("local_engines", "auto")
    token = read_token("", cfg.get("local_token_file") or "")
    for e, m in pairs:
        mid = m["model_id"]
        for a in [m["edition"], *m.get("aliases", [])]:
            aliases[a.lower()] = mid
        if want == "auto":
            if not (root / ".tobu.d" / f"{mid}.env").exists():
                continue
        elif mid not in (want or []):
            continue
        port = m["serve"].get("internal_port")
        envf = root / ".tobu.d" / f"{mid}.env"
        if envf.exists():                      # TOBU_INTERNAL_PORT=<n> in the engine's settings overrides the manifest
            for ln in envf.read_text(encoding="utf-8").splitlines():
                if ln.startswith("TOBU_INTERNAL_PORT="):
                    port = int(ln.split("=", 1)[1].strip() or port)
        if not port:
            continue
        api_ = m.get("api") or {}
        out.append(Backend(mid, f"http://{cfg.get('local_host') or '127.0.0.1'}:{port}", host=cfg["host_name"],
                           models=[mid], anthropic=bool(api_.get("anthropic", True)), token=token, local=True,
                           slots=int(m["serve"].get("slots") or 0)))
    return out, aliases, default


# ---------------------------------------------------------------------------------------------------------- stats
class Stats:
    """JSONL per day (time zone tz), one record per routed request; only numbers and labels."""

    def __init__(self, folder: str, tz):
        self.dir = Path(folder).expanduser()
        self.tz = tz
        self.lock = threading.Lock()
        self.recent = collections.deque(maxlen=200)   # for the /tobu/metrics-compatible view

    def now(self) -> dt.datetime:
        return dt.datetime.now(self.tz) if self.tz else dt.datetime.now().astimezone()

    def write(self, rec: dict):
        self.recent.append(rec)
        day = dt.datetime.fromisoformat(rec["ts_end"]).date().isoformat()
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            with self.lock:
                self.dir.mkdir(parents=True, exist_ok=True)
                with open(self.dir / f"{day}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as e:
            log(f"stats not written ({e})")

    def read(self, window: str) -> tuple[list[dict], dt.datetime | None]:
        now = self.now()
        start = None
        if window in WINDOWS:
            start = (now - dt.timedelta(days=WINDOWS[window] - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
        recs = []
        if not self.dir.is_dir():
            return recs, start
        for f in sorted(self.dir.glob("*.jsonl")):
            if start is not None and f.stem < start.date().isoformat():
                continue
            with open(f, encoding="utf-8") as fh:
                for ln in fh:
                    try:
                        r = json.loads(ln)
                        t = dt.datetime.fromisoformat(r["ts_end"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if start is None or t >= start:
                        recs.append(r)
        return recs, start


def _num(v) -> float:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


def _median(a):
    if not a:
        return None
    s = sorted(a)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def aggregate(recs: list[dict]) -> dict:
    """Same meaning as kennzahlen() in haus-dashboard lib/inference-stats.mjs, English field names."""
    n = err = 0
    p = c = cached = 0
    busy = tps_sum = tps_w = 0.0
    tps, ttft = [], []
    for r in recs:
        n += 1
        st = r.get("status")
        if isinstance(st, int) and not 200 <= st < 400:
            err += 1
        p += _num(r.get("prompt_tokens"))
        c += _num(r.get("completion_tokens"))
        cached += _num(r.get("cached_tokens"))
        busy += _num(r.get("dur_s"))
        d, ct = r.get("decode_tps"), r.get("completion_tokens")
        if isinstance(d, (int, float)) and 0 < d <= MAX_DECODE_TPS and isinstance(ct, int) and ct >= 2:
            tps.append(d)
            tps_sum += d * ct
            tps_w += ct
        t = r.get("ttft_ms")
        if isinstance(t, (int, float)) and t >= 0:
            ttft.append(t)
    rnd = lambda v, k=1: None if v is None else round(v, k)     # noqa: E731
    return {"requests": n, "errors": err, "prompt_tokens": p, "cached_tokens": cached, "completion_tokens": c,
            "tokens": p + c, "busy_s": round(busy, 3),
            "decode_tps_mean": rnd(tps_sum / tps_w) if tps_w else None, "decode_tps_median": rnd(_median(tps)),
            "tps_weight": tps_w, "ttft_count": len(ttft),
            "ttft_ms_mean": rnd(sum(ttft) / len(ttft)) if ttft else None, "ttft_ms_median": rnd(_median(ttft)),
            "tok_s_overall": rnd(c / busy) if busy > 0 else None}


def stats_report(recs: list[dict], window: str, start, now) -> dict:
    def by(key):
        g: dict[str, list] = {}
        for r in recs:
            g.setdefault(key(r) or "unknown", []).append(r)
        return {k: aggregate(v) for k, v in sorted(g.items())}
    return {"window": window, "from": start.isoformat() if start else None, "to": now.isoformat(),
            "totals": aggregate(recs),
            "by_model": by(lambda r: r.get("model")), "by_source": by(lambda r: r.get("source")),
            "by_host": by(lambda r: r.get("host")), "by_day": by(lambda r: str(r.get("ts_end", ""))[:10])}


class SSEMeter:
    """Watches a streamed response for the first token (TTFT) and the usage; the bytes pass through untouched."""

    def __init__(self, t0: float):
        self.t0, self.t_first, self.buf = t0, None, b""
        self.usage: dict = {}
        self.timings: dict = {}

    def feed(self, chunk: bytes):
        self.buf += chunk
        if b"\n" not in chunk:
            return
        *lines, self.buf = self.buf.split(b"\n")
        for ln in lines:
            if not ln.startswith(b"data:"):
                continue
            if self.t_first is None or b'"usage"' in ln or b'"timings"' in ln:
                try:
                    obj = json.loads(ln[5:])
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    self.look(obj)

    def look(self, o: dict):
        if self.t_first is None:
            t = o.get("type")
            if t == "content_block_delta":
                self.t_first = time.time()
            elif t is None:
                for ch in o.get("choices") or []:
                    d = (ch or {}).get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls") or (ch or {}).get("text"):
                        self.t_first = time.time()
                        break
        u = o.get("usage") or ((o.get("message") or {}).get("usage") if o.get("type") == "message_start" else None)
        if isinstance(u, dict):
            for k, v in u.items():
                if isinstance(v, (int, float, dict)):
                    self.usage[k] = v
        if isinstance(o.get("timings"), dict):
            self.timings = o["timings"]


def usage_numbers(u: dict) -> tuple[int | None, int | None, int]:
    """(prompt, completion, cached) from OpenAI or Anthropic usage."""
    if not u:
        return None, None, 0
    if "input_tokens" in u or "output_tokens" in u:
        cr = int(_num(u.get("cache_read_input_tokens")))
        p = int(_num(u.get("input_tokens")) + cr + _num(u.get("cache_creation_input_tokens")))
        return p, int(_num(u.get("output_tokens"))), cr
    det = u.get("prompt_tokens_details") or {}
    return (int(_num(u.get("prompt_tokens"))), int(_num(u.get("completion_tokens"))),
            int(_num(det.get("cached_tokens") if isinstance(det, dict) else 0)))


# ---------------------------------------------------------------------------------------------------------- gateway
class Gateway:
    def __init__(self, cfg: dict, root: Path = ROOT):
        self.cfg = cfg
        cfg["host_name"] = cfg.get("host_name") or socket.gethostname().split(".")[0]
        tz = None
        if cfg.get("timezone"):
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(cfg["timezone"])
        self.stats = Stats(cfg["stats_dir"], tz)
        self.backends, self.alias_map, reg_default = local_backends(cfg, root)
        for b in cfg.get("backends") or []:
            tok = read_token(b.get("token_env", ""), b.get("token_file", ""))
            self.backends.append(Backend(b["name"], b["url"], host=b.get("host", b["name"]),
                                         models=b.get("models") or [], anthropic=b.get("anthropic"), token=tok))
        self.reg_default = reg_default
        self.globs = list((cfg.get("aliases") or {}).items())
        self.token = ""
        if cfg.get("auth", True):
            self.token = read_token("TOBU_GATEWAY_TOKEN", cfg.get("token_file", ""), create=True)
        self.t0 = time.time()
        self.total = 0
        self.in_flight = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    # ---- discovery / readiness
    def start_poller(self):
        def loop():
            while not self.stop.is_set():
                ts = [threading.Thread(target=b.probe, daemon=True) for b in self.backends]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(5)
                self.stop.wait(float(self.cfg["poll_s"]))
        threading.Thread(target=loop, daemon=True, name="gateway-poller").start()

    def default_model(self) -> str:
        if self.cfg.get("default_model"):
            return self.cfg["default_model"]
        served = self.served_models()
        if self.reg_default in served:
            return self.reg_default
        for b in self.backends:
            if b.models:
                return sorted(b.models)[0]
        return self.reg_default

    def served_models(self) -> set[str]:
        s: set[str] = set()
        for b in self.backends:
            s |= b.models
        return s

    def resolve(self, name) -> str | None:
        served = self.served_models()
        if not name:
            return self.default_model()
        n = str(name).strip()
        for cand in (n, n.lower()):
            if cand in served:
                return cand
        if n.lower() in self.alias_map:
            return self.alias_map[n.lower()]
        for pat, target in self.globs:
            if fnmatch.fnmatchcase(n.lower(), pat.lower()):
                t = self.default_model() if target == "default" else target
                return self.alias_map.get(t.lower(), t)
        return None

    def candidates(self, model: str) -> list[Backend]:
        return [b for b in self.backends if model in b.models]

    def pick(self, model: str, deadline: float, avoid=()) -> tuple[Backend | None, str]:
        """A ready backend for `model` (first in order with a free slot, else the least busy); waits until
        `deadline` for one that is starting or restarting (probing it every 0.5 s)."""
        while True:
            cands = self.candidates(model)
            if not cands:
                return None, f"no engine serves model '{model}'"
            ready = [b for b in cands if b.health == "ready" and b not in avoid] or \
                    [b for b in cands if b.health == "ready"]
            if ready:
                for b in ready:
                    if b.in_flight < max(1, b.slots_total):
                        return b, ""
                return min(ready, key=lambda b: b.in_flight), ""
            reason = "; ".join(f"{b.name}: {b.health}" + (f" ({b.reason})" if b.reason else "") for b in cands)
            if time.time() >= deadline:
                return None, f"model '{model}' has no ready engine ({reason})"
            for b in cands:
                if time.time() - b.last_probe >= 0.5:
                    threading.Thread(target=b.probe, args=(1.5,), daemon=True).start()
            time.sleep(0.1)

    def source_of(self, headers, client_ip: str) -> str:
        s = headers.get("X-Tobu-Source") or (self.cfg.get("client_names") or {}).get(client_ip) \
            or headers.get("X-Tobu-Harness") or ""
        if not s:
            ua = (headers.get("User-Agent") or "").strip()
            s = ua.split("/")[0].split(" ")[0] if ua else "other"
        return label(s) or "other"

    # ---- views
    def models_view(self, anthropic: bool) -> dict:
        rows = []
        for mid in sorted(self.served_models()):
            cs = self.candidates(mid)
            st = "ready" if any(b.health == "ready" for b in cs) else \
                 "starting" if any(b.health in ("starting", "unknown") for b in cs) else "down"
            rows.append((mid, st, cs))
        if anthropic:
            data = [{"type": "model", "id": m, "display_name": m, "created_at": "2026-10-19T00:00:00Z"} for m, _, _ in rows]
            return {"data": data, "has_more": False, "first_id": data[0]["id"] if data else None,
                    "last_id": data[-1]["id"] if data else None}
        return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "tobu", "status": st,
                                            "engines": [b.name for b in cs]} for m, st, cs in rows]}

    def metrics_view(self) -> dict:
        return {"t": round(time.time(), 3), "gateway": {"version": VERSION, "host": self.cfg["host_name"],
                                                       "uptime_s": round(time.time() - self.t0, 1),
                                                       "in_flight": self.in_flight, "requests_total": self.total,
                                                       "default_model": self.default_model()},
                "engines": [b.snapshot() for b in self.backends]}

    def compat_metrics(self, limit: int = 50) -> dict:
        snaps = [b.snapshot() for b in self.backends]
        reqs = []
        for r in list(self.stats.recent)[-max(1, min(limit, 200)):]:
            reqs.append({"request_id": r.get("request_id"), "t": r.get("t_end"), "t_start": r.get("t_start"),
                         "harness": r.get("source"), "api": r.get("api"), "model": r.get("model"),
                         "engine": r.get("engine"), "status": r.get("status"),
                         "prompt_tokens": r.get("prompt_tokens") or 0, "completion_tokens": r.get("completion_tokens") or 0,
                         "ttft_ms": r.get("ttft_ms"), "decode_tps": r.get("decode_tps"),
                         "cache_hit_tokens": r.get("cached_tokens") or 0})
        return {"t": round(time.time(), 3), "model": self.default_model(), "gateway": True,
                "live": {"slots_busy": sum(s["slots_busy"] or 0 for s in snaps),
                         "slots_total": sum(s["slots_total"] or 0 for s in snaps),
                         "active_requests": self.in_flight,
                         "queue_depth": sum(s["queue_depth"] or 0 for s in snaps),
                         "tok_s_now": round(sum(s["tok_s_now"] or 0 for s in snaps), 1),
                         "engines": {s["name"]: {k: s[k] for k in ("health", "in_flight", "tok_s_now", "models")}
                                     for s in snaps}},
                "requests": reqs}


def make_handler(G: Gateway):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tobu-gateway/" + VERSION

        def log_message(self, *a):            # no request lines (paths are harmless, headers are not logged at all)
            pass

        # ---- helpers
        def _send(self, code: int, obj, headers: dict | None = None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, msg: str, anth: bool, headers: dict | None = None):
            if anth:
                t = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
                     413: "request_too_large", 501: "api_error", 503: "overloaded_error"}.get(code, "api_error")
                return self._send(code, {"type": "error", "error": {"type": t, "message": msg}}, headers)
            t = {400: "invalid_request_error", 401: "authentication_error", 404: "model_not_found",
                 503: "unavailable"}.get(code, "server_error")
            return self._send(code, {"error": {"message": msg, "type": t, "code": code}}, headers)

        def _authed(self, p: str) -> bool:
            if not G.token or p == "/health":
                return True
            if G.cfg.get("public_metrics") and self.command == "GET" and p.startswith("/tobu/"):
                return True
            auth = self.headers.get("Authorization") or ""
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("x-api-key") or "")
            if given and hmac.compare_digest(given.encode(), G.token.encode()):
                return True
            self._error(401, "invalid or missing token", p.startswith("/v1/messages"))
            return False

        # ---- GET
        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            p = u.path.rstrip("/") or "/"
            q = urllib.parse.parse_qs(u.query)
            if not self._authed(p):
                return
            if p == "/health":
                ready = [b.name for b in G.backends if b.health == "ready"]
                return self._send(200 if ready else 503, {"status": "ok" if ready else "no_ready_engine",
                                                          "engines": {b.name: b.health for b in G.backends}})
            if p in ("/v1/models", "/models"):
                return self._send(200, G.models_view(bool(self.headers.get("anthropic-version"))))
            if p == "/tobu/gateway/metrics":
                return self._send(200, G.metrics_view())
            if p == "/tobu/gateway/stats":
                w = (q.get("window") or ["day"])[0]
                if w not in (*WINDOWS, "all"):
                    return self._error(400, "window must be day, week, 14d, month or all", False)
                recs, start = G.stats.read(w)
                return self._send(200, stats_report(recs, w, start, G.stats.now()))
            if p == "/tobu/metrics":
                try:
                    limit = int((q.get("limit") or ["50"])[0])
                except ValueError:
                    limit = 50
                return self._send(200, G.compat_metrics(limit))
            return self._error(404, f"unknown path {p}", p.startswith("/v1/messages"))

        # ---- POST
        def do_POST(self):
            p = urllib.parse.urlsplit(self.path).path.rstrip("/")
            anth = p.startswith("/v1/messages")
            if not self._authed(p):
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > int(G.cfg["max_body_mib"]) << 20:
                self.close_connection = True
                return self._error(413 if n > 0 else 400, "request body too large or without Content-Length", anth)
            raw = self.rfile.read(n) if n else b""
            if p not in ROUTED:
                return self._error(404, ("Message Batches API is not supported by tobu"
                                         if p.startswith("/v1/messages/batches") else f"unknown path {p}"), anth)
            try:
                body = json.loads(raw) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._error(400, "request body is not a JSON object", anth)
            asked = body.get("model")
            model = G.resolve(asked)
            if not model or not G.candidates(model):
                known = ", ".join(sorted(G.served_models())) or "none"
                return self._error(404, f"unknown model '{asked}' (served: {known})", anth)
            adapted = []
            if asked != model:
                body["model"] = model
                raw = json.dumps(body, ensure_ascii=False).encode()
                adapted.append("model")
            self.proxy(p, raw, body, model, anth, adapted)

        def proxy(self, path, raw, body, model, anth, adapted):
            t0 = time.time()
            client_ip = self.client_address[0]
            source = G.source_of(self.headers, client_ip)
            stream = bool(body.get("stream"))
            api = "anthropic" if anth else ("completions" if path == "/v1/completions" else "openai")
            counted = path != "/v1/messages/count_tokens"
            deadline = t0 + float(G.cfg["wait_ready_s"])
            rec = {"ts_start": None, "model": model, "source": source, "api": api, "stream": stream}
            tried: list = []
            with G.lock:
                G.in_flight += 1
                G.total += counted
            try:
                while True:
                    b, why = G.pick(model, deadline, avoid=tried)
                    if b is None:
                        if counted:
                            self._record(rec, t0, None, 503, error="no_ready_engine")
                        return self._error(503, why, anth, {"Retry-After": "5"})
                    if anth and b.anthropic is False:
                        return self._error(501, f"engine {b.name} has no Anthropic Messages API and the gateway's "
                                                f"translation layer is not implemented yet (use /v1/chat/completions)",
                                           anth)
                    res = self.forward(b, path, raw, stream, adapted, deadline)
                    if res == "retry":
                        tried.append(b)
                        continue
                    status, meter_or_body, t_first, t_end = res
                    if counted:
                        self._record(rec, t0, b, status, meter=meter_or_body, t_first=t_first, t_end=t_end)
                    return
            finally:
                with G.lock:
                    G.in_flight -= 1

        def forward(self, b: Backend, path, raw, stream, adapted, deadline):
            """Send to backend b and stream the answer back. "retry" if b could not take the request (refused,
            503 while starting) and there is wait time left; else (status, meter/body, t_first, t_end)."""
            h = {"Host": b.netloc, "Content-Length": str(len(raw)),
                 "X-Forwarded-For": self.client_address[0]}
            for k in FWD_REQ:
                if self.headers.get(k):
                    h[k] = self.headers[k]
            for k, v in self.headers.items():
                if k.lower().startswith("x-tobu-"):
                    h[k] = v
            h.setdefault("X-Tobu-Harness", G.source_of(self.headers, self.client_address[0]))
            if b.token:
                h["Authorization"] = "Bearer " + b.token
            else:                              # same token scheme: pass the client's credentials through
                for k in ("Authorization", "x-api-key"):
                    if self.headers.get(k):
                        h[k] = self.headers[k]
            c = b.conn(float(G.cfg["connect_timeout_s"]))
            with b.lock:
                b.in_flight += 1
            try:
                try:
                    c.connect()
                    c.sock.settimeout(float(G.cfg["read_timeout_s"]))
                    c.request("POST", b.prefix + path, body=raw, headers=h)
                    r = c.getresponse()
                except (OSError, http.client.HTTPException) as e:
                    b.set_health("down", f"request failed ({type(e).__name__})")
                    if time.time() < deadline:
                        return "retry"
                    return self._fail(b, f"engine {b.name} unreachable ({type(e).__name__})")
                if r.status == 503 and time.time() < deadline:
                    r.read(1 << 16)
                    b.set_health("starting", "engine answered 503")
                    return "retry"
                return self.relay(b, r, stream, adapted)
            finally:
                with b.lock:
                    b.in_flight -= 1
                c.close()

        def _fail(self, b, msg):
            anth = self.path.startswith("/v1/messages")
            self._error(503, msg, anth, {"Retry-After": "5"})
            return 503, None, None, time.time()

        def relay(self, b: Backend, r, stream, adapted):
            t0 = time.time()
            self.send_response(r.status)
            length = r.getheader("Content-Length")
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("X-Tobu-Engine", b.name)
            if adapted:
                self.send_header("X-Tobu-Gateway-Adapted", ",".join(adapted))
            chunked = length is None
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", length)
            self.end_headers()
            sse = "text/event-stream" in (r.getheader("Content-Type") or "")
            meter = SSEMeter(t0) if sse else None
            keep = bytearray()
            try:
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    if meter is not None:
                        meter.feed(chunk)
                    elif len(keep) < (8 << 20):
                        keep += chunk
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunked else chunk)
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError) as e:
                self.close_connection = True   # client gone (or engine stalled): closing upstream frees the slot
                status = 499 if isinstance(e, (BrokenPipeError, ConnectionResetError)) else 504
                return status, meter, getattr(meter, "t_first", None), time.time()
            t_end = time.time()
            if meter is None:
                try:
                    obj = json.loads(bytes(keep)) if keep else None
                except ValueError:
                    obj = None
                return r.status, obj if isinstance(obj, dict) else None, None, t_end
            return r.status, meter, meter.t_first, t_end

        def _record(self, rec, t0, b, status, meter=None, t_first=None, t_end=None, error=""):
            t_end = t_end or time.time()
            tz = G.stats.tz
            iso = lambda t: (dt.datetime.fromtimestamp(t, tz) if tz else dt.datetime.fromtimestamp(t).astimezone()) \
                .isoformat(timespec="milliseconds")                    # noqa: E731
            usage, timings = {}, {}
            if isinstance(meter, SSEMeter):
                usage, timings = meter.usage, meter.timings
            elif isinstance(meter, dict):
                usage = meter.get("usage") or {}
                timings = meter.get("timings") or {}
            p, c, cached = usage_numbers(usage if isinstance(usage, dict) else {})
            ttft = round((t_first - t0) * 1000, 1) if t_first else timings.get("ttft_ms")
            tps = timings.get("predicted_per_second")
            if tps is None and t_first and c and c >= 2 and t_end > t_first:
                tps = round(c / (t_end - t_first), 2)
            out = {"ts_start": iso(t0), "ts_end": iso(t_end), "dur_s": round(t_end - t0, 3),
                   "t_start": round(t0, 3), "t_end": round(t_end, 3), "request_id": secrets.token_hex(8),
                   "host": b.host if b else G.cfg["host_name"], "engine": b.name if b else None,
                   "model": rec["model"], "source": rec["source"], "api": rec["api"], "stream": rec["stream"],
                   "status": status, "prompt_tokens": p or 0, "completion_tokens": c or 0, "cached_tokens": cached,
                   "usage_missing": p is None or None, "ttft_ms": ttft,
                   "decode_tps": round(tps, 2) if isinstance(tps, (int, float)) else None,
                   "error": error or None}
            out = {k: v for k, v in out.items() if v is not None}
            if b is not None:
                b.served += 1
                if status == 200:
                    b.recent.append((out.get("ttft_ms"), out.get("decode_tps")))
            G.stats.write(out)

    return H


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True


def load_config(path: str | None, overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="tobu gateway: one port for all engines (docs/GATEWAY.md)")
    ap.add_argument("--config", default=os.environ.get("TOBU_GATEWAY_CONFIG") or None,
                    help="JSON config (keys as in docs/gateway.example.json)")
    ap.add_argument("--bind", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--token-file", dest="token_file", default=None)
    ap.add_argument("--no-auth", action="store_true", help="no token (only for loopback or trusted networks)")
    ap.add_argument("--stats-dir", dest="stats_dir", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {"bind": a.bind, "port": a.port, "token_file": a.token_file,
                                 "stats_dir": a.stats_dir, "auth": False if a.no_auth else None})
    G = Gateway(cfg)
    if not G.token and cfg["bind"] not in ("127.0.0.1", "::1", "localhost"):
        log(f"WARNING: listening on {cfg['bind']} without a token")
    for b in G.backends:
        b.probe()
    G.start_poller()
    srv = Server((cfg["bind"], int(cfg["port"])), make_handler(G))
    log(f"listening on {cfg['bind']}:{cfg['port']} with {len(G.backends)} engine(s): "
        + ", ".join(f"{b.name}={b.health}" for b in G.backends) + f"; auth {'on' if G.token else 'off'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        G.stop.set()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
