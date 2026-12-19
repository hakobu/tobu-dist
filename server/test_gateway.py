"""Gateway tests with fake engines (stdlib only, no GPU): routing by model, aliases, unhealthy engine (503 and
waiting for a restarting engine), streaming passthrough with usage in the stats, stats windows, auth.

    python3 -I server/test_gateway.py
"""

from __future__ import annotations

import datetime as dt
import http.client
import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway  # noqa: E402

TOKEN = "test-token-not-secret"


class Fake:
    """A tiny engine: /health, /v1/models, /tobu/metrics, chat (stream + non-stream), messages (stream)."""

    def __init__(self, model: str, anthropic: bool = True):
        self.model, self.healthy, self.calls, self.gap = model, True, [], 0.0
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/health":
                    return self._json(200 if fake.healthy else 503, {"status": "ok" if fake.healthy else "loading",
                                                                     "model": fake.model})
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [{"id": fake.model, "object": "model"}]})
                if self.path.startswith("/tobu/metrics"):
                    return self._json(200, {"model": fake.model, "live": {"slots_busy": 0, "slots_total": 2,
                                                                          "queue_depth": 0, "tok_s_now": 0.0}})
                self._json(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization"),
                                   "harness": self.headers.get("X-Tobu-Harness")})
                if not fake.healthy:
                    return self._json(503, {"error": {"message": "starting"}})
                if not body.get("stream"):
                    return self._json(200, {"model": body.get("model"), "choices": [{"message": {"content": "hi"}}],
                                            "usage": {"prompt_tokens": 11, "completion_tokens": 3,
                                                      "prompt_tokens_details": {"cached_tokens": 4}}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if self.path == "/v1/messages":
                    evs = [{"type": "message_start", "message": {"usage": {"input_tokens": 5,
                                                                           "cache_read_input_tokens": 2}}},
                           {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "a"}},
                           {"type": "message_delta", "usage": {"output_tokens": 7}}]
                    frames = [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in evs]
                else:
                    frames = [b": keepalive\n\n"] + [
                        f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n".encode() for w in "abc"]
                    frames.append(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 3}})}\n\n".encode())
                    frames.append(b"data: [DONE]\n\n")
                for f in frames:
                    self.wfile.write(f)
                    self.wfile.flush()
                    time.sleep(fake.gap)
                self.close_connection = True

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def start_gateway(backends, **over):
    tmp = tempfile.mkdtemp()
    tf = Path(tmp) / "token"
    tf.write_text(TOKEN + "\n")
    cfg = gateway.load_config(None, {"bind": "127.0.0.1", "port": 0, "token_file": str(tf), "local_engines": [],
                                     "backends": backends, "stats_dir": str(Path(tmp) / "stats"),
                                     "wait_ready_s": 0.5, "poll_s": 0.2, "default_model": "alpha", **over})
    G = gateway.Gateway(cfg)
    for b in G.backends:
        b.probe()
    G.start_poller()
    srv = gateway.Server(("127.0.0.1", 0), gateway.make_handler(G))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return G, srv.server_address[1], Path(tmp) / "stats"


def req(port, method, path, body=None, token=TOKEN, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Content-Type": "application/json", **(headers or {})}
    if token:
        h["Authorization"] = "Bearer " + token
    c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, dict(r.getheaders()), data


def check(cond, name):
    if not cond:
        print("FAIL", name)
        sys.exit(1)
    print("ok", name)


def main():
    a, b = Fake("alpha"), Fake("beta")
    G, port, stats_dir = start_gateway([{"name": "eng-a", "url": a.url}, {"name": "eng-b", "url": b.url, "host": "box2"}])

    # routing by model
    st, h, d = req(port, "POST", "/v1/chat/completions", {"model": "beta", "messages": []},
                   headers={"User-Agent": "claude-cli/2.1 (x)"})
    check(st == 200 and h.get("X-Tobu-Engine") == "eng-b" and len(b.calls) == 1 and not a.calls, "routes by model")
    check(b.calls[0]["auth"] == "Bearer " + TOKEN and b.calls[0]["harness"] == "claude-cli",
          "client token and source label forwarded")
    st, h, d = req(port, "POST", "/v1/chat/completions", {"messages": []})
    check(st == 200 and h.get("X-Tobu-Engine") == "eng-a", "missing model -> default")

    # alias (glob claude-* -> default), model id rewritten
    st, h, d = req(port, "POST", "/v1/messages", {"model": "claude-sonnet-9", "max_tokens": 5, "messages": []})
    check(st == 200 and h.get("X-Tobu-Gateway-Adapted") == "model" and a.calls[-1]["body"]["model"] == "alpha",
          "alias claude-* -> default, model rewritten")
    st, h, d = req(port, "POST", "/v1/chat/completions", {"model": "nope", "messages": []})
    check(st == 404 and b"served: alpha, beta" in d, "unknown model -> 404 listing models")

    # /v1/models union
    st, h, d = req(port, "GET", "/v1/models")
    ids = [m["id"] for m in json.loads(d)["data"]]
    check(st == 200 and ids == ["alpha", "beta"], "/v1/models aggregated")

    # auth
    st, h, d = req(port, "GET", "/v1/models", token="wrong")
    check(st == 401, "wrong token -> 401")
    st, h, d = req(port, "GET", "/health", token=None)
    check(st == 200, "/health public")

    # unhealthy engine -> 503 with reason after the wait
    b.healthy = False
    G.backends[1].probe()
    t = time.time()
    st, h, d = req(port, "POST", "/v1/chat/completions", {"model": "beta", "messages": []})
    check(st == 503 and b"no ready engine" in d and h.get("Retry-After") and time.time() - t >= 0.45,
          "unhealthy engine -> 503 with reason after wait_ready_s")

    # restarting engine: request waits and then succeeds
    G.cfg["wait_ready_s"] = 5.0
    threading.Timer(0.6, lambda: setattr(b, "healthy", True)).start()
    t = time.time()
    st, h, d = req(port, "POST", "/v1/chat/completions", {"model": "beta", "messages": []})
    check(st == 200 and 0.5 <= time.time() - t < 4, "request waits for a restarting engine")

    # engine dies: connection refused -> marked down, 503
    G.cfg["wait_ready_s"] = 0.3
    dead = Fake("gamma")
    dead.srv.shutdown()
    dead.srv.server_close()
    G.backends.append(gateway.Backend("eng-c", dead.url, models=["gamma"]))
    G.backends[-1].health = "ready"
    st, h, d = req(port, "POST", "/v1/chat/completions", {"model": "gamma", "messages": []})
    check(st == 503 and G.backends[-1].health == "down", "refused connection -> engine down, 503")
    G.backends.pop()

    # streaming passthrough: bytes identical, first event arrives before the stream ends
    a.gap = 0.3
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "alpha", "stream": True}).encode(),
              headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json",
                       "X-Tobu-Source": "Tablet"})
    t = time.time()
    r = c.getresponse()
    first = r.read1(65536)
    t_first = time.time() - t
    rest = r.read()
    c.close()
    whole = first + rest
    check(t_first < 0.25 and b"data: [DONE]" in whole and whole.startswith(b": keepalive"),
          f"stream passes through chunk by chunk (first bytes after {t_first * 1000:.0f} ms)")
    a.gap = 0.0
    st, h, d = req(port, "POST", "/v1/messages", {"model": "alpha", "stream": True, "messages": []})
    check(st == 200 and d.count(b"event: ") == 3, "Anthropic stream passes through")
    time.sleep(0.1)

    recs = [json.loads(ln) for f in stats_dir.glob("*.jsonl") for ln in f.read_text().splitlines()]
    s_rec = [r for r in recs if r.get("source") == "tablet"]
    check(len(s_rec) == 1 and s_rec[0]["prompt_tokens"] == 20 and s_rec[0]["completion_tokens"] == 3
          and s_rec[0]["ttft_ms"] >= 250 and s_rec[0]["host"] == "eng-a", "stream usage + TTFT in stats")
    an = [r for r in recs if r["api"] == "anthropic" and r.get("stream")][-1]
    check(an["prompt_tokens"] == 7 and an["cached_tokens"] == 2 and an["completion_tokens"] == 7,
          "Anthropic usage (input + cache_read) in stats")
    check(not any("messages" in json.dumps(r) or "hi" in r.values() for r in recs), "no contents in stats")
    beta = [r for r in recs if r["model"] == "beta" and r["status"] == 200]
    check(beta and all(r["host"] == "box2" and r["engine"] == "eng-b" for r in beta), "remote host label in stats")

    st, h, d = req(port, "GET", "/tobu/gateway/metrics")
    m = json.loads(d)
    check(st == 200 and [e["name"] for e in m["engines"]] == ["eng-a", "eng-b"]
          and m["engines"][0]["slots_total"] == 2 and m["engines"][0]["health"] == "ready", "live metrics")
    st, h, d = req(port, "GET", "/tobu/metrics")
    check(st == 200 and json.loads(d)["requests"], "/tobu/metrics-compatible view")

    # stats windows over synthetic days
    tmp = Path(tempfile.mkdtemp())
    S = gateway.Stats(str(tmp), None)
    now = S.now()
    for days_ago, n in ((0, 2), (3, 1), (10, 1), (20, 1), (60, 1)):
        t = (now - dt.timedelta(days=days_ago)).replace(hour=12) if days_ago else now
        for _ in range(n):
            S.write({"ts_end": t.isoformat(), "model": "m", "source": "s", "host": "h", "prompt_tokens": 10,
                     "completion_tokens": 4, "dur_s": 2.0, "decode_tps": 30.0, "status": 200})
    counts = {w: gateway.aggregate(S.read(w)[0])["requests"] for w in ("day", "week", "14d", "month", "all")}
    check(counts == {"day": 2, "week": 3, "14d": 4, "month": 5, "all": 6}, f"stats windows {counts}")
    agg = gateway.aggregate(S.read("all")[0])
    check(agg["tokens"] == 84 and agg["busy_s"] == 12.0 and agg["decode_tps_mean"] == 30.0
          and agg["tok_s_overall"] == 2.0, "aggregate fields")
    st, h, d = req(port, "GET", "/tobu/gateway/stats?window=week")
    rep = json.loads(d)
    check(st == 200 and rep["totals"]["requests"] >= 5 and "tablet" in rep["by_source"]
          and set(rep["by_model"]) >= {"alpha", "beta"}, "stats endpoint per model/source")
    st, h, d = req(port, "GET", "/tobu/gateway/stats?window=year")
    check(st == 400, "bad window -> 400")
    # local engines from the registry (internal ports, manifest aliases, Anthropic support)
    bs, aliases, default = gateway.local_backends({"local_engines": ["qwen4-35b-a3b", "deepseek-v4.1-flash-1214"],
                                                   "host_name": "box1"})
    check([(x.name, x.port, x.anthropic) for x in bs] == [("qwen4-35b-a3b", 18081, True),
                                                          ("deepseek-v4.1-flash-1214", 18089, False)]
          and aliases["qwen4"] == "qwen4-35b-a3b" and default == "qwen4-35b-a3b", "local engines from the registry")

    # engine without Anthropic API: clear 501 (translation layer not implemented yet)
    G.backends.append(gateway.Backend("eng-d", a.url, models=["delta"], anthropic=False))
    G.backends[-1].health = "ready"
    st, h, d = req(port, "POST", "/v1/messages", {"model": "delta", "messages": []})
    check(st == 501 and b"translation layer" in d, "Anthropic to an OpenAI-only engine -> 501")
    G.backends.pop()
    print("all gateway tests passed")


if __name__ == "__main__":
    main()
