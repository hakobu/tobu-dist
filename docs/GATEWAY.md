# tobu gateway

One endpoint and port for all engines, local and on other boxes, with routing by model name and statistics.
It is the front router of [MULTI-ENGINE.md](MULTI-ENGINE.md) (first part: routing, readiness, stats; on-demand
start/stop and the Anthropic translation layer are still open). `server/gateway.py`, Python standard library only.

```
client ──► :8080 tobu gateway ──► 127.0.0.1:18081  qwen4-35b-a3b      (local, from the registry)
                               ├► 127.0.0.1:18083  mistral5-nano      (local)
                               └► http://<other-box>:8095  …         (remote, models from its /v1/models)
```

## Start

```
./tobu gateway                                   # defaults: 0.0.0.0:8080, local engines from .tobu.d/, token file
./tobu gateway --config ~/.config/tobu/gateway.json
./tobu gateway --bind 127.0.0.1 --port 8090 --no-auth
```

Local engines must listen on their internal port (`serve.internal_port` in the manifest, or `TOBU_INTERNAL_PORT=` in
`.tobu.d/<id>.env`), e.g. `TOBU_PORT=18081 ./tobu serve start --engine qwen4`. A systemd user unit template is in
`scripts/systemd/tobu-gateway.service` (not installed by anything).

## Config (`docs/gateway.example.json`)

| key | default | meaning |
|---|---|---|
| `bind`, `port` | `0.0.0.0`, `8080` | listen address (LAN like the engines; auth on by default) |
| `auth`, `token_file` | `true`, `~/.config/tobu/gateway-token` | Bearer / `x-api-key` token; `TOBU_GATEWAY_TOKEN` wins; the file is generated (0600) if missing. Never logged. |
| `local_engines` | `"auto"` | `auto` = installed editions (`.tobu.d/<id>.env`), or a list of model ids, or `[]` |
| `local_token_file` | `""` | token of the local engines if they use one |
| `backends` | `[]` | remote engines: `{"name", "url", "host"?, "models"?, "anthropic"?, "token_env"?, "token_file"?}` |
| `aliases` | `{"claude-*": "default"}` | glob → model id (`default` = default model), after exact ids and manifest aliases |
| `default_model` | `""` | for requests without `model`; empty = registry default if served, else the first served model |
| `wait_ready_s` | `20` | how long a request waits for an engine that is starting/restarting before 503 |
| `poll_s` | `5` | probe interval (`/health`, `/v1/models`, `/tobu/metrics` of every engine) |
| `stats_dir` | `~/.local/share/tobu/gateway-stats` | JSONL per day |
| `timezone` | system | day boundaries of files and windows |
| `client_names` | `{}` | client IP → source label (only the label is stored) |
| `public_metrics` | `false` | `true`: `GET /tobu/…` without token (LAN dashboards) |

Without a backend token the client's `Authorization`/`x-api-key` is passed through (same token scheme everywhere).

## Routing

1. `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`: only the top-level
   `model` is read. Resolution: exact model id served by an engine → manifest alias (`qwen4`, `nano`, …) →
   `aliases` globs → else `404` listing the served models. Missing `model` → default model.
2. If the name was an alias, the `model` field is rewritten to the model id (header `X-Tobu-Gateway-Adapted: model`);
   nothing else in the body changes. Responses carry `X-Tobu-Engine: <engine name>`.
3. Engine choice: engines whose `/health` is 200; first in config order with a free slot (keeps prefix-cache
   affinity), else the least busy.
4. Readiness: no ready engine → the request waits up to `wait_ready_s` (probing every 0.5 s), then `503` with the
   reason per engine and `Retry-After`. A refused connection or a `503` from the engine marks it down/starting and
   retries within the same wait.
5. Streaming: the response is relayed chunk by chunk (`read1`, no buffering); a client disconnect closes the upstream
   connection so the engine frees the slot. Overhead measured with a fake engine: about 2 ms per request incl. the
   stats line.
6. `/v1/messages` to an engine whose manifest says `anthropic: false` (DS41, `anthropic_via_router`): `501` with a
   clear message. **TODO:** the Anthropic ⇄ OpenAI translation layer of MULTI-ENGINE.md.

`X-Tobu-*` request headers are forwarded; `X-Tobu-Harness` is set to the source label if the client sent none, so the
engines' own `/tobu/metrics` group by client as before.

## Endpoints

| endpoint | auth | content |
|---|---|---|
| `GET /health` | public | `200` if at least one engine is ready, else `503`; per engine health |
| `GET /v1/models` | token | union of all engines, `status` (`ready`/`starting`/`down`) and `engines`; Anthropic form with `anthropic-version` |
| `GET /tobu/gateway/metrics` | token* | live: gateway (uptime, in flight, total) and per engine: `health`, `reason`, `in_flight`, `slots_busy`/`slots_total`, `queue_depth`, `tok_s_now` (from the engine), `ttft_ms_recent`, `decode_tps_recent` (gateway-measured, last 50) |
| `GET /tobu/gateway/stats?window=day\|week\|14d\|month\|all` | token* | `totals`, `by_model`, `by_source`, `by_host`, `by_day` |
| `GET /tobu/metrics` | token* | `/tobu/metrics`-compatible view (live summed over engines + `live.engines`, `requests` as seen by the gateway) |

`*` public with `public_metrics: true`. Windows are calendar days in `timezone`: `day` = today, `week` = today and the
6 days before, `14d`, `month` = 30 days, `all`.

Aggregate fields (same meaning as `kennzahlen()` in the house dashboard's `inference-stats.mjs`, English names):
`requests`, `errors`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `tokens`, `busy_s` (compute time),
`decode_tps_mean` (weighted by completion tokens, only 0 < tps ≤ 1000 and ≥ 2 tokens), `decode_tps_median`,
`tps_weight`, `ttft_count`, `ttft_ms_mean`, `ttft_ms_median`, `tok_s_overall` (completion tokens / busy_s).

## Stats records

`<stats_dir>/YYYY-MM-DD.jsonl`, one line per routed request (not for `count_tokens`), never prompt or response text,
never client IPs or tokens:

```json
{"ts_start":"…+01:00","ts_end":"…+01:00","dur_s":3.2,"t_start":…,"t_end":…,"request_id":"<random>",
 "host":"box1","engine":"qwen4-35b-a3b","model":"qwen4-35b-a3b","source":"claude-cli","api":"anthropic",
 "stream":true,"status":200,"prompt_tokens":5321,"completion_tokens":412,"cached_tokens":5000,
 "ttft_ms":180.4,"decode_tps":61.2}
```

Fields follow the tobu inference-stats format (`ts_end`, `source`, `prompt_tokens`, `completion_tokens` required;
`host`, `model`, `cached_tokens`, `dur_s`, `status`, `stream`, `ttft_ms`, `decode_tps` optional), so the house
dashboard's `inference-stats.mjs` reads the files directly. `source` = `X-Tobu-Source` header, else `client_names`,
else `X-Tobu-Harness`, else the User-Agent product (`claude-cli`, `openai`, `python-urllib`), lower case. Token counts
come from the response `usage` (OpenAI final chunk, Anthropic `message_start`/`message_delta`); TTFT is measured by
the gateway (first content delta), `decode_tps` from the engine's `timings` or completion tokens / decode time.
Failed routing (503) is recorded with `status` and `error`. `usage_missing: true` marks engines that sent no usage.

## Tests

`python3 -I server/test_gateway.py` (also in `server/run_tests.sh`): fake engines; routing by model, default, alias
with rewrite, unknown model, `/v1/models` union, auth, unhealthy engine → 503, waiting for a restarting engine,
refused connection, OpenAI and Anthropic stream passthrough with usage/TTFT in the stats, live metrics, stats windows
and aggregates, registry-based local engines, 501 for Anthropic to OpenAI-only engines.

## Open

- Anthropic translation layer for `native-openai` engines (now 501).
- On-demand start/stop of `tobu-engine@<id>` with memory budget; `serve.sh run` and `./tobu units install`.
- Upstream connection reuse (today one connection per request; fine on localhost and LAN).
- CORS for browser dashboards that read the gateway directly (server-side readers and apps need none).

Design inspiration: the gateway of crucible-kiln (Apache-2.0): forward unchanged, rewrite only the model id, mark
adaptations in a header. No code taken.
