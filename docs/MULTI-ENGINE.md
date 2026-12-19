# Multi-engine tobu-dist

Status: design + first steps implemented (registry, manifests, per-engine install/serve, the gateway = front router
without on-demand start/stop and Anthropic shim, see [GATEWAY.md](GATEWAY.md)). The systemd engine units are designed
here but not implemented yet. See "Implementation status" at the end.

## Goal

tobu builds one engine per model and hardware. tobu-dist ships several of them side by side, and the user picks the
model or models: at install time (`./install.sh --engine …`) and per request (the `model` field of the API). All
engines speak the same API (OpenAI **and** Anthropic Messages), so any client, including Claude Code through
`ANTHROPIC_BASE_URL`, can use any engine without per-engine setup.

| model id | edition | boxes | status |
|---|---|---|---|
| `qwen4-35b-a3b` (default) | `qwen4-35b-a3b-gfx1151` | 1 | available (release v0.10.0 / v0.9.3 kernels) |
| `mistral5-nano` | `mistral5-nano-gfx1151` | 1 | available (release v0.10.0, Preview model) |
| `qwen38-flash-next` | `qwen38-flash-next-gfx1151` | 1 | source-only (built from this checkout, target `tobu-fnx`) |
| `deepseek-v4.1-flash-1214` | `deepseek-v41-flash-1214-gfx1151-tp2` | 2 (USB4) | coming soon |

`./tobu engines` (or `./install.sh --list-engines`) prints this list from the registry.

## Layout

```
engines/
  registry.json                       which editions exist, their status, the default
  <edition>/
    manifest.json                     everything install.sh, serve.sh and the router need to know
    presets/<name>.env                engine flags per preset (KEY=value, TOBU_*/GUFO_* only)
engine/                               shared C++/HIP source (today: tobu-q4-35b and tobu-fnx from one CMake project)
server/                               shared Python server (OpenAI + Anthropic API, tools, prefix cache, chat page)
scripts/engines.py                    registry reader (stdlib only), used by install.sh and serve.sh
scripts/serve.sh                      start/stop/status of one engine (--engine ID, --preset NAME)
scripts/test_engines.py               registry checks, incl. "default engine == v0.9.0 pins"
```

Editions whose source is not part of `engine/` later get their own source folder `engines/<edition>/src/` (or a pinned
submodule) and their own `build.sh`; the manifest's `engine.build` names it. Editions never share mutable state: each
has its own model folder, Docker label, state/PID/log files (keyed by port) and SSD prefix-cache folder.

Edition names follow the tobu repo: `<model>-<gpu arch>[-tp<N>]`. The **model id** is what the API exposes in
`/v1/models` and what requests put into `model`; aliases (`qwen4`, `ds41`, …) are accepted everywhere a model id is.

### `registry.json` (`tobu-registry/1`)

```json
{
  "schema": "tobu-registry/1",
  "default": "qwen4-35b-a3b",
  "editions": [
    {"model_id": "qwen4-35b-a3b", "edition": "qwen4-35b-a3b-gfx1151", "status": "available"}
  ]
}
```

`status` is one of:
- `available`: pinned release binary (sha256) + pinned weights; `./install.sh --engine X` downloads both.
- `source-only`: pinned weights, binary built from this checkout (`install.sh` builds it, no `--build` needed).
- `coming-soon`: listed, documented, not installable. No binaries, no weight pins, no secrets in the repo.

The default must be `available`; `scripts/engines.py validate` enforces this and the rest of the schema.

### `manifest.json` (`tobu-engine/1`)

| key | meaning |
|---|---|
| `edition`, `model_id`, `aliases`, `display_name`, `status`, `status_note` | identity |
| `license.engine`, `license.weights`, `license.weights_url` | engine license (Apache-2.0) and the weights' own terms; the installer prints them before downloading |
| `hardware.gpu_arch` | `gfx1151` |
| `hardware.boxes`, `hardware.link` | number of Strix Halo boxes and how they are linked: `none` (1 box), `usb4`, `ethernet` |
| `hardware.min_memory_gib`, `recommended_memory_gib`, `disk_gib` | warnings and the free-disk check of the installer |
| `engine.runtime` | `tobu-server` (shared `server/server.py`, stdin/stdout protocol), `edition-server` (edition's own OpenAI+Anthropic server script `serve.server_script`, e.g. `mistral5-nano`), or `native-openai` (engine brings its own HTTP server, e.g. DS41) |
| `engine.binary`, `engine.build`, `engine.release{repo,tag,asset,sha256}` | binary name, how to build it, pinned release asset (null if none) |
| `weights.hf_repo`, `weights.revision`, `weights.model_dir` | Hugging Face repo, pinned 40-hex revision, folder under `~/models` |
| `weights.files[]` | `{path, sha256, role, optional}`; role `model` (first shard, exactly one), `shard`, `mtp`, `dflash`, `mmproj`, `other`; `optional` names an install switch (`dflash` → `--no-dflash`, `vision` → `--no-vision`) |
| `serve.server_engine`, `serve.args` | `--engine` value and extra flags for `server/server.py` |
| `serve.port` | port when this engine runs alone (8080, as before) |
| `serve.internal_port` | port behind the router (unique per edition, 18081…) |
| `serve.docker_label`, `serve.max_len`, `serve.slots` | container label for cleanup, default context and slots |
| `serve.presets`, `serve.default_preset` | named presets → `presets/<name>.env`; e.g. qwen4 `default` (production flags of v0.9.0) and `low-mem` (64 GB boxes or two engines on one box); DS41 `turbo-ram`/`parity`/`ultra-ram`; mistral5-nano `default`/`fast` |
| `serve.ranks[]` | multi-box only: rank, role (`head`/`worker`), unit name, `host` placeholder |
| `api.*` | what the engine supports natively: `openai`, `anthropic` (or `anthropic_via_router`), `tools`, `vision`, `reasoning_effort` levels, `prefix_cache`, `max_context` |

Presets are plain `KEY=value` lines restricted to `TOBU_*`/`GUFO_*` keys without quotes or `$` (validated), and are
loaded with "environment wins", exactly like the variables `serve.sh` exported itself in v0.9.0.

## Install: choosing engines

```
./install.sh                                   # as v0.9.0: qwen4-35b-a3b, download + verify + start on :8080
./install.sh --engine qwen38                   # another engine (model id or alias)
./install.sh --engine qwen4,qwen38 --no-start  # several; the first one is "primary"
./install.sh --engine qwen4 --preset low-mem   # preset of the primary engine
./install.sh --list-engines
```

- Without `--engine` the registry default is installed with the same files, pins, folder, `.tobu.env` keys and start
  as v0.9.0 (checked by `scripts/test_engines.py` and by an A/B run of both installers with stubbed `curl`/`docker`).
  `.tobu.env` gains one line, `TOBU_EDITION=<model id>`.
- Per engine the installer: checks status (`coming-soon` → clear error, multi-box → not via install.sh yet), checks
  memory/disk from the manifest, gets the binary (release asset + sha256, or source build for `source-only` and
  `--build`; one `engine/build.sh` run builds all targets), downloads the weights of the pinned revision with sha256
  check and `.ok` markers, and writes `.tobu.d/<model id>.env`. The primary engine's file is also copied to `.tobu.env`
  (what `./tobu serve` and `./tobu bench` use without arguments).
- Model folders: `TOBU_MODELS` (env) for the primary engine as before; otherwise the folder saved for that engine
  (`.tobu.d/<id>.env`, or a v0.9.0 `.tobu.env` for the default engine); otherwise `${TOBU_MODELS_ROOT:-~/models}/<model_dir>`.
- Still no sudo, no packages, no services. Installing systemd units is a separate, explicit step (below).

## Serving one engine (implemented)

```
./tobu serve start                       # engine from .tobu.env (v0.9.0 checkouts: qwen4-35b-a3b)
./tobu serve start --engine qwen38       # uses .tobu.d/qwen38-flash-next.env, never another engine's files
TOBU_PORT=18082 ./tobu serve start --engine qwen38 --preset default
./tobu serve status --engine qwen38
```

`scripts/serve.sh` resolves the engine, reads its manifest, sets `TOBU_GGUF`/`TOBU_MTP`/`TOBU_DFLASH`/`TOBU_FNX_MMPROJ`
defaults from the manifest's file roles, loads the preset, and starts `server/server.py --engine <server_engine>` with
the manifest's port/context/slots. For qwen4 the exported environment and the server command line are byte-identical
to v0.9.0 (A/B checked). `TOBU_ENV_FILE` is exported, so `run-fnx.sh` inside the server reads the same engine's settings.

## Common server contract

Every engine, behind the router or alone, must offer the same surface. `server/server.py` already implements all of
it for `tobu-server` engines; `native-openai` engines (DS41) implement the OpenAI half and get the Anthropic half from
the router's translation layer (`api.anthropic_via_router`).

### OpenAI-compatible

| endpoint | requirements |
|---|---|
| `GET /v1/models` | `{"object":"list","data":[{"id":"<model id>","object":"model","owned_by":"tobu",…}]}`; extra fields allowed: `max_context`, `vision`, `status` |
| `POST /v1/chat/completions` | `stream` (SSE `data:` chunks + `data: [DONE]`, `stream_options.include_usage`), `tools`/`tool_choice` (`auto`/`none`/`required`/named), parallel `tool_calls` streamed as deltas, `response_format` (`json_object`, `json_schema`), `stop`, `max_tokens`/`max_completion_tokens`, `temperature`/`top_p`/`seed`, `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`, mapped per engine to its levels or budgets; unsupported levels clamp, never 400), `reasoning_content` in messages and deltas, `usage` incl. `prompt_tokens_details.cached_tokens` |
| `POST /v1/completions` | optional (raw prompt, e.g. FIM) |
| `GET /health` | 503 while loading/warming, 200 when ready; the router uses it for readiness |

### Anthropic Messages-compatible (for Claude Code via `ANTHROPIC_BASE_URL`)

| endpoint | requirements |
|---|---|
| `POST /v1/messages` | `system` (string or blocks), `messages` with `text`, `image` (if `api.vision`), `tool_use` and `tool_result` blocks (incl. `is_error`, content as string or blocks); `tools` with `input_schema`, `tool_choice` (`auto`/`any`/`tool`/`none`); `thinking` (`{"type":"enabled","budget_tokens":N}` / `disabled`) answered with `thinking` content blocks (signature field present, value opaque); assistant prefill; `stop_sequences`, `max_tokens`, `temperature`, `top_p`, `top_k`, `metadata` ignored safely; `usage` incl. `cache_read_input_tokens` |
| streaming | SSE events `message_start`, `content_block_start`/`_delta`/`_stop` (`text_delta`, `thinking_delta`, `signature_delta`, `input_json_delta` for `tool_use`), `message_delta` (`stop_reason`: `end_turn`/`max_tokens`/`stop_sequence`/`tool_use`, usage), `message_stop`, `ping`; errors as `event: error` |
| `POST /v1/messages/count_tokens` | `{"input_tokens": N}` with the engine's own tokenizer and chat template (tools and system included) |
| auth | `x-api-key` or `Authorization: Bearer`; `anthropic-version`/`anthropic-beta` headers accepted and ignored |
| not supported | `/v1/messages/batches` → clear 4xx error (as today) |

Claude Code setup against a tobu box:

```
export ANTHROPIC_BASE_URL=http://<tobu-host>:8080
export ANTHROPIC_AUTH_TOKEN=<token from --token-file>     # or ANTHROPIC_API_KEY
export ANTHROPIC_MODEL=qwen4-35b-a3b                      # any model id from /v1/models
export ANTHROPIC_SMALL_FAST_MODEL=qwen4-35b-a3b
```

Claude Code also sends its own model names (e.g. for background tasks). The router maps unknown ids through
`router.aliases` (glob → model id, e.g. `claude-*` → the default engine) instead of failing.

### Prefix cache and determinism

- Each engine keeps its own RAM (+ SSD) prefix cache; cache folders are per edition (`TOBU_FNX_DISK_DIR` per engine).
- Reported via `usage.prompt_tokens_details.cached_tokens` (OpenAI) and `cache_read_input_tokens` (Anthropic).
- The router keeps **affinity**: same model id → same engine instance (with several replicas later: hash of the
  conversation prefix), so multi-turn agent sessions keep hitting the cache.
- Greedy output stays bit-identical to the engine's own non-speculative output; the router never rewrites tokens.

## Gateway (implemented part of the front router)

`server/gateway.py` (`./tobu gateway`, details in [GATEWAY.md](GATEWAY.md)): one port (default `0.0.0.0:8080`) for
all engines, local (registry + `.tobu.d/`, internal ports) and remote (`backends`: base URLs of other boxes, models
from their `/v1/models`).

- Routing by `model`: exact id → manifest alias → `aliases` globs (`claude-*` → `default`) → 404 with the served list;
  alias resolution rewrites only `model` (`X-Tobu-Gateway-Adapted: model`), everything else is forwarded unchanged;
  SSE streamed through chunk by chunk, client disconnect closes the upstream connection.
- Readiness from `/health` (polled, `poll_s`); no ready engine → wait up to `wait_ready_s`, then `503` + reason +
  `Retry-After`; refused connection or engine `503` → retry within the wait.
- Statistics: `GET /tobu/gateway/metrics` (live per engine), `GET /tobu/gateway/stats?window=day|week|14d|month|all`
  (per model, source, host, day), `GET /tobu/metrics` (compatible view); JSONL per day in the tobu inference-stats
  format, no contents.
- Auth once at the gateway (Bearer / `x-api-key`, token file or `TOBU_GATEWAY_TOKEN`); per-backend tokens optional.
- Not yet: Anthropic shim for `anthropic: false` engines (clear `501`), on-demand start/stop with memory budget.

## Front router (design)

```
client ──► :8080 tobu-router ──► 127.0.0.1:18081 tobu-engine@qwen4-35b-a3b
                              ├► 127.0.0.1:18082 tobu-engine@qwen38-flash-next
                              ├► 127.0.0.1:18083 tobu-engine@mistral5-nano
                              └► 127.0.0.1:18089 tobu-engine@deepseek-v4.1-flash-1214 (rank 0; rank 1 on the peer box)
```

- Small stdlib-Python (or Go) reverse proxy, `server/router.py`, one process, no model code. Reads the registry and
  the installed `.tobu.d/*.env` to know which engines exist.
- Routing: parse only the top-level `model` of `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`,
  `/v1/messages/count_tokens`; resolve model id/alias (then `router.aliases`); forward the request body unchanged and
  stream the response through chunk by chunk (no buffering; client disconnect closes the upstream connection so the
  engine frees its slot). Missing `model` → default engine.
- `GET /v1/models`: union of the installed engines, with `status` (`ready`, `starting`, `stopped`) from `/health`.
- Anthropic shim for `native-openai` engines: `/v1/messages` ⇄ `/v1/chat/completions` translation (system, tool_use ⇄
  tool_calls, tool_result ⇄ role `tool`, `thinking` ⇄ `reasoning_content`, SSE event re-framing, stop reasons);
  `count_tokens` via the engine's `/tokenize` if present, else the edition's tokenizer file.
- Auth once at the router (token file as today); engines listen on 127.0.0.1 only.
- Memory admission: two big engines rarely fit into 128 GB at once. Each manifest declares its resident memory;
  the router (a) starts an engine on demand when a request names it, (b) stops the least recently used engine if the
  sum would exceed the box budget (`router.memory_budget_gib`), (c) returns `503` + `Retry-After` while an engine
  loads, and (d) never preempts a running request. Pinned engines (`router.pinned`) are never stopped.
- Single-engine installs keep working without the router: the engine listens on `serve.port` (8080) directly, as in
  v0.9.0. The router is enabled with `./tobu router enable` (writes units, see below).

### systemd units (user units, opt-in)

```
~/.config/systemd/user/tobu-router.service            ExecStart=<checkout>/.venv/bin/python -I server/router.py --port 8080
~/.config/systemd/user/tobu-engine@.service           template, %i = model id
    Environment=TOBU_EDITION=%i TOBU_ENV_FILE=<checkout>/.tobu.d/%i.env TOBU_HOST=127.0.0.1
    ExecStart=<checkout>/scripts/serve.sh run --engine %i      (foreground variant of start, port = internal_port)
    ExecStop=<checkout>/scripts/serve.sh stop --engine %i
    Restart=on-failure, StartLimitBurst from the manifest, TimeoutStartSec >= first load
~/.config/systemd/user/tobu-rank@.service             multi-box worker ranks (on the peer box)
```

- `./tobu units install [--engine …]` writes them (no sudo; `loginctl enable-linger` is printed as a hint, not run).
- The router starts/stops `tobu-engine@<id>` through `systemctl --user` when on-demand mode is used, or the user
  enables some engines permanently (`systemctl --user enable --now tobu-engine@qwen4-35b-a3b`).
- `serve.sh` needs a foreground `run` command for this (today `start` daemonizes with nohup + PID file).

## Multi-box engines (DS41)

DeepSeek-V4.1-Flash-1214 runs tensor-parallel (TP2) across two Strix Halo boxes connected by one or two USB4 cables
(thunderbolt-net). Rank 0 (head) serves HTTP; rank 1 (worker) only computes.

- Manifest: `hardware.boxes = 2`, `hardware.link = "usb4"`, `serve.ranks[]` with roles and unit names. The peer is
  configured at install time (`--peer <host>`; stored in `.tobu.d/<id>.env` as `TOBU_PEER=…`), never hard-coded.
- Install (planned `./install.sh --engine ds41 --peer <host>`): checks the USB4 link (`thunderbolt*` interfaces, link
  speed, MTU), checks that the peer runs the same checkout version (ssh, user-provided), downloads the per-rank weight
  shards on each box (each box only fetches its own rank's files), and installs `tobu-rank@…` on the peer and
  `tobu-engine@…` on the head.
- Start order: worker first (`tobu-rank@`), head waits for the link and the worker (pre-start check with timeout),
  then `/health`. Stop: head first. A lost link fails the head's health check; the router reports the engine as down.
- The router runs on the head box. Other single-box engines can share the head box only within the memory budget
  (DS41 needs nearly all memory on both boxes, so in practice it is exclusive).
- Rollback and per-cable tuning (striping) stay engine-specific presets/settings in the manifest.

## Publishing a coming-soon edition

1. Engine source licensed Apache-2.0 and attribution complete (`THIRD_PARTY.md`, `third_party/`).
2. Weights: published repo, pinned revision, sha256 per file, license URL; for drafters/MTP heads the license of the
   head itself must be clear.
3. Release binary built reproducibly (`engine.build`), sha256 pinned in the manifest.
4. Contract tests pass against the engine (OpenAI + Anthropic, streaming, tools, thinking, count_tokens).
5. Status `coming-soon` → `source-only` or `available` in manifest and registry; no LAN addresses, hostnames,
   tokens or customer data in any file.

## Implementation status (v0.10.0)

Done:
- `engines/registry.json`, four manifests: qwen4 (`available`, default), mistral5-nano (`available`, release binary
  pin still a `TODO-final` placeholder until the v0.10.0 asset is built), qwen38 (`source-only`), DS41 (`coming-soon`);
  qwen4 presets `default` (the v0.9.0 serve defaults, moved out of `serve.sh`), `fast` and `low-mem`; mistral5-nano
  presets `default` and `fast`.
- `scripts/engines.py` (list/resolve/shell/validate, `validate --release` fails on TODO placeholders),
  `scripts/test_engines.py`.
- `install.sh`: `--engine`, `--preset`, `--list-engines`, several engines, per-engine settings in `.tobu.d/`;
  default unchanged; refuses to download a binary whose pin is still a placeholder (asks for `--build`).
- `scripts/serve.sh`: `--engine`, `--preset`, manifest-driven; v0.9.x behaviour for qwen4 unchanged.
- `./tobu engines`, `./tobu serve … --engine`, `./tobu gateway`.
- `server/gateway.py`: routing by model/alias across local and remote engines, `/v1/models` union, readiness with
  wait, streaming passthrough, live metrics + JSONL stats with windows, `server/test_gateway.py`, `docs/GATEWAY.md`,
  user unit template `scripts/systemd/tobu-gateway.service`.

Open:
- Gateway: Anthropic shim for native-openai engines, on-demand start/stop with memory budget.
- `serve.sh run` (foreground) + `./tobu units install` for the systemd units.
- Contract test suite runnable against any live engine URL (OpenAI + Anthropic).
- DS41: multi-box install (`--peer`), rank units, link checks; engine publication.
- A pinned v0.9.x release asset for `tobu-fnx` so qwen38 can become `available`.
