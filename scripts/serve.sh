#!/usr/bin/env bash
# Start/stop the tobu server (Qwen4-35B-A3B on gfx1151, engine in a container via scripts/run-fnx.sh).
#
#   scripts/serve.sh start [--fast] | stop | status
#
# Environment (defaults in brackets):
#   TOBU_Q4_FAST   opt-in distribution-exact fast preset (0 [default, exact] | 1, or pass --fast):
#                  sets TOBU_FNX_PREFILL_CHUNK=16384 (bit-exact greedy, +~6% long-context prefill,
#                  ~2.9 GiB extra GTT scratch) and TOBU_FNX_DFLASH_SAMPLED_CUT=0.25 (exact
#                  distribution-preserving speculative sampling, faster unseeded sampled decode).
#   TOBU_GGUF      first shard of the model [$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf]
#   TOBU_MTP       MTP draft head [$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL/mtp-Qwen4-35B-A3B-Q8_0.gguf];
#                  missing file -> start without MTP (slower, same output)
#   TOBU_DFLASH    DFlash2 causal block drafter [$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL/dflash-Qwen4-35B-A3B-Q8_0.gguf];
#                  set empty (TOBU_DFLASH=) to disable DFlash2 and keep MTP + SuffixDecoding
#   TOBU_FNX_MMPROJ optional vision projector [$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL/mmproj-BF16.gguf]
#   TOBU_SLOTS [4]  TOBU_HOST [127.0.0.1]  TOBU_PORT [8080]  TOBU_MAX_LEN [131072] (up to 524288)
#   TOBU_PY        [<repo>/.venv/bin/python if present, else python3]
#   TOBU_STATE     directory for PID file and log [$HOME/.local/state/tobu]
#   TOBU_ARGS      extra server flags, e.g. "--ban-scripts cjk --default-thinking-budget 16384"
#   TOBU_START_TIMEOUT  seconds to wait for /health 200 [900]
#   TOBU_DOCKER    [docker]; image/mount settings: see scripts/run-fnx.sh
# Settings saved by install.sh in <checkout>/.tobu.env are used unless already set in the environment.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$ROOT/scripts/tobu-env.sh" && tobu_load_env "$ROOT"
MODEL_DIR_DEFAULT=$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL
export TOBU_GGUF=${TOBU_GGUF:-$MODEL_DIR_DEFAULT/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
export TOBU_MTP=${TOBU_MTP:-$MODEL_DIR_DEFAULT/mtp-Qwen4-35B-A3B-Q8_0.gguf}
export TOBU_DFLASH=${TOBU_DFLASH-$MODEL_DIR_DEFAULT/dflash-Qwen4-35B-A3B-Q8_0.gguf}
if [ -z "${TOBU_FNX_MMPROJ+x}" ] && [ -f "$MODEL_DIR_DEFAULT/mmproj-BF16.gguf" ]; then
  export TOBU_FNX_MMPROJ=$MODEL_DIR_DEFAULT/mmproj-BF16.gguf
fi

# Parse optional --fast anywhere on the command line (e.g. `serve.sh start --fast` or `serve.sh --fast start`).
CMD=""
for arg in "$@"; do
  case "$arg" in
    --fast) export TOBU_Q4_FAST=1 ;;
    *) [ -z "$CMD" ] && CMD="$arg" || { echo "usage: $0 start [--fast]|stop|status" >&2; exit 2; } ;;
  esac
done
CMD=${CMD:-status}
export TOBU_Q4_FAST=${TOBU_Q4_FAST:-0}

# Production Qwen4-35B-A3B speculative decoding & prefix-cache defaults (all lossless / distribution-exact).
export TOBU_FNX_PLE_GPU=${TOBU_FNX_PLE_GPU:-1}
export TOBU_FNX_SAVE_BORROWED=${TOBU_FNX_SAVE_BORROWED:-1}
export TOBU_FNX_XSTORE_TOKENS=${TOBU_FNX_XSTORE_TOKENS:-0}
if [ "$TOBU_Q4_FAST" = "1" ]; then
  export TOBU_FNX_PREFILL_CHUNK=${TOBU_FNX_PREFILL_CHUNK:-16384}
  export TOBU_FNX_DFLASH_SAMPLED_CUT=${TOBU_FNX_DFLASH_SAMPLED_CUT:-0.25}
else
  export TOBU_FNX_PREFILL_CHUNK=${TOBU_FNX_PREFILL_CHUNK:-4096}
  export TOBU_FNX_DFLASH_SAMPLED_CUT=${TOBU_FNX_DFLASH_SAMPLED_CUT:-0.65}
fi
export TOBU_FNX_POSTDECODE_CP=${TOBU_FNX_POSTDECODE_CP:-1}
export TOBU_FNX_AUTO_TOOLS_CP=${TOBU_FNX_AUTO_TOOLS_CP:-1}
export TOBU_FNX_MSG_CP=${TOBU_FNX_MSG_CP:-1}
export TOBU_FNX_SUFFIX=${TOBU_FNX_SUFFIX:-1}
export TOBU_FNX_DEFER_LOGITS=${TOBU_FNX_DEFER_LOGITS:-1}
export TOBU_FNX_DRAFT_LATIN=${TOBU_FNX_DRAFT_LATIN:-1}
export TOBU_FNX_ASYNC_MTP_KV=${TOBU_FNX_ASYNC_MTP_KV:-1}
export TOBU_FNX_DFLASH_MODE=${TOBU_FNX_DFLASH_MODE:-auto}
export TOBU_FNX_DFLASH_CUT=${TOBU_FNX_DFLASH_CUT:-0.40}
export TOBU_FNX_DFLASH_SAMPLED=${TOBU_FNX_DFLASH_SAMPLED:-1}
export TOBU_FNX_DFLASH_MIN_TOKENS=${TOBU_FNX_DFLASH_MIN_TOKENS:-3.0}
export TOBU_FNX_MTP_SAMPLED_GATE=${TOBU_FNX_MTP_SAMPLED_GATE:-0.95}
export TOBU_FNX_MTP_SAMPLED_WEAK_DROP=${TOBU_FNX_MTP_SAMPLED_WEAK_DROP:-0.55}
export TOBU_FNX_MTP_RETRY_TOKENS=${TOBU_FNX_MTP_RETRY_TOKENS:-4}
export TOBU_LOOP_BRAKE=${TOBU_LOOP_BRAKE:-1}
export TOBU_DOCKER_LABEL=${TOBU_DOCKER_LABEL:-tobu=q4-35b}

HOST=${TOBU_HOST:-127.0.0.1}
PORT=${TOBU_PORT:-8080}
PY=${TOBU_PY:-$([ -x "$ROOT/.venv/bin/python" ] && echo "$ROOT/.venv/bin/python" || echo python3)}
LEN=${TOBU_MAX_LEN:-131072}; SLOTS=${TOBU_SLOTS:-4}
STATE=${TOBU_STATE:-$HOME/.local/state/tobu}
TIMEOUT=${TOBU_START_TIMEOUT:-900}
DOCKER=${TOBU_DOCKER:-docker}
PID=$STATE/tobu-server-$PORT.pid
LOG=$STATE/tobu-server-$PORT.log
URL_HOST=$HOST; [ "$HOST" = "0.0.0.0" ] && URL_HOST=127.0.0.1

running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }

health() {
  if command -v curl >/dev/null 2>&1; then
    curl -sf -o /dev/null --max-time 5 "http://$URL_HOST:$PORT/health"
  else
    "$PY" -c 'import sys, urllib.request
try:
    sys.exit(0 if urllib.request.urlopen(sys.argv[1], timeout=5).status == 200 else 1)
except Exception:
    sys.exit(1)' "http://$URL_HOST:$PORT/health"
  fi
}

engine_containers() { "$DOCKER" ps -q --filter "label=$TOBU_DOCKER_LABEL" 2>/dev/null; }

case "$CMD" in
  start)
    if running; then echo "already running (PID $(cat "$PID"), http://$URL_HOST:$PORT)"; exit 0; fi
    [ -f "$TOBU_GGUF" ] || { echo "model not found: $TOBU_GGUF (set TOBU_GGUF)" >&2; exit 1; }
    extra=()
    if [ -n "${TOBU_MTP:-}" ] && [ -f "$TOBU_MTP" ]; then
      extra+=(--fnx-mtp "$TOBU_MTP")
    else
      echo "note: MTP head not found (${TOBU_MTP:-unset}) - starting without MTP (slower, same output)"
    fi
    if [ -n "${TOBU_DFLASH:-}" ] && [ -f "$TOBU_DFLASH" ]; then
      extra+=(--dflash "$TOBU_DFLASH")
    fi
    mkdir -p "$STATE"
    echo "===== start $(date -u +%FT%TZ) =====" >> "$LOG"
    # shellcheck disable=SC2086  # TOBU_ARGS: extra flags, split on purpose
    nohup "$PY" -I "$ROOT/server/server.py" --engine q4-35b --gguf "$TOBU_GGUF" ${extra[@]+"${extra[@]}"} \
      --max-len "$LEN" --slots "$SLOTS" --host "$HOST" --port "$PORT" --arm C ${TOBU_ARGS:-} </dev/null >>"$LOG" 2>&1 &
    echo $! > "$PID"
    t0=$(date +%s)
    while :; do
      if health; then echo "ready (PID $(cat "$PID"), http://$URL_HOST:$PORT, log $LOG)"; exit 0; fi
      if ! running; then echo "server exited, see $LOG" >&2; tail -n 20 "$LOG" >&2; rm -f "$PID"; exit 1; fi
      if [ $(( $(date +%s) - t0 )) -ge "$TIMEOUT" ]; then
        echo "not ready after ${TIMEOUT} s - stopping (log $LOG)" >&2
        "$0" stop >/dev/null
        exit 1
      fi
      sleep 2
    done ;;
  stop)
    if [ -f "$PID" ]; then
      p=$(cat "$PID")
      kill "$p" 2>/dev/null
      for _ in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
      kill -9 "$p" 2>/dev/null
      rm -f "$PID"
    else
      echo "no PID file ($PID)"
    fi
    for _ in $(seq 1 90); do [ -z "$(engine_containers)" ] && break; sleep 1; done
    left=$(engine_containers)
    if [ -n "$left" ]; then
      echo "engine container still running after 90 s - killing it"
      # shellcheck disable=SC2086
      "$DOCKER" kill $left >/dev/null
      for _ in $(seq 1 30); do [ -z "$(engine_containers)" ] && break; sleep 1; done
    fi
    echo "stopped" ;;
  status)
    if running; then
      echo "running (PID $(cat "$PID"), http://$URL_HOST:$PORT)"
      health && echo "health: ok" || echo "health: not ready"
    else
      echo "not running"; exit 3
    fi ;;
  *)
    echo "usage: $0 start [--fast]|stop|status" >&2; exit 2 ;;
esac
