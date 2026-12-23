#!/usr/bin/env bash
# Start/stop the tobu server for one engine (default: the engine saved by install.sh, else the registry default
# qwen4-35b-a3b). The engine runs in a container via scripts/run-fnx.sh; engines/<edition>/manifest.json gives the
# model files, server engine, port, slots, context and the preset with the engine flags.
#
#   scripts/serve.sh start | stop | status [--engine ID] [--preset NAME]
#
# Environment (defaults in brackets; [manifest] = engines/<edition>/manifest.json of the engine):
#   TOBU_EDITION   engine (model id or alias) when --engine is not given [saved by install.sh, else registry default]
#   TOBU_PRESET    preset when --preset is not given [manifest serve.default_preset]; the preset's KEY=value lines
#                  (e.g. TOBU_FNX_*) are exported unless already set
#   TOBU_GGUF      first shard of the model [$HOME/models/<model_dir>/<model file>]
#   TOBU_MTP       MTP draft head [$HOME/models/<model_dir>/<mtp file>]; missing file -> start without MTP (slower, same output)
#   TOBU_DFLASH    DFlash2 causal block drafter [$HOME/models/<model_dir>/<dflash file>, if the engine has one];
#                  set empty (TOBU_DFLASH=) to disable DFlash2 and keep MTP + SuffixDecoding
#   TOBU_FNX_MMPROJ optional vision projector [$HOME/models/<model_dir>/<mmproj file>, if present]
#   TOBU_SLOTS [manifest]  TOBU_HOST [127.0.0.1]  TOBU_PORT [manifest, 8080]  TOBU_MAX_LEN [manifest]
#   TOBU_PY        [<repo>/.venv/bin/python if present, else python3]
#   TOBU_STATE     directory for PID file and log [$HOME/.local/state/tobu]
#   TOBU_ARGS      extra server flags, e.g. "--ban-scripts cjk --default-thinking-budget 16384"
#   TOBU_START_TIMEOUT  seconds to wait for /health 200 [900]
#   TOBU_DOCKER    [docker]; image/mount settings: see scripts/run-fnx.sh
#   TOBU_ENV_FILE  settings file [<checkout>/.tobu.d/<model id>.env if it exists, else <checkout>/.tobu.env when it
#                  belongs to the engine]
# Settings saved by install.sh are used unless already set in the environment.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$ROOT/scripts/tobu-env.sh"
CMD=${1:-status}; [ $# -gt 0 ] && shift
ENGINE_ARG=""; PRESET_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --engine|--preset) [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
      if [ "$1" = --engine ]; then ENGINE_ARG=$2; else PRESET_ARG=$2; fi; shift ;;
    --engine=*) ENGINE_ARG=${1#--engine=} ;;
    --preset=*) PRESET_ARG=${1#--preset=} ;;
    --fast) PRESET_ARG=fast; export TOBU_Q4_FAST=1 ;;
    *) echo "usage: $0 start|stop|status [--engine ID] [--preset NAME] [--fast]" >&2; exit 2 ;;
  esac
  shift
done
reg() { python3 -I "$ROOT/scripts/engines.py" "$@"; }
saved_edition() { local e; e=$(sed -n 's/^TOBU_EDITION=//p' "$1" 2>/dev/null | tail -n 1); echo "${e:-$(reg default)}"; }
REQ=${ENGINE_ARG:-${TOBU_EDITION:-}}
if [ -z "${TOBU_ENV_FILE:-}" ]; then
  TOBU_ENV_FILE=$ROOT/.tobu.env
  if [ -n "$REQ" ]; then
    id=$(reg resolve "$REQ") || exit 2
    if [ -f "$ROOT/.tobu.d/$id.env" ]; then TOBU_ENV_FILE=$ROOT/.tobu.d/$id.env
    elif [ "$(reg resolve "$(saved_edition "$ROOT/.tobu.env")")" != "$id" ]; then TOBU_ENV_FILE=/dev/null   # other engine's
    fi
  fi
fi
export TOBU_ENV_FILE
tobu_load_env "$ROOT"
TOBU_ENV_FILE=$ROOT/.tobu.env tobu_load_env "$ROOT" TOBU_PY TOBU_IMAGE   # shared by all engines
[ -n "$ENGINE_ARG" ] && export TOBU_EDITION=$ENGINE_ARG
EDITION=$(reg resolve "${TOBU_EDITION:-$(saved_edition "$TOBU_ENV_FILE")}") || exit 2
export TOBU_EDITION=$EDITION
ed=$(reg shell "$EDITION" --preset "${PRESET_ARG:-${TOBU_PRESET:-}}") || exit 2
eval "$ed"
case "$ED_STATUS" in coming-soon) echo "$ED_MODEL_ID is coming soon (no engine in this checkout yet)" >&2; exit 2 ;; esac
[ "$ED_RUNTIME" = tobu-server ] || [ "$ED_RUNTIME" = edition-server ] || { echo "$ED_MODEL_ID: runtime $ED_RUNTIME is not started by serve.sh" >&2; exit 2; }

MODEL_DIR_DEFAULT=$HOME/models/$ED_MODEL_DIR
export TOBU_GGUF=${TOBU_GGUF:-$MODEL_DIR_DEFAULT/$ED_GGUF}
if [ -n "$ED_MTP" ]; then export TOBU_MTP=${TOBU_MTP:-$MODEL_DIR_DEFAULT/$ED_MTP}; else export TOBU_MTP=${TOBU_MTP:-}; fi
if [ -n "$ED_DFLASH" ]; then export TOBU_DFLASH=${TOBU_DFLASH-$MODEL_DIR_DEFAULT/$ED_DFLASH}; else export TOBU_DFLASH=${TOBU_DFLASH-}; fi
if [ -n "$ED_MMPROJ" ] && [ -z "${TOBU_FNX_MMPROJ+x}" ] && [ -f "$MODEL_DIR_DEFAULT/$ED_MMPROJ" ]; then
  export TOBU_FNX_MMPROJ=$MODEL_DIR_DEFAULT/$ED_MMPROJ
fi

# Engine defaults of the preset (engines/<edition>/presets/<preset>.env; all lossless / bit-exact for the shipped ones).
tobu_load_preset "$ED_PRESET_FILE"
export TOBU_DOCKER_LABEL=${TOBU_DOCKER_LABEL:-$ED_LABEL}

HOST=${TOBU_HOST:-127.0.0.1}
PORT=${TOBU_PORT:-$ED_PORT}
PY=${TOBU_PY:-$([ -x "$ROOT/.venv/bin/python" ] && echo "$ROOT/.venv/bin/python" || echo python3)}
LEN=${TOBU_MAX_LEN:-$ED_MAX_LEN}; SLOTS=${TOBU_SLOTS:-$ED_SLOTS}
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
    mkdir -p "$STATE"
    echo "===== start $(date -u +%FT%TZ) =====" >> "$LOG"
    if [ "$ED_RUNTIME" = edition-server ]; then
      BIN_PATH=$ROOT/engine/build/$ED_BIN
      [ -x "$BIN_PATH" ] || { echo "engine binary not found: $BIN_PATH (run ./install.sh --engine $EDITION)" >&2; exit 1; }
      ed_extra=(--slots "$SLOTS")
      if [ -n "${TOBU_FNX_MMPROJ:-}" ] && [ -f "$TOBU_FNX_MMPROJ" ]; then
        ed_extra+=(--mmproj "$TOBU_FNX_MMPROJ")
      fi
      if [ -n "${TOBU_NEMO_DISK_DIR:-${TOBU_FNX_DISK_DIR:-}}" ]; then
        ed_extra+=(--disk-dir "${TOBU_NEMO_DISK_DIR:-${TOBU_FNX_DISK_DIR:-}}")
      fi
      [ "${TOBU_NEMO_FAST:-0}" = 1 ] && ed_extra+=(--fast)
      # shellcheck disable=SC2086  # TOBU_ARGS: extra flags, split on purpose
      nohup "$PY" -I "$ROOT/$ED_SERVER_SCRIPT" \
        --bin "$BIN_PATH" --model "$TOBU_GGUF" --model-id "$ED_MODEL_ID" \
        --host "$HOST" --port "$PORT" --context "$LEN" \
        --batch "${TOBU_NEMO_BATCH:-4096}" --draft "${TOBU_NEMO_DRAFT:-3}" \
        --docker-image "${TOBU_IMAGE:-tobu-build:gfx1151}" \
        --cache-max-gb "${TOBU_NEMO_CACHE_GB:-20}" \
        ${ed_extra[@]+"${ed_extra[@]}"} ${ED_ARGS[@]+"${ED_ARGS[@]}"} ${TOBU_ARGS:-} </dev/null >>"$LOG" 2>&1 &
    else
      extra=()
      if [ -n "${TOBU_MTP:-}" ] && [ -f "$TOBU_MTP" ]; then
        extra+=(--fnx-mtp "$TOBU_MTP")
      else
        echo "note: MTP head not found (${TOBU_MTP:-unset}) - starting without MTP (slower, same output)"
      fi
      if [ -n "${TOBU_DFLASH:-}" ] && [ -f "$TOBU_DFLASH" ]; then
        extra+=(--dflash "$TOBU_DFLASH")
      fi
      # shellcheck disable=SC2086  # TOBU_ARGS: extra flags, split on purpose
      nohup "$PY" -I "$ROOT/server/server.py" --engine "$ED_SERVER_ENGINE" --gguf "$TOBU_GGUF" ${extra[@]+"${extra[@]}"} \
        --max-len "$LEN" --slots "$SLOTS" --host "$HOST" --port "$PORT" ${ED_ARGS[@]+"${ED_ARGS[@]}"} ${TOBU_ARGS:-} </dev/null >>"$LOG" 2>&1 &
    fi
    echo $! > "$PID"
    t0=$(date +%s)
    while :; do
      if health; then echo "ready (PID $(cat "$PID"), http://$URL_HOST:$PORT, engine $EDITION, log $LOG)"; exit 0; fi
      if ! running; then echo "server exited, see $LOG" >&2; tail -n 20 "$LOG" >&2; rm -f "$PID"; exit 1; fi
      if [ $(( $(date +%s) - t0 )) -ge "$TIMEOUT" ]; then
        echo "not ready after ${TIMEOUT} s - stopping (log $LOG)" >&2
        "$0" stop --engine "$EDITION" >/dev/null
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
      echo "running (PID $(cat "$PID"), http://$URL_HOST:$PORT, engine $EDITION)"
      health && echo "health: ok" || echo "health: not ready"
    else
      echo "not running"; exit 3
    fi ;;
  *)
    echo "usage: $0 start|stop|status [--engine ID] [--preset NAME] [--fast]" >&2; exit 2 ;;
esac
