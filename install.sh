#!/bin/bash
# tobu install for AMD Strix Halo (Ryzen AI Max+ 395, gfx1151, 128 GB). Default: the Qwen4-35B-A3B edition.
# Downloads and verifies the engine binary + model weights of the chosen engine(s) (engines/registry.json), then starts
# the OpenAI- and Anthropic-compatible server on 127.0.0.1:8080.
#
#   ./install.sh                 download + verify + start the default engine (qwen4-35b-a3b, same as v0.9.0)
#   ./install.sh --no-start      download + verify only
#   ./install.sh --build         build the engine from source in Docker instead of downloading the release binary
#   ./install.sh --no-vision     skip downloading mmproj-BF16.gguf (~861 MB)
#   ./install.sh --no-dflash     skip downloading dflash-Qwen4-35B-A3B-Q8_0.gguf (~412 MB)
#   ./install.sh --engine ID     install engine ID instead (model id or alias; comma-separated or repeated for several:
#                                the first one is started and becomes the default of ./tobu serve)
#   ./install.sh --preset NAME   server preset of the started engine (engines/<edition>/manifest.json, e.g. low-mem)
#   ./install.sh --list-engines  show the engines of this checkout (incl. coming soon) and exit
#
# What it does NOT do: no sudo, no system packages, no services, no changes outside this folder and the model folders.
# It checks prerequisites (Docker with GPU access, python3, curl, sha256sum, free disk as the engine needs).
# Env: TOBU_MODELS (model folder of the first engine, default ~/models/<model_dir of the engine>), TOBU_MODELS_ROOT
#      (parent of the other engines' model folders, default ~/models), TOBU_RELEASE (release tag), TOBU_REPO (GitHub
#      repo of the release asset), TOBU_IMAGE (default tobu-build:gfx1151), TOBU_PY (Python with server/requirements.txt).
# The chosen settings (engine, model folder and files, MTP head, DFlash2, vision, image) are saved in .tobu.env (first
# engine) and .tobu.d/<model id>.env (each engine), so ./tobu serve and ./tobu bench use them without exporting again.
set -euo pipefail
main() {
is_checkout() { [ -d "$1/docker" ] && [ -d "$1/engine" ] && [ -d "$1/scripts" ]; }
SRC=${BASH_SOURCE[0]:-}
H=$([ -n "$SRC" ] && [ -f "$SRC" ] && cd "$(dirname "$SRC")" && pwd || pwd)
if ! is_checkout "$H"; then
  D=${TOBU_DIR:-$PWD/tobu-dist}
  command -v git >/dev/null || { echo "error: git not found – please install it" >&2; exit 1; }
  if is_checkout "$D"; then
    echo "==> using existing checkout $D (not updated; run: git -C $D pull)"
  elif [ -e "$D" ]; then
    echo "error: $D exists but is not a tobu-dist checkout (set TOBU_DIR to another folder)" >&2; exit 1
  else
    echo "==> cloning tobu-dist into $D"
    git clone --depth 1 https://github.com/hakobu/tobu-dist "$D"
  fi
  exec bash "$D/install.sh" "$@"
fi

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

START=1; BUILD=0; WITH_DFLASH=1; WITH_VISION=1; LIST=0; PRESET=""; WANT=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no-start) START=0 ;;
    --build) BUILD=1 ;;
    --no-dflash) WITH_DFLASH=0 ;;
    --no-vision) WITH_VISION=0 ;;
    --list-engines) LIST=1 ;;
    --engine|--preset)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "option $1 needs a value"; exit 2; }
      if [ "$1" = --engine ]; then IFS=, read -r -a e <<< "$2"; WANT+=("${e[@]}"); else PRESET=$2; fi
      shift ;;
    --engine=*) IFS=, read -r -a e <<< "${1#--engine=}"; WANT+=("${e[@]}") ;;
    --preset=*) PRESET=${1#--preset=} ;;
    -h|--help) sed -n 2,22p "$H/install.sh"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done

# ---- engines (engines/registry.json + engines/<edition>/manifest.json, read with the system python3) ---------------
command -v python3 >/dev/null || die "python3 not found – please install it"
reg() { python3 -I "$H/scripts/engines.py" "$@"; }
load_ed() { local out; out=$(reg shell "$@") || exit 1; eval "$out"; }   # sets ED_* (see scripts/engines.py shell)
if [ "$LIST" = 1 ]; then reg list --all; echo "(* = default; install one with ./install.sh --engine <model id>)"; exit 0; fi
[ ${#WANT[@]} -gt 0 ] || WANT=("$(reg default)")
OPT=""; [ "$WITH_DFLASH" = 1 ] && OPT+="dflash,"; [ "$WITH_VISION" = 1 ] && OPT+="vision,"
ENGINES=()
for w in "${WANT[@]}"; do
  id=$(reg resolve "$w") || exit 1
  case " ${ENGINES[*]-} " in *" $id "*) continue ;; esac
  ENGINES+=("$id")
done
NEED_BUILD=$BUILD; MIN_MEM=0
for id in "${ENGINES[@]}"; do
  load_ed "$id"
  case "$ED_STATUS" in
    coming-soon) die "$ED_MODEL_ID is coming soon and cannot be installed from this checkout yet (see docs/MULTI-ENGINE.md)" ;;
    source-only) NEED_BUILD=1 ;;
  esac
  [ "$ED_BOXES" = 1 ] || die "$ED_MODEL_ID needs $ED_BOXES boxes ($ED_LINK); multi-box install is not supported by install.sh yet"
  if [ "$ED_MIN_MEM_GIB" -gt "$MIN_MEM" ]; then MIN_MEM=$ED_MIN_MEM_GIB; fi
done
PRIMARY=${ENGINES[0]}
[ -z "$PRESET" ] || reg shell "$PRIMARY" --preset "$PRESET" >/dev/null || exit 1

# Settings of an earlier run (.tobu.env, .tobu.d/<id>.env). A saved TOBU_MODELS only counts for the engine it was saved
# for (a .tobu.env without TOBU_EDITION comes from v0.9.0 and belongs to the default engine).
USER_PY=${TOBU_PY:-}; USER_MODELS=${TOBU_MODELS:-}
. "$H/scripts/tobu-env.sh" && tobu_load_env "$H" TOBU_IMAGE TOBU_PY
saved() { [ -f "$1" ] || return 0; sed -n "s/^$2=//p" "$1" | tail -n 1; }   # saved <file> <KEY> (missing file: empty)
SAVED_EDITION=$(saved "$H/.tobu.env" TOBU_EDITION); SAVED_EDITION=$(reg resolve "${SAVED_EDITION:-$(reg default)}" 2>/dev/null || true)
SAVED_MODELS=$(saved "$H/.tobu.env" TOBU_MODELS)   # read once: .tobu.env is rewritten below
model_dir() { # model_dir <model id> <model_dir of the manifest>
  local m=""
  if [ "$1" = "$PRIMARY" ]; then m=$USER_MODELS; fi
  if [ -z "$m" ]; then m=$(saved "$H/.tobu.d/$1.env" TOBU_MODELS); fi
  if [ -z "$m" ] && [ "$1" = "$SAVED_EDITION" ]; then m=$SAVED_MODELS; fi
  echo "${m:-$MODELS_ROOT/$2}"
}
REPO=${TOBU_REPO:-}
TAG=${TOBU_RELEASE:-}
IMAGE=${TOBU_IMAGE:-tobu-build:gfx1151}
MODELS_ROOT=${TOBU_MODELS_ROOT:-$HOME/models}

# ---- prerequisites (checked, never installed) ----------------------------------------------------------------------
for c in docker python3 curl sha256sum; do command -v $c >/dev/null || die "$c not found – please install it"; done
docker info >/dev/null 2>&1 || die "docker is not usable by $(id -un) (is the daemon running, are you in the docker group?)"
[ -e /dev/kfd ] && [ -d /dev/dri ] || die "/dev/kfd or /dev/dri missing – amdgpu kernel driver with ROCm (KFD) support needed"
id -nG | tr ' ' '\n' | grep -qx render || echo "note: you are not in the 'render' group; the container gets it via --group-add, which is fine"
grep -q gfx1151 /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null || \
  grep -qi "gfx_target_version 110501" /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null || \
  echo "warning: no gfx1151 GPU found in the KFD topology – this edition is built for Strix Halo only"
mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
[ "$mem" -ge "$MIN_MEM" ] || echo "warning: ${mem} GB RAM visible; ${ENGINES[*]} needs ~${MIN_MEM} GB or more of unified memory"
[ ${#ENGINES[@]} -eq 1 ] || echo "note: several engines are installed; each one alone needs most of the unified memory, so run one at a time (or use the low-mem preset)"

if [ -n "${TOBU_PY:-}" ]; then
  PY=$TOBU_PY
  "$PY" -I -c 'import numpy, tokenizers, jinja2' 2>/dev/null || die "$PY lacks numpy, tokenizers or jinja2 (pip install -r $H/server/requirements.txt)"
else
  PY=$H/.venv/bin/python
  if ! { [ -x "$PY" ] && "$PY" -I -c 'import numpy, tokenizers, jinja2' 2>/dev/null; }; then
    say "creating the Python environment $H/.venv (server/requirements.txt)"
    rm -rf "$H/.venv"
    if python3 -m venv "$H/.venv" >/dev/null 2>&1; then
      "$PY" -m pip install -q -r "$H/server/requirements.txt" || die "pip install -r server/requirements.txt failed"
    elif command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ]; then
      UV=$(command -v uv || echo "$HOME/.local/bin/uv")
      rm -rf "$H/.venv"; say "python3 -m venv is not available here; using uv ($UV)"
      "$UV" venv -q "$H/.venv" && VIRTUAL_ENV=$H/.venv "$UV" pip install -q -r "$H/server/requirements.txt" \
        || { rm -rf "$H/.venv"; die "uv could not create the Python environment"; }
    else
      rm -rf "$H/.venv"
      v=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
      die "python3 -m venv failed: the venv module is missing. Install it with: sudo apt install python3-venv (or python$v-venv),
       or install uv (https://docs.astral.sh/uv/), then run ./install.sh again"
    fi
    "$PY" -I -c 'import numpy, tokenizers, jinja2' || die "Python packages still missing after pip install"
  fi
fi
export TOBU_PY=$PY

# ---- image -----------------------------------------------------------------------------------------------------------
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  say "building the runtime/build image $IMAGE (ROCm 10.1.0, ~10 GB download, once)"
  if docker buildx version >/dev/null 2>&1; then docker buildx build --load -t "$IMAGE" "$H/docker"
  else docker build -t "$IMAGE" "$H/docker"; fi
fi

# ---- engine binaries (runs each selected engine's build script when --build or source-only) -------------------------
BUILT_SCRIPTS=""
if [ "$NEED_BUILD" = 1 ]; then
  for id in "${ENGINES[@]}"; do
    load_ed "$id"
    if [ "$BUILD" = 1 ] || [ "$ED_STATUS" = source-only ]; then
      [ -n "$ED_BUILD" ] || die "$ED_MODEL_ID has no build script in manifest"
      case " $BUILT_SCRIPTS " in *" $ED_BUILD "*) continue ;; esac
      say "building $ED_MODEL_ID from source via $ED_BUILD"
      TOBU_IMAGE=$IMAGE "$H/$ED_BUILD" "$H/engine/build"
      BUILT_SCRIPTS="$BUILT_SCRIPTS $ED_BUILD"
    fi
  done
fi
for id in "${ENGINES[@]}"; do
  load_ed "$id"
  BIN=$H/engine/build/$ED_BIN
  BIN_SHA256=${TOBU_BIN_SHA256:-$ED_BIN_SHA256}
  [ ${#ENGINES[@]} -eq 1 ] || BIN_SHA256=$ED_BIN_SHA256   # one override cannot fit several binaries
  if [ "$ED_BIN_PENDING" = 1 ] && [ "$BUILD" = 0 ] && [ -z "${TOBU_BIN_SHA256:-}" ]; then
    die "the release binary of $ED_MODEL_ID is not published for this checkout yet; build it with ./install.sh --build --engine $ED_MODEL_ID"
  fi
  if [ -z "$BIN_SHA256" ]; then
    [ -x "$BIN" ] || die "$ED_BIN was not built (see $H/engine/build/build.log)"
  elif [ "$BUILD" = 1 ]; then
    if [ "$(sha "$BIN")" = "$BIN_SHA256" ]; then say "source build reproduces the release binary (sha256 ${BIN_SHA256:0:16}…)"
    else echo "note: built binary sha256 $(sha "$BIN" | cut -c1-16)… (release pin ${BIN_SHA256:0:16}…)"; fi
  elif [ ! -x "$BIN" ] || [ "$(sha "$BIN")" != "$BIN_SHA256" ]; then
    T=${TAG:-$ED_TAG}; R=${REPO:-$ED_REPO}
    URL=$ED_BIN_URL   # TOBU_RELEASE / TOBU_REPO override the manifest URL
    if [ -n "$TAG$REPO" ] || [ -z "$URL" ]; then URL="https://github.com/$R/releases/download/$T/$ED_ASSET"; fi
    say "downloading $ED_ASSET ($T)"
    mkdir -p "$(dirname "$BIN")"
    if ! curl -fL --retry 3 -o "$BIN.part" "$URL"; then
      rm -f "$BIN.part"
      die "could not download release binary ($T/$ED_ASSET); run ./install.sh --build to build from source"
    fi
    [ "$(sha "$BIN.part")" = "$BIN_SHA256" ] || { rm -f "$BIN.part"; die "$ED_ASSET checksum mismatch"; }
    chmod +x "$BIN.part" && mv "$BIN.part" "$BIN"
  fi
  say "engine: $BIN ($(sha "$BIN" | cut -c1-16)…)"
done

# ---- model weights per engine (pinned Hugging Face revision, sha256 per file) -----------------------------------------
mkdir -p "$H/.tobu.d"
for id in "${ENGINES[@]}"; do
  load_ed "$id" --with "$OPT"
  M=$(model_dir "$id" "$ED_MODEL_DIR")
  mkdir -p "$M"
  need=0
  for e in "${ED_FILES[@]}"; do set -- $e; [ -f "$M/$(basename "$1")" ] || need=1; done
  if [ "$need" = 1 ]; then
    free=$(df -Pk "$M" | awk 'NR==2{print int($4/1048576)}')
    [ "$free" -ge "$ED_DISK_GIB" ] || die "only ${free} GB free in $M, ~$ED_DISK_GIB GB needed"
    lic=$ED_LICENSE; [ "$lic" = Apache-2.0 ] && lic="Apache License 2.0"
    say "model weights: $ED_HF_REPO ($lic)"
    echo "    $ED_LICENSE_URL"
    echo "    The weights keep their publishers' terms and are not bundled with tobu."
  fi
  for e in "${ED_FILES[@]}"; do
    set -- $e; f="$M/$(basename "$1")"
    if [ -f "$f" ] && [ -f "$f.ok" ] && [ "$(cat "$f.ok")" = "$2" ]; then continue; fi
    if [ -f "$f" ]; then
      say "checking existing $(basename "$1")"
      if [ "$(sha "$f")" = "$2" ]; then echo "$2" > "$f.ok"; continue; fi
      die "$f exists but its checksum does not match the pinned revision – move it away and run again"
    fi
    say "downloading $(basename "$1")"
    curl -fL --retry 5 -C - -o "$f.part" "$ED_HF_BASE/$1"
    say "verifying $(basename "$1")"
    [ "$(sha "$f.part")" = "$2" ] || die "checksum mismatch for $(basename "$1") (delete $f.part and retry)"
    mv "$f.part" "$f" && echo "$2" > "$f.ok"
  done
  say "model: $M"

  # ---- settings for ./tobu serve / ./tobu bench (.tobu.d/<id>.env; first engine also .tobu.env; environment wins) -----
  gguf=$M/$ED_GGUF
  dflash=""; [ -n "$ED_DFLASH" ] && [ "$WITH_DFLASH" = 1 ] && dflash=$M/$ED_DFLASH
  mmproj=""; [ -n "$ED_MMPROJ" ] && [ "$WITH_VISION" = 1 ] && mmproj=$M/$ED_MMPROJ
  { echo "TOBU_MODELS=$M"
    echo "TOBU_GGUF=$gguf"
    [ -n "$ED_MTP" ] && echo "TOBU_MTP=$M/$ED_MTP"
    [ -n "$dflash" ] && echo "TOBU_DFLASH=$dflash"
    [ -n "$mmproj" ] && echo "TOBU_FNX_MMPROJ=$mmproj"
    echo "TOBU_IMAGE=$IMAGE"
    [ -n "$USER_PY" ] && echo "TOBU_PY=$USER_PY"
    echo "TOBU_EDITION=$ED_MODEL_ID"
    [ "$id" = "$PRIMARY" ] && [ -n "$PRESET" ] && echo "TOBU_PRESET=$PRESET"
    true; } > "$H/.tobu.d/$ED_MODEL_ID.env"
  if [ "$id" = "$PRIMARY" ]; then
    cp "$H/.tobu.d/$ED_MODEL_ID.env" "$H/.tobu.env"
    export TOBU_GGUF=$gguf TOBU_MTP=${ED_MTP:+$M/$ED_MTP} TOBU_DFLASH=$dflash TOBU_FNX_MMPROJ=$mmproj
    PRIMARY_PORT=$ED_PORT
  fi
done
say "settings saved in $H/.tobu.env and $H/.tobu.d/ (engine, model, MTP head, DFlash2, vision, image)"
[ "$START" = 1 ] || { say "installed. Start with: ./tobu serve start"; exit 0; }
say "starting $PRIMARY (first load ~20–40 s)"
TOBU_EDITION=$PRIMARY TOBU_ENV_FILE=$H/.tobu.env "$H/scripts/serve.sh" start
cat <<EOF

tobu is running: OpenAI-compatible API at http://127.0.0.1:${TOBU_PORT:-$PRIMARY_PORT}/v1 (model: $PRIMARY), chat page at http://127.0.0.1:${TOBU_PORT:-$PRIMARY_PORT}/chat
  curl -s http://127.0.0.1:${TOBU_PORT:-$PRIMARY_PORT}/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'
Stop: ./tobu serve stop      Benchmark: ./tobu bench (--quick for 1 run per prompt)
EOF
if [ ${#ENGINES[@]} -gt 1 ]; then
  echo "Other engines: ./tobu serve start --engine <model id> (stop the running one first, or give it its own TOBU_PORT)"
fi
}

main "$@"
