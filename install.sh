#!/bin/bash
# tobu install for AMD Strix Halo (Ryzen AI Max+ 395, gfx1151, 128 GB): Qwen4-35B-A3B edition.
# Downloads and verifies the engine binary + model weights (UD-Q4_K_XL + official Dec-7 MTP + DFlash2 + mmproj),
# then starts the OpenAI- and Anthropic-compatible server on 127.0.0.1:8080.
#
#   ./install.sh                 download + verify + start
#   ./install.sh --no-start      download + verify only
#   ./install.sh --build         build the engine from source in Docker instead of downloading the release binary
#   ./install.sh --no-vision     skip downloading mmproj-BF16.gguf (~861 MB)
#   ./install.sh --no-dflash     skip downloading dflash-Qwen4-35B-A3B-Q8_0.gguf (~412 MB)
#
# What it does NOT do: no sudo, no system packages, no services, no changes outside this folder and TOBU_MODELS.
# It checks prerequisites (Docker with GPU access, python3, curl, sha256sum, ~42 GB free disk).
# Env: TOBU_MODELS (model folder, default ~/models/Qwen4-35B-A3B-UD-Q4_K_XL), TOBU_RELEASE (release tag),
#      TOBU_REPO (GitHub repo of the release asset), TOBU_IMAGE (default tobu-build:gfx1151),
#      TOBU_PY (Python with server/requirements.txt).
# The chosen settings (model folder and files, MTP head, DFlash2, vision, image) are saved in .tobu.env, so
# ./tobu serve and ./tobu bench use them without exporting anything again.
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
USER_PY=${TOBU_PY:-}
. "$H/scripts/tobu-env.sh" && tobu_load_env "$H" TOBU_MODELS TOBU_IMAGE TOBU_PY
M=${TOBU_MODELS:-$HOME/models/Qwen4-35B-A3B-UD-Q4_K_XL}
REPO=${TOBU_REPO:-hakobu/tobu-dist}
TAG=${TOBU_RELEASE:-v0.9.2}
IMAGE=${TOBU_IMAGE:-tobu-build:gfx1151}
BIN=$H/engine/build/tobu-q4-35b

# Model: unsloth/Qwen4-35B-A3B-GGUF, pinned revision (Apache License 2.0).
# Includes UD-Q4_K_XL (2 shards, ~34 GiB), official Dec-7 Q8_0 MTP head (~1.9 GiB),
# optional DFlash2 Q8_0 causal block drafter (~412 MiB, converted from RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0),
# and optional mmproj-BF16.gguf (~861 MiB) for vision input.
HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad
MODEL_FILES=(
  "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"
  "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
  "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"
)
DFLASH_ENTRY="MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf 641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c"
MMPROJ_ENTRY="mmproj-BF16.gguf db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"
QWEN_LICENSE=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/LICENSE
# Release binary checksum (reproducible engine/build.sh output; pin to final release tag binary before publishing).
BIN_SHA256=${TOBU_BIN_SHA256:-6edf2b5d2bdf41905ee220219ec31ebae9ad62153fc1318dd9d2776caa31a150}

START=1; BUILD=0; WITH_DFLASH=1; WITH_VISION=1
for a in "$@"; do
  case "$a" in
    --no-start) START=0 ;;
    --build) BUILD=1 ;;
    --no-dflash) WITH_DFLASH=0 ;;
    --no-vision) WITH_VISION=0 ;;
    -h|--help) sed -n 2,18p "$H/install.sh"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

[ "$WITH_DFLASH" = 1 ] && MODEL_FILES+=("$DFLASH_ENTRY")
[ "$WITH_VISION" = 1 ] && MODEL_FILES+=("$MMPROJ_ENTRY")

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

# ---- prerequisites (checked, never installed) ----------------------------------------------------------------------
for c in docker python3 curl sha256sum; do command -v $c >/dev/null || die "$c not found – please install it"; done
docker info >/dev/null 2>&1 || die "docker is not usable by $(id -un) (is the daemon running, are you in the docker group?)"
[ -e /dev/kfd ] && [ -d /dev/dri ] || die "/dev/kfd or /dev/dri missing – amdgpu kernel driver with ROCm (KFD) support needed"
id -nG | tr ' ' '\n' | grep -qx render || echo "note: you are not in the 'render' group; the container gets it via --group-add, which is fine"
grep -q gfx1151 /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null || \
  grep -qi "gfx_target_version 110501" /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null || \
  echo "warning: no gfx1151 GPU found in the KFD topology – this edition is built for Strix Halo only"
mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
[ "$mem" -ge 64 ] || echo "warning: ${mem} GB RAM visible; Qwen4-35B-A3B UD-Q4_K_XL with 4 slots needs ~64-96 GB of unified memory"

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

# ---- engine binary ---------------------------------------------------------------------------------------------------
if [ "$BUILD" = 1 ]; then
  say "building tobu-q4-35b from source (10–20 min)"
  TOBU_IMAGE=$IMAGE "$H/engine/build.sh" "$H/engine/build"
  if [ "$(sha "$BIN")" = "$BIN_SHA256" ]; then say "source build reproduces the release binary (sha256 ${BIN_SHA256:0:16}…)"
  else echo "note: built binary sha256 $(sha "$BIN" | cut -c1-16)… (release pin ${BIN_SHA256:0:16}…)"; fi
elif [ ! -x "$BIN" ] || [ "$(sha "$BIN")" != "$BIN_SHA256" ]; then
  say "downloading tobu-q4-35b ($TAG)"
  mkdir -p "$(dirname "$BIN")"
  if ! curl -fL --retry 3 -o "$BIN.part" "https://github.com/$REPO/releases/download/$TAG/tobu-q4-35b"; then
    rm -f "$BIN.part"
    die "could not download release binary ($TAG/tobu-q4-35b); run ./install.sh --build to build from source"
  fi
  [ "$(sha "$BIN.part")" = "$BIN_SHA256" ] || { rm -f "$BIN.part"; die "tobu-q4-35b checksum mismatch"; }
  chmod +x "$BIN.part" && mv "$BIN.part" "$BIN"
fi
say "engine: $BIN ($(sha "$BIN" | cut -c1-16)…)"

# ---- model (~34 GiB UD-Q4_K_XL + 1.9 GiB MTP + 0.4 GiB DFlash2 + 0.9 GiB mmproj) -------------------------------------
mkdir -p "$M"
need=0
for e in "${MODEL_FILES[@]}"; do set -- $e; [ -f "$M/$(basename "$1")" ] || need=1; done
if [ "$need" = 1 ]; then
  free=$(df -Pk "$M" | awk 'NR==2{print int($4/1048576)}')
  [ "$free" -ge 42 ] || die "only ${free} GB free in $M, ~42 GB needed"
  say "model weights: unsloth/Qwen4-35B-A3B-GGUF (Apache License 2.0)"
  echo "    $QWEN_LICENSE"
  echo "    The weights keep their publishers' terms and are not bundled with tobu."
fi
for e in "${MODEL_FILES[@]}"; do
  set -- $e; f="$M/$(basename "$1")"
  if [ -f "$f" ] && [ -f "$f.ok" ] && [ "$(cat "$f.ok")" = "$2" ]; then continue; fi
  if [ -f "$f" ]; then
    say "checking existing $(basename "$1")"
    if [ "$(sha "$f")" = "$2" ]; then echo "$2" > "$f.ok"; continue; fi
    die "$f exists but its checksum does not match the pinned revision – move it away and run again"
  fi
  say "downloading $(basename "$1")"
  curl -fL --retry 5 -C - -o "$f.part" "$HF/$1"
  say "verifying $(basename "$1")"
  [ "$(sha "$f.part")" = "$2" ] || die "checksum mismatch for $(basename "$1") (delete $f.part and retry)"
  mv "$f.part" "$f" && echo "$2" > "$f.ok"
done
say "model: $M"

export TOBU_GGUF=$M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export TOBU_MTP=$M/mtp-Qwen4-35B-A3B-Q8_0.gguf
export TOBU_DFLASH=$([ "$WITH_DFLASH" = 1 ] && echo "$M/dflash-Qwen4-35B-A3B-Q8_0.gguf" || echo "")
export TOBU_FNX_MMPROJ=$([ "$WITH_VISION" = 1 ] && echo "$M/mmproj-BF16.gguf" || echo "")

# ---- settings for ./tobu serve / ./tobu bench (.tobu.env; the environment still wins) -------------------------------
{ echo "TOBU_MODELS=$M"
  echo "TOBU_GGUF=$TOBU_GGUF"
  echo "TOBU_MTP=$TOBU_MTP"
  [ -n "$TOBU_DFLASH" ] && echo "TOBU_DFLASH=$TOBU_DFLASH"
  [ -n "$TOBU_FNX_MMPROJ" ] && echo "TOBU_FNX_MMPROJ=$TOBU_FNX_MMPROJ"
  echo "TOBU_IMAGE=$IMAGE"
  [ -n "$USER_PY" ] && echo "TOBU_PY=$USER_PY"
  true; } > "$H/.tobu.env"
say "settings saved in $H/.tobu.env (model, MTP head, DFlash2, vision, image)"
[ "$START" = 1 ] || { say "installed. Start with: ./tobu serve start"; exit 0; }
say "starting the server (first load ~20–40 s)"
"$H/scripts/serve.sh" start
cat <<EOF

tobu is running: OpenAI-compatible API at http://127.0.0.1:8080/v1 (model: qwen4-35b-a3b), chat page at http://127.0.0.1:8080/chat
  curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'
Stop: ./tobu serve stop      Benchmark: ./tobu bench (--quick for 1 run per prompt)
EOF
}

main "$@"
