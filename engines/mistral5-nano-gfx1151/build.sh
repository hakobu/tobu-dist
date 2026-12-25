#!/bin/bash
# Build tobu-mistral5-nano in the official container: engines/mistral5-nano-gfx1151/build.sh [build-dir]
# Bit-identical across build directories and machines via engine/cmake/reproducible.cmake.
# One binary for both: Strix Halo alone (gfx1151) and Strix Halo + Radeon AI PRO R9700 (gfx1201).
set -e
ED=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$ED/../.." && pwd)
SRC=$ED/engine
OUT=$(mkdir -p "${1:-$ROOT/engine/build}" && cd "${1:-$ROOT/engine/build}" && pwd)
B=$OUT/mistral5-nano-build
TGT="gfx1151;gfx1201"
mkdir -p "$B"
docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$ROOT:$ROOT" -v "$B:$B" "${TOBU_IMAGE:-tobu-build:gfx1151}" \
  bash -c "cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm -DGPU_TARGETS='$TGT' -DCMAKE_HIP_ARCHITECTURES='$TGT' -DCMAKE_PROJECT_INCLUDE=$ROOT/engine/cmake/reproducible.cmake >/dev/null && ninja -C $B tobu-mistral5-nano test_cpu_parity > $B/build.log 2>&1" \
  || { tail -30 "$B/build.log"; exit 1; }
cp -f "$B/tobu-mistral5-nano" "$OUT/tobu-mistral5-nano"
echo "built: $OUT/tobu-mistral5-nano (log: $B/build.log)"
