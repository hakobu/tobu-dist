# Settings chosen at install time, stored by install.sh in <checkout>/.tobu.env (one KEY=value per line) and, per
# engine, in <checkout>/.tobu.d/<model id>.env: TOBU_MODELS, TOBU_GGUF, TOBU_MTP, TOBU_DFLASH, TOBU_FNX_MMPROJ,
# TOBU_IMAGE, TOBU_PY, TOBU_EDITION, TOBU_PRESET. Environment wins.
# Sourced by ./tobu, scripts/serve.sh, scripts/run-fnx.sh (and read by bench/tobu_bench.py).
#   tobu_load_env <checkout> [KEY ...]   (no keys: all TOBU_* keys in the file; file: $TOBU_ENV_FILE or .tobu.env)
#   tobu_load_preset <file>              engine preset (engines/<edition>/presets/*.env): TOBU_*/GUFO_* keys, env wins
tobu_load_env() {
  local f=${TOBU_ENV_FILE:-$1/.tobu.env} k v; shift
  [ -f "$f" ] || return 0
  while IFS='=' read -r k v; do
    case "$k" in TOBU_[A-Z_]*) ;; *) continue ;; esac
    if [ $# -gt 0 ]; then case " $* " in *" $k "*) ;; *) continue ;; esac; fi
    [ -n "${!k:-}" ] || export "$k=$v"
  done < "$f"
}
tobu_load_preset() {
  local f=$1 k v
  [ -n "$f" ] && [ -f "$f" ] || return 0
  while IFS='=' read -r k v; do
    case "$k" in TOBU_[A-Z0-9_]*|GUFO_[A-Z0-9_]*) ;; *) continue ;; esac
    [ -n "${!k:-}" ] || export "$k=$v"
  done < "$f"
}
