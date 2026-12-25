#!/usr/bin/env python3
"""Checks of the engine registry (engines/) and scripts/engines.py, without GPU, network or model files.

  python3 -I scripts/test_engines.py      exit 1 if a check fails

The pins of the default engine are compared with the values v0.9.0 had hard-coded in install.sh, so a refactor or a
manifest edit cannot silently change what ./install.sh downloads.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engines as E  # noqa: E402

FAILS = 0
SHA_OK = E.SHA_RE.match


def check(name: str, cond: bool, detail: str = "") -> None:
    global FAILS
    print(("ok      " if cond else "FAILED  ") + name + ("" if cond else f"  {detail}"))
    FAILS += 0 if cond else 1


# v0.9.0 install.sh, verbatim pins
V090_FILES = [
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
    "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf 641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c",
    "mmproj-BF16.gguf db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
]
V090_HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad"
V0101_Q4_BIN = "30fcf77afee87aec0d6e4a79ed9e3d05d2a8d26b9259b9b036a5084b971c43b5"
V0110_NANO_BIN = "cc35cd3892dbc7397d0db4ababf1af4ef739ba1ea91cae9a8e1b529b512df7ac"
V0100_NANO_HF = "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/5b23cecc099385045e5a93341377e3996b42a536"
V0100_NANO_FILES = [
    "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf 52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115",
    "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd",
]


def bash_eval(args: list[str], probe: str) -> str:
    out = subprocess.run([sys.executable, "-I", str(HERE / "engines.py"), "shell", *args], capture_output=True,
                         text=True, check=True).stdout
    return subprocess.run(["bash", "-c", f'eval "$1"; {probe}', "_", out], capture_output=True, text=True,
                          check=True).stdout.strip()


def main() -> int:
    errs = E.validate()
    check("registry and manifests validate", not errs, "; ".join(errs))
    check("default engine is qwen4-35b-a3b (v0.9.0 behaviour)", E.load_registry()["default"] == "qwen4-35b-a3b")
    for alias, want in (("qwen4", "qwen4-35b-a3b"), ("q4-35b", "qwen4-35b-a3b"), ("QWEN38", "qwen38-flash-next"),
                        ("ds41", "deepseek-v4.1-flash-1214"), ("mistral5-nano-gfx1151", "mistral5-nano")):
        check(f"resolve {alias}", E.resolve(alias)[1]["model_id"] == want)
    try:
        E.resolve("nope")
        check("unknown engine rejected", False)
    except E.RegistryError:
        check("unknown engine rejected", True)

    files = bash_eval(["qwen4-35b-a3b", "--with", "dflash,vision"], 'printf "%s\\n" "${ED_FILES[@]}"').splitlines()
    check("qwen4 files + sha256 == v0.9.0 (all options)", files == V090_FILES, str(files))
    files = bash_eval(["qwen4-35b-a3b"], 'printf "%s\\n" "${ED_FILES[@]}"').splitlines()
    check("qwen4 files without --with == v0.9.0 --no-dflash --no-vision", files == V090_FILES[:3], str(files))
    got = bash_eval(["qwen4-35b-a3b"], 'echo "$ED_HF_BASE|$ED_BIN_SHA256|$ED_TAG|$ED_BIN|$ED_SERVER_ENGINE|${ED_ARGS[*]}"')
    check("qwen4 HF base, binary pin, tag, server args == v0.10.1",
          got == f"{V090_HF}|{V0101_Q4_BIN}|v0.10.1|tobu-q4-35b|q4-35b|--arm C", got)
    got = bash_eval(["qwen4-35b-a3b"], 'echo "$ED_PORT $ED_MAX_LEN $ED_SLOTS $ED_LABEL $ED_MODEL_DIR"')
    check("qwen4 serve defaults == v0.9.0 serve.sh", got == "8080 131072 4 tobu=q4-35b Qwen4-35B-A3B-UD-Q4_K_XL", got)
    preset = dict(E.preset_lines(E.ENGINES / "qwen4-35b-a3b-gfx1151/presets/default.env"))
    check("qwen4 default preset has the 20 v0.9.0 engine defaults", len(preset) == 20 and
          preset.get("TOBU_FNX_DFLASH_MODE") == "auto" and preset.get("TOBU_LOOP_BRAKE") == "1", str(preset))

    # Mistral 5 Nano edition checks
    nfiles = bash_eval(["mistral5-nano", "--with", "vision"], 'printf "%s\\n" "${ED_FILES[@]}"').splitlines()
    check("mistral5-nano files + sha256 (with vision)", nfiles == V0100_NANO_FILES, str(nfiles))
    nfiles_novis = bash_eval(["mistral5-nano"], 'printf "%s\\n" "${ED_FILES[@]}"').splitlines()
    check("mistral5-nano files without vision", nfiles_novis == V0100_NANO_FILES[:1], str(nfiles_novis))
    ngot = bash_eval(["mistral5-nano"], 'echo "$ED_HF_BASE|$ED_BIN_SHA256|$ED_TAG|$ED_BIN|$ED_RUNTIME|$ED_SERVER_SCRIPT"')
    check("mistral5-nano HF base, binary pin, tag, runtime",
          ngot == f"{V0100_NANO_HF}|{V0110_NANO_BIN}|v0.11.0|tobu-mistral5-nano|edition-server|engines/mistral5-nano-gfx1151/server/nemo_server.py", ngot)
    r9700 = dict(E.preset_lines(E.ENGINES / "mistral5-nano-gfx1151" / "presets" / "r9700.env"))
    default = dict(E.preset_lines(E.ENGINES / "mistral5-nano-gfx1151" / "presets" / "default.env"))
    check("mistral5-nano: the second GPU is only in the preset r9700",
          r9700.get("TOBU_NEMO_SPLIT_R9700") == "1" and not any("SPLIT" in k for k in default), str(default))
    q4url = bash_eval(["qwen4-35b-a3b"], 'echo "$ED_BIN_PENDING|$ED_BIN_URL|$ED_BIN_SIZE"')
    check("qwen4 binary is final (no placeholder), v0.10.1 URL + size",
          q4url == "0|https://github.com/hakobu/tobu-dist/releases/download/v0.10.1/tobu-q4-35b|104436848", q4url)
    nano_rel = E.resolve("mistral5-nano")[1]["engine"]["release"]
    pending = bash_eval(["mistral5-nano"], 'echo "$ED_BIN_PENDING"')
    if any(E.is_placeholder(nano_rel.get(k)) for k in ("sha256", "size_bytes", "url")):
        check("mistral5-nano binary pin is a placeholder -> ED_BIN_PENDING=1, empty sha", pending == "1", pending)
        rel_errs = E.validate(release=True)
        check("validate --release rejects TODO placeholders", any("placeholder" in e for e in rel_errs), str(rel_errs))
    else:
        check("mistral5-nano binary pin is final", pending == "0" and SHA_OK(nano_rel["sha256"]), str(nano_rel))
        nurl = bash_eval(["mistral5-nano"], 'echo "$ED_BIN_URL|$ED_BIN_SIZE"')
        check("mistral5-nano release URL + size",
              nurl == "https://github.com/hakobu/tobu-dist/releases/download/v0.11.0/tobu-mistral5-nano|5495968", nurl)
        check("validate --release passes", not E.validate(release=True), str(E.validate(release=True)))

    for _, m in E.entries():
        if m["status"] == "coming-soon":
            check(f"{m['model_id']}: coming soon carries no files/release",
                  not m["weights"]["files"] and not m["engine"]["release"])
    ds = E.resolve("ds41")[1]
    check("ds41 declares two boxes over usb4", ds["hardware"]["boxes"] == 2 and ds["hardware"]["link"] == "usb4")

    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.env"
        bad.write_text("TOBU_X=1\nTOBU_Y=$(rm -rf /)\n", encoding="utf-8")
        try:
            E.preset_lines(bad)
            check("preset with shell syntax rejected", False)
        except E.RegistryError:
            check("preset with shell syntax rejected", True)
    print(f"result: {'all ok' if not FAILS else f'{FAILS} failed'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
