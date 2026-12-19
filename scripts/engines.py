#!/usr/bin/env python3
"""Engine registry of tobu-dist (engines/registry.json + engines/<edition>/manifest.json). Standard library only, so
install.sh can call it with the system python3 before any venv exists.

  scripts/engines.py list [--all]                 editions (model id, status, boxes, link, display name)
  scripts/engines.py default                      model id installed when install.sh gets no --engine
  scripts/engines.py resolve <name>               model id for a model id, alias or edition name (exit 1 if unknown)
  scripts/engines.py shell <name> [--with a,b] [--preset P]
                                                  shell assignments (ED_*) for install.sh / serve.sh, values quoted
  scripts/engines.py validate [--release]         check registry and every manifest (exit 1 on errors); with
                                                  --release also fail on TODO placeholders in release pins

A release pin (engine.release.sha256 / size_bytes / url) may hold a placeholder starting with "TODO" while a release is
being prepared: install.sh then refuses to download that binary and asks for --build. `validate --release` must pass
before a tag is published.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ROOT / "engines"
STATUSES = ("available", "source-only", "coming-soon")
ROLES = ("model", "shard", "mtp", "dflash", "mmproj", "other")
LINKS = ("none", "usb4", "ethernet")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
PLACEHOLDER_RE = re.compile(r"^TODO")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]*$")
ENV_LINE_RE = re.compile(r"^(TOBU_[A-Z0-9_]+|GUFO_[A-Z0-9_]+)=([^\s'\"`$\\]*)$")


class RegistryError(Exception):
    pass


def load_registry(root: Path = ENGINES) -> dict:
    return json.loads((root / "registry.json").read_text(encoding="utf-8"))


def load_manifest(edition: str, root: Path = ENGINES) -> dict:
    return json.loads((root / edition / "manifest.json").read_text(encoding="utf-8"))


def entries(root: Path = ENGINES) -> list[tuple[dict, dict]]:
    """(registry entry, manifest) for every edition, in registry order."""
    return [(e, load_manifest(e["edition"], root)) for e in load_registry(root)["editions"]]


def resolve(name: str, root: Path = ENGINES) -> tuple[dict, dict]:
    n = name.strip().lower()
    for e, m in entries(root):
        if n in (m["model_id"], m["edition"], *[a.lower() for a in m.get("aliases", [])]):
            return e, m
    known = ", ".join(m["model_id"] for _, m in entries(root))
    raise RegistryError(f"unknown engine '{name}' (known: {known})")


def read_preset(edition: str, preset: str | None, m: dict, root: Path = ENGINES) -> tuple[str, Path | None]:
    presets = m["serve"].get("presets") or {}
    name = preset or m["serve"].get("default_preset") or "default"
    if name not in presets:
        raise RegistryError(f"{m['model_id']}: unknown preset '{name}' (presets: {', '.join(presets) or 'none'})")
    rel = presets[name]
    return name, (root / edition / rel) if rel else None


def is_placeholder(v) -> bool:
    return isinstance(v, str) and bool(PLACEHOLDER_RE.match(v))


def release_url(rel: dict) -> str:
    url = rel.get("url") or ""
    if url and not is_placeholder(url):
        return url
    if rel.get("repo") and rel.get("tag") and rel.get("asset"):
        return f"https://github.com/{rel['repo']}/releases/download/{rel['tag']}/{rel['asset']}"
    return ""


def preset_lines(path: Path) -> list[tuple[str, str]]:
    out = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        mm = ENV_LINE_RE.match(line)
        if not mm:
            raise RegistryError(f"{path}:{i}: expected TOBU_*/GUFO_* KEY=value without quotes or spaces")
        out.append((mm.group(1), mm.group(2)))
    return out


def shell(name: str, with_opt: set[str], preset: str | None, root: Path = ENGINES) -> str:
    e, m = resolve(name, root)
    ed, w, s, hw, eng = m["edition"], m["weights"], m["serve"], m["hardware"], m["engine"]
    rel = eng.get("release") or {}
    files = [f for f in w["files"] if not f.get("optional") or f["optional"] in with_opt]
    by_role = {}
    for f in w["files"]:
        by_role.setdefault(f["role"], Path(f["path"]).name)
    hf_base = (f"https://huggingface.co/{w['hf_repo']}/resolve/{w['revision']}" if w.get("hf_repo") else "")
    pname, ppath = read_preset(ed, preset, m, root)
    v = {
        "ED_MODEL_ID": m["model_id"], "ED_EDITION": ed, "ED_STATUS": m["status"], "ED_NAME": m["display_name"],
        "ED_DIR": str(root / ed),
        "ED_BOXES": str(hw["boxes"]), "ED_LINK": hw["link"],
        "ED_MIN_MEM_GIB": str(hw.get("min_memory_gib") or 0), "ED_DISK_GIB": str(hw.get("disk_gib") or 0),
        "ED_RUNTIME": eng["runtime"], "ED_BIN": eng.get("binary") or "",
        "ED_BUILD": eng.get("build") or "",
        "ED_REPO": rel.get("repo", ""), "ED_TAG": rel.get("tag", ""), "ED_ASSET": rel.get("asset", ""),
        "ED_BIN_SHA256": "" if is_placeholder(rel.get("sha256")) else rel.get("sha256", ""),
        "ED_BIN_PENDING": "1" if any(is_placeholder(rel.get(k)) for k in ("sha256", "size_bytes", "url")) else "0",
        "ED_BIN_URL": release_url(rel),
        "ED_BIN_SIZE": "" if is_placeholder(rel.get("size_bytes")) else str(rel.get("size_bytes") or ""),
        "ED_HF_REPO": w.get("hf_repo") or "", "ED_HF_BASE": hf_base,
        "ED_LICENSE": m["license"]["weights"], "ED_LICENSE_URL": m["license"].get("weights_url") or "",
        "ED_MODEL_DIR": w["model_dir"],
        "ED_GGUF": by_role.get("model", ""), "ED_MTP": by_role.get("mtp", ""),
        "ED_DFLASH": by_role.get("dflash", ""), "ED_MMPROJ": by_role.get("mmproj", ""),
        "ED_SERVER_ENGINE": s.get("server_engine") or "",
        "ED_SERVER_SCRIPT": s.get("server_script") or "",
        "ED_PORT": str(s["port"]),
        "ED_INTERNAL_PORT": str(s["internal_port"]), "ED_LABEL": s["docker_label"],
        "ED_MAX_LEN": str(s["max_len"]), "ED_SLOTS": str(s["slots"]),
        "ED_PRESET": pname, "ED_PRESET_FILE": str(ppath) if ppath else "",
        "ED_OPTIONAL": " ".join(sorted({f["optional"] for f in w["files"] if f.get("optional")})),
    }
    out = [f"{k}={shlex.quote(val)}" for k, val in v.items()]
    out.append("ED_FILES=(" + " ".join(shlex.quote(f"{f['path']} {f['sha256']}") for f in files) + ")")
    out.append("ED_ARGS=(" + " ".join(shlex.quote(a) for a in s.get("args", [])) + ")")
    return "\n".join(out)


def validate(root: Path = ENGINES, release: bool = False) -> list[str]:
    errs: list[str] = []
    try:
        reg = load_registry(root)
    except (OSError, ValueError) as ex:
        return [f"registry.json: {ex}"]
    if reg.get("schema") != "tobu-registry/1":
        errs.append("registry.json: schema must be tobu-registry/1")
    seen: set[str] = set()
    ids = []
    for e in reg.get("editions", []):
        ed = e.get("edition", "?")
        try:
            m = load_manifest(ed, root)
        except (OSError, ValueError) as ex:
            errs.append(f"{ed}: {ex}")
            continue
        p = f"{ed}/manifest.json"
        ids.append(m.get("model_id"))
        if m.get("schema") != "tobu-engine/1":
            errs.append(f"{p}: schema must be tobu-engine/1")
        if m.get("edition") != ed:
            errs.append(f"{p}: edition {m.get('edition')!r} != directory {ed!r}")
        if m.get("model_id") != e.get("model_id"):
            errs.append(f"{p}: model_id differs from registry.json")
        if m.get("status") != e.get("status") or m.get("status") not in STATUSES:
            errs.append(f"{p}: status must be one of {STATUSES} and match registry.json")
        for n in (m.get("model_id", ""), *m.get("aliases", [])):
            if not ID_RE.match(n or ""):
                errs.append(f"{p}: bad id/alias {n!r}")
            if n in seen:
                errs.append(f"{p}: id/alias {n!r} used twice")
            seen.add(n)
        hw, w, s, eng = m.get("hardware", {}), m.get("weights", {}), m.get("serve", {}), m.get("engine", {})
        if hw.get("gpu_arch") != "gfx1151":
            errs.append(f"{p}: hardware.gpu_arch must be gfx1151")
        if not isinstance(hw.get("boxes"), int) or hw["boxes"] < 1:
            errs.append(f"{p}: hardware.boxes must be an integer >= 1")
        if hw.get("link") not in LINKS or (hw.get("boxes", 1) > 1) == (hw.get("link") == "none"):
            errs.append(f"{p}: hardware.link must be one of {LINKS} (none exactly when boxes == 1)")
        for k in ("port", "internal_port", "max_len", "slots"):
            if not isinstance(s.get(k), int):
                errs.append(f"{p}: serve.{k} must be an integer")
        if s.get("default_preset") not in (s.get("presets") or {}):
            errs.append(f"{p}: serve.default_preset not in serve.presets")
        api = m.get("api", {})
        if not api.get("openai"):
            errs.append(f"{p}: api.openai must be true (common contract)")
        if not (api.get("anthropic") or api.get("anthropic_via_router")):
            errs.append(f"{p}: api.anthropic or api.anthropic_via_router must be true (common contract)")
        if m.get("status") == "coming-soon":
            if w.get("files") or eng.get("release"):
                errs.append(f"{p}: coming-soon editions carry no files and no release")
            continue
        # installable editions
        if hw.get("boxes") != 1:
            errs.append(f"{p}: install.sh handles single-box editions only")
        rt = eng.get("runtime")
        if rt == "tobu-server":
            if not s.get("server_engine"):
                errs.append(f"{p}: tobu-server edition needs serve.server_engine")
        elif rt == "edition-server":
            scr = s.get("server_script") or ""
            if not scr or not (ROOT / scr).is_file():
                errs.append(f"{p}: edition-server needs existing serve.server_script ({scr!r})")
        else:
            errs.append(f"{p}: installable editions need engine.runtime tobu-server or edition-server")
        rel = eng.get("release")
        if m.get("status") == "available":
            sha_v = (rel or {}).get("sha256", "")
            if not rel or not (SHA_RE.match(sha_v) or is_placeholder(sha_v)):
                errs.append(f"{p}: available editions need engine.release with sha256 (or a TODO placeholder)")
            size_v = (rel or {}).get("size_bytes")
            if size_v is not None and not (isinstance(size_v, int) and size_v > 0) and not is_placeholder(size_v):
                errs.append(f"{p}: engine.release.size_bytes must be a positive integer")
            url_v = (rel or {}).get("url")
            if url_v and not is_placeholder(url_v) and not url_v.startswith("https://"):
                errs.append(f"{p}: engine.release.url must be https")
            if release:
                for k in ("sha256", "size_bytes", "url"):
                    if is_placeholder((rel or {}).get(k)):
                        errs.append(f"{p}: engine.release.{k} is still a placeholder ({(rel or {}).get(k)!r})")
        if not w.get("hf_repo") or not re.match(r"^[0-9a-f]{40}$", w.get("revision") or ""):
            errs.append(f"{p}: weights need hf_repo and a pinned 40-hex revision")
        roles = [f.get("role") for f in w.get("files", [])]
        if roles.count("model") != 1:
            errs.append(f"{p}: exactly one file with role model")
        for f in w.get("files", []):
            if f.get("role") not in ROLES or not SHA_RE.match(f.get("sha256", "")) or ".." in f.get("path", ".."):
                errs.append(f"{p}: bad file entry {f.get('path')!r}")
        for pn, rel_p in (s.get("presets") or {}).items():
            if not rel_p:
                errs.append(f"{p}: preset {pn} has no file")
                continue
            try:
                preset_lines(root / ed / rel_p)
            except (OSError, RegistryError) as ex:
                errs.append(f"{p}: preset {pn}: {ex}")
    if reg.get("default") not in ids:
        errs.append("registry.json: default is not a model_id of an edition")
    else:
        d = next(m for _, m in entries(root) if m["model_id"] == reg["default"])
        if d["status"] != "available":
            errs.append("registry.json: default edition must be available")
    ports = [load_manifest(e["edition"], root)["serve"].get("internal_port") for e in reg.get("editions", [])
             if (root / e["edition"] / "manifest.json").exists()]
    if len(ports) != len(set(ports)):
        errs.append("internal_port values must be unique")
    return errs


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "list":
            show_all = "--all" in rest
            default = load_registry()["default"]
            for _, m in entries():
                if m["status"] == "coming-soon" and not show_all:
                    continue
                hw = m["hardware"]
                box = f"{hw['boxes']} box" + ("es" if hw["boxes"] > 1 else "") + ("" if hw["link"] == "none" else f" ({hw['link']})")
                mark = "*" if m["model_id"] == default else " "
                print(f"{mark} {m['model_id']:<26} {m['status']:<12} {box:<16} {m['display_name']}")
            return 0
        if cmd == "default":
            print(load_registry()["default"])
            return 0
        if cmd == "resolve" and len(rest) == 1:
            print(resolve(rest[0])[1]["model_id"])
            return 0
        if cmd == "shell" and rest:
            with_opt: set[str] = set()
            preset = None
            it = iter(rest[1:])
            for a in it:
                if a == "--with":
                    with_opt |= {x for x in next(it, "").split(",") if x}
                elif a == "--preset":
                    preset = next(it, "") or None
                else:
                    raise RegistryError(f"shell: unknown argument {a}")
            print(shell(rest[0], with_opt, preset))
            return 0
        if cmd == "validate":
            errs = validate(release="--release" in rest)
            for e in errs:
                print("error:", e, file=sys.stderr)
            if not errs:
                print(f"ok: {len(load_registry()['editions'])} editions")
            return 1 if errs else 0
    except RegistryError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
