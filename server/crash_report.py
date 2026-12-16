"""Absturzbericht (TOB-75): hält bei jedem Ende der Engine (tobu-fnx) und beim Server-Exit den Grund fest.

Ein Bericht ist eine JSON-Datei <Ordner>/<UTC-Zeit>-<engine|server>.json (Ordner: TOBU_CRASH_DIR, sonst
$TOBU_RUN bzw. ~/llm/results + /crash; 0700, Dateien 0600, die jüngsten TOBU_CRASH_KEEP = 50 bleiben; TOBU_CRASH_DIR=off
schaltet ab) plus eine Zeile im Server-Log. Nur Zahlen, Namen und Engine-Meldungen – keine Prompt-Inhalte, keine
Schlüssel: Engine-Zeilen werden bereinigt (clean_line, Folgezeilen mehrzeiliger Texte: LineCleaner), von Prozessen nur
Name/PID/Größe, von Anfragen nur Zählwerte.

Ablauf: EngineLog liest stderr der Engine mit (weiter ins Server-Log, die letzten 200 Zeilen im Speicher). Beim ersten
Zeichen des Endes (EOF auf der Leitung, BrokenPipe oder waitpid) friert Reporter.freeze() Anfragen und Speicher ein –
die Anfragen-Threads räumen ihre Einträge gleich danach weg. write_engine() schreibt sofort; was dauern kann (Kernel-Zeilen,
docker-Ereignisse, Speicherabzug), trägt ein abgekoppelter Prozess nach (`crash_report.py --nachtrag <Bericht>`), damit der
Server ohne Verzug mit Exit 70 endet.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

UNREADABLE = "nicht lesbar"
LINES = 200
MAX_LINE = 8192                             # längere Engine-Zeilen stehen nur als Länge + Hash im Bericht
PENDING = "wird nachgetragen"
SAMPLES, SAMPLE_S = 60, 2.0                 # Speicherverlauf: 2 min
KERNEL_S = 120
ENGINE_NAMES = ("tobu-fnx", "tobu-q4-35b")
KERNEL_RE = re.compile(r"\boom|out of memory|killed process|amdgpu|gpu reset|page fault|\bhip|segfault|traps:|tobu-(?:fnx|q4-35b)", re.I)
EXIT_ENGINE_FATAL = 71                      # tobu-fnx: HIP-/Allokationsfehler, siehe engine/tobu/crash.hpp
CORE_SIGNALS = {3, 4, 5, 6, 7, 8, 11, 24, 25, 31}

_SECRET = re.compile(r"(?i)(bearer\s+\S+|\b(?:sk|hf|gh[a-z]|hkin|hkic|xox[a-z])[-_][A-Za-z0-9_\-]{8,}"
                     r"|(?:password|passwd|secret|token|api[_-]?key)\s*[=:]\s*\S+)")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|`[^`]*`|„[^“]*“")
# Fehlertext ohne Anführung (err=…, error: …=): kann Anfrage-Text enthalten; nur Zahlen und HIP-Namen bleiben
_ERR = re.compile(r"(?i)\b(err(?:or)?(?:_?(?:msg|text))?|msg|message|text|prompt|fehler)\s*=\s*"
                  r"(?!(?:-?\d+|0x[0-9a-f]+|hip\w+)(?:[,;)\]]|\s*$))(.+)$")
_OPEN_QUOTE = re.compile(r"[\"`„].*$")      # Anführung ohne Ende (abgeschnitten/mehrzeilig)
# Meldungen, deren Text aus der Anfrage stammen kann (Schema, Werkzeuge, Grammatik)
_REQUEST_TEXT = re.compile(r"^(tobu-fnx: (?:CONFIG|PEEK|EVAL -?\d+|IMAGE|VPROMPT)):.*$")

# TOB-76: „tobu-fnx: <Befehl>: <Text>“ – der Text kann Anfrage-Inhalt tragen; nur Zahlen und HIP-Fehlernamen bleiben.
_CMD_TEXT = re.compile(r"(tobu-fnx: (?:FATAL: (?:Befehl|unbehandelte Ausnahme)[^:]*|[^:]*):)\s*(\S.*)", re.S)
_KEEP = re.compile(r"(?<!\w)(?:0x[0-9a-fA-F]+|-?[0-9]+(?:\.[0-9]+)?|hipError[A-Z][A-Za-z]{1,40})(?!\w)")
# Feste Meldungen aus crash.hpp (HIP-Aufruf mit Größe, Signal) und vom Start (vor jeder Anfrage): bleiben lesbar
_HIP_NOTE = (r"hip\w{1,40} über [0-9]+ Bytes \([0-9.]+ MiB\): [A-Za-z ,'-]{1,60} \(-?[0-9]+\), "
             r"GPU frei (?:\? )?[0-9]+ von [0-9]+ MiB")
_FIXED = re.compile(rf"tobu-fnx: (?:HIP-Fehler [0-9]+: {_HIP_NOTE}; Befehl -?[0-9]+, Slot -?[0-9]+"
                    rf"|FATAL: letzter HIP-Fehler: {_HIP_NOTE}"
                    r"|FATAL: hip\w{1,40} fehlt in der HIP-Bibliothek"
                    r"|FATAL: Signal [0-9]+, Adresse 0x[0-9a-f]+ \((?:von außen/raise|Fehlzugriff)\)"
                    r"(?:, Befehl [0-9]+, Slot -?[0-9]+, Worte -?[0-9]+)?"
                    r"|(?:Modell nicht geladen|Session nicht angelegt|Schriften-Sperre cjk|--session-contexts): .*)", re.S)
_HIP_TAIL = re.compile(rf"; HIP: {_HIP_NOTE}$")

# TOB-77: Hashes ausgelassener Texte mit Salz je Prozess (kurze Texte wären sonst erratbar). Gleicher Text ergibt
# innerhalb eines Berichts denselben Hash, über Prozesse hinweg nicht vergleichbar.
_SALT = os.urandom(16)


def _hasher():
    return hmac.new(_SALT, digestmod=hashlib.sha256)


def _digest(text: str) -> str:
    h = _hasher()
    h.update(text.encode("utf-8", "replace"))
    return h.hexdigest()[:16]

# TOB-77: Zeilen, die nach einer Meldung mit freiem Text eine neue Meldung beginnen (sonst Folgezeile des Texts)
_START = re.compile(r"tobu-(?:fnx|llama): |Memory access fault by GPU|terminate called |HIP error|hip[A-Z]\w{1,40}"
                    r"|:[0-9]+:[\w.]+:[0-9]+ *:|GPU Hang|GGML_ASSERT|Segmentation fault|Aborted|Bus error|"
                    r"Fatal (?:glibc|Python) error|free\(\)|double free|malloc\(\)|corrupted ")

# Startzeilen, die eine Folge beenden dürfen: nur vollständig bekannte Formen (Text darin ist fest, Zahlen bleiben).
# Alles andere mit _START-Kopf (z. B. „Aborted <Text>“) kann Prompttext sein und bleibt Teil der Folge (TOB-77 Review).
_RUNTIME = re.compile(
    r"Memory access fault by GPU node-[0-9]+ \(Agent handle: 0x[0-9a-fA-F]+\) on address (?:0x[0-9a-fA-F]+|\(nil\))\."
    r" Reason: [A-Z][a-z]{1,15}(?: [a-z]{1,15}){0,4}\.?"
    r"|(?:Segmentation fault|Aborted|Bus error)(?: \(core dumped\))?"
    r"|terminate called (?:after throwing an instance of '(?:std::)?[a-z_]{1,40}'|recursively|without an active exception)"
    r"|double free or corruption \((?:out|top|fasttop|!prev)\)"
    r"|free\(\): (?:invalid (?:pointer|size|next size \((?:fast|normal)\))|double free detected in tcache 2)"
    r"|malloc\(\): (?:corrupted top size|unaligned tcache chunk detected|memory corruption(?: \(fast\))?)"
    r"|corrupted (?:size vs\. prev_size(?: in fastbins)?|double-linked list(?: \(not small\))?)")
# Neue Meldung mit freiem Text, deren Kopf ganz fest ist (der Text dahinter wird ohnehin ausgelassen)
_SAFE_HEAD = re.compile(r"tobu-fnx: (?:FATAL: Befehl -?[0-9]+ \(Slot -?[0-9]+, -?[0-9]+ Worte\) gescheitert"
                        r"|FATAL: unbehandelte Ausnahme in Befehl -?[0-9]+ \(Slot -?[0-9]+\)"
                        r"|CONFIG|PEEK|EVAL -?[0-9]+|IMAGE|VPROMPT):")
_CONST_START = ("tobu-fnx: ", "tobu-llama: ", "Memory access fault by GPU", "terminate called ", "HIP error", "GPU Hang",
                "GGML_ASSERT", "Segmentation fault", "Aborted", "Bus error", "Fatal glibc error", "Fatal Python error",
                "free()", "double free", "malloc()", "corrupted ")


def _redact(text: str) -> str:
    """Freier Text: nur Länge + Hash, Zahlen und HIP-Fehlernamen bleiben (wie TOB-76)."""
    if not _KEEP.sub("", text).strip(" ,;()[]=:."):
        return text
    return " ".join([f"[Text ausgelassen, {len(text)} Zeichen, Hash {_digest(text)}]", *_KEEP.findall(text)])


def _clean_command(line: str) -> str:
    m = None if _FIXED.fullmatch(line) else _CMD_TEXT.fullmatch(line)
    if m is None:
        return line
    head, text = m.groups()
    hip = _HIP_TAIL.search(text) if head.startswith("tobu-fnx: FATAL: Befehl") else None
    if hip:
        text = text[:hip.start()]
    text = _redact(text)                         # mehr als Zahlen, HIP-Namen und Satzzeichen: Länge + Hash
    return f"{head} {text}{hip.group(0) if hip else ''}"


def clean_line(line: str, limit: int = 400) -> str:
    """Engine-Zeile für den Bericht: ohne zitierten Text, Anfrage-Text und Schlüssel, höchstens `limit` Zeichen."""
    line = line.rstrip("\r\n")
    m = _REQUEST_TEXT.match(line)
    if m:
        return f"{m.group(1)}: [Text ausgelassen, {len(line)} Zeichen]"
    line = _clean_command(line)
    line = _ERR.sub(lambda m: f"{m.group(1)}=[Text ausgelassen, {len(m.group(2))} Zeichen]", line)
    line = _QUOTED.sub(lambda m: f"[{len(m.group(0)) - 2} Zeichen]", line)
    line = _OPEN_QUOTE.sub("[abgeschnitten]", line)
    return _SECRET.sub("[Schlüssel]", line)[:limit]


def _free_text(line: str) -> bool:
    """Meldung mit freiem Text (Anfrage-Inhalt möglich): ihre Folgezeilen gehören zum Text."""
    line = line.rstrip("\r\n")
    return bool(_REQUEST_TEXT.match(line) or (not _FIXED.fullmatch(line) and _CMD_TEXT.fullmatch(line)))


class LineCleaner:
    """clean_line mit Gedächtnis (TOB-77): mehrzeilige Fehlertexte der Engine. Nach einer Meldung mit freiem Text
    (tobu-fnx: <Befehl>: <Text>, CONFIG/PEEK/…) gilt jede weitere Zeile als Teil des Texts und steht nur als Länge + Hash
    im Bericht, bis eine bekannte Startzeile (tobu-fnx:, Signal-/HIP-Meldung der Laufzeit) folgt. Ein HIP-Anhang
    („; HIP: …“ aus crash.hpp) am Ende der Folgezeile bleibt lesbar."""

    def __init__(self):
        self.cont = False

    def __call__(self, line: str) -> str:
        line = line.rstrip("\r\n")
        if self.cont and _START.match(line):
            if _FIXED.fullmatch(line) or _RUNTIME.fullmatch(line):
                self.cont = False             # vollständig bekannte Meldung: lesbar, Folge zu Ende
                return clean_line(line)
            if _SAFE_HEAD.match(line):
                return clean_line(line)       # neue Meldung mit freiem Text; ihre Folgezeilen bleiben ausgelassen
            # Kopf passt, Rest unbekannt (z. B. „Aborted <Prompttext>“): Teil der Folge, nur fester Kopf lesbar
            head = next((p for p in _CONST_START if line.startswith(p)), "")
            rest = line[len(head):]
            return (head.rstrip() + (" " if head and rest else "") + _redact(rest.lstrip()))[:400]
        if self.cont:
            hip = _HIP_TAIL.search(line)
            text = line[:hip.start()] if hip else line
            if hip:
                self.cont = False
            return (f"[Folgezeile ausgelassen, {len(text)} Zeichen, Hash {_digest(text)}]"
                    + (hip.group(0) if hip else ""))[:400]
        self.cont = _free_text(line)
        return clean_line(line)

    def skip(self, n: int, h) -> str:
        """Überlange Zeile (nur Länge + Hash); ändert den Zustand nicht."""
        return f"[überlange Zeile: {n} Bytes, Hash {h.hexdigest()[:16]}]"


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def signal_name(n: int) -> str:
    try:
        return f"Signal {n} ({signal.Signals(n).name})"
    except ValueError:
        return f"Signal {n}"


def exit_info(rc: int | None) -> dict:
    """waitpid-Ergebnis (Popen.returncode) -> Exit-Code/Signal. Negativ: der Kindprozess starb selbst am Signal;
    128 + n: das Programm im Container (docker run / init melden das Signal so)."""
    if rc is None:
        return {"returncode": None, "exit_code": None, "signal": None, "grund": "Status unbekannt (noch nicht beendet)"}
    sig = -rc if rc < 0 else rc - 128 if 128 < rc < 128 + 65 else None
    if sig is not None:
        why = signal_name(sig)
        if sig == 9:
            why += " – von außen beendet (OOM-Killer, docker kill oder kill -9)"
    elif rc == EXIT_ENGINE_FATAL:
        why = f"Exit {rc} (HIP-/Allokationsfehler, siehe Engine-Zeilen)"
    elif rc == 125:
        why = "Exit 125 (docker run selbst gescheitert)"
    else:
        why = f"Exit {rc}"
    return {"returncode": rc, "exit_code": rc if sig is None else None, "signal": sig, "grund": why}


# ---------------------------------------------------------------------------------------------- Speicher und Prozesse
def _read(path) -> str | None:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return None


def meminfo(proc: str = "/proc") -> dict | str:
    t = _read(f"{proc}/meminfo")
    if t is None:
        return UNREADABLE
    want = {"MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "AnonPages", "Shmem", "Committed_AS",
            "HugePages_Total"}
    out = {}
    for ln in t.splitlines():
        k, _, v = ln.partition(":")
        if k in want and v.split():
            out[k + ("_kb" if "kB" in v else "")] = int(v.split()[0])
    if "SwapTotal_kb" in out and "SwapFree_kb" in out:
        out["SwapUsed_kb"] = out["SwapTotal_kb"] - out["SwapFree_kb"]
    return out


def gpu_mem(root: str = "/sys/class/drm") -> list | str:
    """amdgpu: VRAM/GTT belegt und gesamt je Karte (Bytes)."""
    out = []
    for used in sorted(glob.glob(f"{root}/card*/device/mem_info_vram_used")):
        dev = Path(used).parent
        c: dict = {"karte": dev.parent.name}
        for k in ("vram_used", "vram_total", "gtt_used", "gtt_total"):
            v = (_read(dev / f"mem_info_{k}") or "").strip()
            c[k] = int(v) if v.isdigit() else UNREADABLE
        v = (_read(dev / "gpu_busy_percent") or "").strip()
        c["gpu_busy_percent"] = int(v) if v.isdigit() else UNREADABLE
        out.append(c)
    return out or UNREADABLE


def _status(pid, proc: str = "/proc") -> dict | None:
    t = _read(f"{proc}/{pid}/status")
    if t is None:
        return None
    d = dict(ln.split(":", 1) for ln in t.splitlines() if ":" in ln)

    def kb(k):
        v = d.get(k, "0").split()
        return int(v[0]) if v and v[0].isdigit() else 0
    return {"pid": int(pid), "name": d.get("Name", "?").strip(), "rss_kb": kb("VmRSS"), "swap_kb": kb("VmSwap")}


def processes(proc: str = "/proc", top: int = 10) -> list | str:
    """Größte Prozesse nach RSS und alle qemu-Prozesse (nur Name/PID/Größe, keine Befehlszeilen)."""
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return UNREADABLE
    ps = sorted(filter(None, (_status(p, proc) for p in pids)), key=lambda x: -x["rss_kb"])
    return [p for i, p in enumerate(ps) if p["rss_kb"] and (i < top or p["name"].startswith(("qemu", "kvm")))]


def engine_pid(pid: int, args: list[str], proc: str = "/proc") -> int | None:
    """PID des Rechenkerns. Der Popen-Prozess ist im Betrieb der docker-Client; der Kern selbst ist der Prozess namens
    tobu-fnx mit denselben Argumenten (hinter containerd, kein Kind des Servers)."""
    tail = args[args.index("--model"):] if "--model" in args else None
    if tail:
        try:
            pids = [int(p) for p in os.listdir(proc) if p.isdigit()]
        except OSError:
            pids = []
        for p in sorted(pids, reverse=True):
            if (_read(f"{proc}/{p}/comm") or "").strip() not in ENGINE_NAMES:
                continue
            c = (_read(f"{proc}/{p}/cmdline") or "").split("\0")[:-1]
            if "--model" in c and c[c.index("--model"):] == tail:
                return p
        if "docker" in args[0] or args[0].endswith(("run-fnx.sh", "run-q4-35b.sh")):
            return None                          # nur der Client ist da: seine RSS sagt nichts
    return pid


# ------------------------------------------------------------------------------------- Kernel, Container, Speicherabzug
def _cmd(argv: list[str], timeout: float = 6.0) -> tuple[int, str, str]:
    try:
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                           timeout=timeout, env={**os.environ, "LC_ALL": "C"})
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", type(e).__name__


def kernel_lines(t_end: float, run=_cmd, uptime: float | None = None) -> dict:
    """Kernel-Meldungen der letzten 2 min vor dem Ende, gefiltert. Nicht lesbar wird gemeldet, nie still weggelassen."""
    why = []
    rc, out, err = run(["journalctl", "-k", "--no-pager", "-q", "-o", "short-iso", "--since", f"@{int(t_end) - KERNEL_S}"])
    lines = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith("--")]
    if rc == 0 and lines:                        # leer: ohne Rechte liefert journalctl -q ebenfalls nichts -> dmesg fragen
        return {"quelle": "journalctl -k", "zeilen": [clean_line(x) for x in lines if KERNEL_RE.search(x)][-100:]}
    if rc != 0:
        why.append(f"journalctl: {' '.join(err.split())[:120] or 'Exit ' + str(rc)}")
    else:
        why.append("journalctl: keine Kernel-Zeilen (evtl. fehlt die Gruppe adm/systemd-journal)")
    rc, out, err = run(["dmesg"])
    if rc == 0:
        if uptime is None:
            uptime = float((_read("/proc/uptime") or "0").split()[0])
        boot, hits = time.time() - uptime, []
        for ln in out.splitlines():
            m = re.match(r"(?:<\d+>)?\[\s*(\d+\.\d+)", ln)
            if m and boot + float(m.group(1)) >= t_end - KERNEL_S and KERNEL_RE.search(ln):
                hits.append(clean_line(ln))
        return {"quelle": "dmesg", "zeilen": hits[-100:]}
    why.append(f"dmesg: {' '.join(err.split())[:120] or 'Exit ' + str(rc)}")
    return {"quelle": UNREADABLE, "grund": "; ".join(why), "zeilen": UNREADABLE}


def container_events(t_start: float, t_end: float, run=_cmd) -> list | str:
    """docker-Ereignisse der Engine-Container um das Ende (die/oom): --rm löscht den Container samt OOMKilled-Status."""
    lbl = os.environ.get("TOBU_Q4_DOCKER_LABEL") or os.environ.get("TOBU_FNX_DOCKER_LABEL") or "tobu"
    rc, out, err = run(["docker", "events", "--since", str(int(max(t_start, t_end - KERNEL_S))), "--until",
                        str(int(time.time()) + 1), "--filter", f"label={lbl}", "--filter", "event=die", "--filter", "event=oom",
                        "--filter", "event=kill", "--format", "{{json .}}"])
    if rc != 0:
        return f"{UNREADABLE}: {' '.join(err.split())[:120] or 'Exit ' + str(rc)}"
    ev = []
    for ln in out.splitlines():
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        at = (d.get("Actor") or {}).get("Attributes") or {}
        ev.append({"t": d.get("time"), "ereignis": d.get("Action") or d.get("status"),
                   **{k: at[k] for k in ("exitCode", "signal", "name") if k in at}})
    return ev[-20:]


def find_core(t_start: float, t_end: float, pid: int | None, wait_s: float, name: str = "tobu-fnx",
              folder: str = "/var/lib/systemd/coredump", limit: int | None = None) -> dict:
    """Abzug von systemd-coredump (core.<Name>.<uid>.<boot>.<pid>.<zeit>…); geschrieben wird er nebenher, daher warten."""
    limit = env_int("TOBU_FNX_CORE_MB", 0) if limit is None else limit
    d: dict = {"grenze_mb": limit, "ordner": folder, "pfad": None}
    if limit <= 0:
        d["hinweis"] = "aus (TOBU_FNX_CORE_MB=0)"
        return d
    end = time.time() + wait_s
    while True:
        for f in sorted(glob.glob(f"{folder}/core.{name}.*"), reverse=True):
            try:
                mt = os.stat(f).st_mtime
                if mt >= t_end - 30 and (pid is None or f".{pid}." in os.path.basename(f)):
                    return {**d, "pfad": f, "bytes": os.stat(f).st_size}
            except OSError:
                continue
        if time.time() >= end:
            break
        time.sleep(0.5)
    d["hinweis"] = "kein Abzug gefunden (systemd-coredump nicht eingerichtet, noch nicht fertig oder Ende ohne Abzug); " \
                   "coredumpctl list tobu-fnx"
    return d


class EngineLog:
    """stderr der Engine: jede Zeile weiter nach stderr des Servers (= Server-Log wie bisher), die letzten Zeilen bleiben."""

    def __init__(self, pipe, out_fd: int = 2):
        self.lines: collections.deque[str] = collections.deque(maxlen=LINES)
        self.total = self.errors = 0
        self._pipe, self._fd = pipe, out_fd
        self._clean = LineCleaner()
        self.t = threading.Thread(target=self._loop, name="tobu-engine-log", daemon=True)
        self.t.start()

    def _loop(self):
        buf, size, sha = b"", 0, None            # laufende Zeile: Anfang (höchstens MAX_LINE), Länge, Hash wenn überlang
        while True:
            try:
                b = self._pipe.readline(MAX_LINE)
            except Exception:  # noqa: BLE001 – Lesen gestört: nicht sterben, sonst läuft die Leitung voll und die Engine hängt
                self.errors += 1
                self._drain()
                return
            try:
                self._forward(b)
                size += len(b)
                if sha is None and size > MAX_LINE:
                    sha = _hasher()
                    sha.update(buf)
                if sha is not None:
                    sha.update(b)
                    buf = b""
                else:
                    buf += b
                if size and (not b or b.endswith(b"\n")):
                    done, n, h, buf, size, sha = buf, size, sha, b"", 0, None
                    self.total += 1
                    self.lines.append(self._clean.skip(n, h) if h is not None
                                      else self._clean(done.decode("utf-8", "replace")))
            except Exception:  # noqa: BLE001 – diese Zeile verwerfen, weiterlesen; nie ein Rest als eigene Zeile
                self.errors += 1
                if b.endswith(b"\n"):
                    buf, size, sha = b"", 0, None
            if not b:
                return

    def _forward(self, b: bytes):
        try:
            os.write(self._fd, b)
        except OSError:                          # Log weg/voll: weiterlesen, sonst bliebe die Engine beim Schreiben stehen
            pass

    def _drain(self):
        try:
            fd = self._pipe.fileno()
            while os.read(fd, 65536):
                pass
        except Exception:  # noqa: BLE001 – Leitung geschlossen
            return

    def tail(self, wait_s: float = 1.0) -> list[str]:
        self.t.join(wait_s)                      # nach dem Ende: Rest der Leitung noch lesen
        return list(self.lines)


# ------------------------------------------------------------------------------------------------------------- Bericht
def crash_dir() -> Path | None:
    d = os.environ.get("TOBU_CRASH_DIR", "")
    if d.lower() == "off":
        return None
    return Path(d).expanduser() if d else Path(os.environ.get("TOBU_RUN") or "~/llm/results").expanduser() / "crash"


def write_json(path: Path, r: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.touch(mode=0o600)
    tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def supplement(path: Path) -> None:
    """Nachtrag im abgekoppelten Prozess: Kernel-Zeilen, docker-Ereignisse, Speicherabzug. Nach jedem Schritt geschrieben."""
    r = json.loads(path.read_text(encoding="utf-8"))
    n = r["nachtrag"]
    r["kernel"] = kernel_lines(n["t"])
    write_json(path, r)
    if r.get("container") == PENDING:
        ev = r["container"] = container_events(n["t0"], n["t"])
        if isinstance(ev, list) and any(e.get("ereignis") == "oom" for e in ev):
            r["kurzgrund"] += ", docker meldet OOM"
        write_json(path, r)
    if r.get("coredump") == PENDING:
        r["coredump"] = find_core(n["t0"], n["t"], n["pid"], 10.0 if n["signal"] in CORE_SIGNALS else 0.0, limit=n["core_mb"])
    n["offen"] = False
    write_json(path, r)


def spawn_supplement(path: Path | None) -> None:
    """Nachtrag starten, ohne auf ihn zu warten. Unter systemd als eigene Einheit: die cgroup des Dienstes wird beim Ende des
    Servers geleert, auch eine eigene Sitzung überlebt das nicht."""
    if path is None:
        return
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "--nachtrag", str(path)]
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        sd = shutil.which("systemd-run") if os.environ.get("INVOCATION_ID") else None
        if sd:
            try:                                  # kehrt nach dem Start der Einheit zurück
                if subprocess.run([sd, "--user", "--quiet", "--collect", "--property=RuntimeMaxSec=60", *cmd], timeout=2,
                                  **quiet).returncode == 0:
                    return
            except subprocess.TimeoutExpired:
                pass
        subprocess.Popen(cmd, start_new_session=True, **quiet)
    except OSError as e:
        print(f"Absturzbericht: Nachtrag nicht gestartet: {type(e).__name__}", flush=True)


class Reporter:
    """Ein Reporter je Server. proc = FnxProc (nach dem Start der Engine), live() -> Liste laufender Anfragen."""

    def __init__(self, folder: Path, proc_root: str = "/proc", drm_root: str = "/sys/class/drm",
                 port: int | None = None):
        self.folder, self.proc_root, self.drm_root = folder, proc_root, drm_root
        self.port = port
        self.proc = None
        self.live = None
        self.t0 = time.time()
        self.stop_reason: str | None = None      # SIGTERM o. ä.: Server endet gewollt
        self.samples: collections.deque[dict] = collections.deque(maxlen=SAMPLES)
        self.pid: int | None = None              # letzte bekannte PID des Rechenkerns
        self._frozen: dict | None = None
        self._wlock = threading.Lock()
        self._engine: tuple[Path | None, str] | None = None
        threading.Thread(target=self._sample_loop, name="tobu-crash-sample", daemon=True).start()

    def attach(self, proc) -> None:
        self.proc, self.pid = proc, None
        threading.Thread(target=self._wait, args=(proc,), name="tobu-engine-wait", daemon=True).start()

    def _wait(self, proc):
        proc.p.wait()
        if not proc.closing and self.stop_reason is None:
            self.write_engine()

    # --- laufend: Speicherverlauf (nach dem Ende ist die RSS der Engine nicht mehr messbar)
    def sample(self) -> dict:
        s: dict = {"t": round(time.time(), 1)}
        m = meminfo(self.proc_root)
        if isinstance(m, dict):
            s.update({k: m[k] for k in ("MemAvailable_kb", "SwapFree_kb") if k in m})
        g = gpu_mem(self.drm_root)
        if isinstance(g, list):
            s.update(vram_used=g[0]["vram_used"], gtt_used=g[0]["gtt_used"])
        p = self.proc
        if p is not None and p.p.returncode is None:
            st = _status(self.pid, self.proc_root) if self.pid else None
            if st is None or st["rss_kb"] == 0:
                self.pid = engine_pid(p.p.pid, p.cmd, self.proc_root) or self.pid
                st = _status(self.pid, self.proc_root) if self.pid else None
            if st is not None and st["rss_kb"]:
                s.update(engine_rss_kb=st["rss_kb"], engine_swap_kb=st["swap_kb"], engine_pid=st["pid"])
        return s

    def _sample_loop(self):
        while self._frozen is None:
            try:
                self.samples.append(self.sample())
            except Exception:  # noqa: BLE001 – Diagnose darf nie stören
                pass
            time.sleep(SAMPLE_S)

    # --- Ende erkannt
    def freeze(self) -> dict:
        """Stand im Augenblick des Endes (einmal): laufende Anfragen, laufender Befehl, Speicher."""
        if self._frozen is None:
            f: dict = {"t": time.time()}
            for k, fn in (("anfragen", self._requests), ("befehl", self._command),
                          ("speicher", lambda: meminfo(self.proc_root)), ("gpu", lambda: gpu_mem(self.drm_root)),
                          ("prozesse", lambda: processes(self.proc_root))):
                try:
                    f[k] = fn()
                except Exception as e:  # noqa: BLE001
                    f[k] = f"{UNREADABLE}: {type(e).__name__}"
            if self._frozen is None:
                self._frozen = f
        return self._frozen

    def _requests(self) -> list:
        return list(self.live()) if self.live is not None else []

    def _command(self) -> dict | None:
        c = getattr(self.proc, "current", None)
        return {"befehl": c[0], "slot": c[1], "worte": c[2], "dauer_s": round(time.time() - c[3], 2)} if c else None

    def _base(self, kind: str) -> dict:
        f, p = self.freeze(), self.proc
        rss = next((s for s in reversed(self.samples) if "engine_rss_kb" in s), None)
        cmd_bins = [os.path.basename(str(x)) for x in (getattr(p, "cmd", None) or ())[:2]] if p is not None else []
        srv = {"pid": os.getpid(), "laufzeit_s": round(f["t"] - self.t0, 1)}
        if self.port is not None:
            srv["port"] = int(self.port)
        return {"version": 1, "art": kind, "zeit": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(f["t"])),
                **({"port": int(self.port)} if self.port is not None else {}),
                "server": srv,
                "engine": {"pid": self.pid, **({"cmd": cmd_bins} if cmd_bins else {}),
                           **exit_info(p.p.poll() if p is not None else None)},
                "befehl": f["befehl"], "anfragen": f["anfragen"],
                "speicher": {"beim_ende": f["speicher"], "gpu_beim_ende": f["gpu"], "prozesse": f["prozesse"],
                             "engine_rss_zuletzt": rss or UNREADABLE, "verlauf": list(self.samples)}}

    def _log_tail(self):
        log = getattr(self.proc, "log", None)
        return {"zeilen": log.tail(), "gesamt": log.total, "lesefehler": log.errors,
                "hinweis": "stderr, bereinigt; stdout ist das binäre Protokoll und wird nicht gespeichert; "
                            "Hashes mit Salz je Serverprozess, nur innerhalb dieses Berichts vergleichbar"} \
            if log is not None else UNREADABLE

    def write_engine(self) -> tuple[Path | None, str]:
        """Bericht zum Ende der Engine (einmal; weitere Aufrufer warten auf denselben). -> (Pfad, Kurzgrund)"""
        f = self.freeze()
        with self._wlock:
            if self._engine is not None:
                return self._engine
            p = self.proc
            try:                                  # alle Aufrufer kommen nach dem Ende des Kindes; nur zur Sicherheit
                p.p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            r = self._base("engine")
            r["engine_ausgabe"] = self._log_tail()
            r["kurzgrund"] = why = self._why(r["engine"]["grund"], r["engine_ausgabe"])
            r["melden"] = True
            docker = "docker" in p.cmd[0] or p.cmd[0].endswith(("run-fnx.sh", "run-q4-35b.sh"))
            self._defer(r, f["t"], container=docker, coredump=True)
            path = self._store(r, f["t"])
            print(f"ABSTURZ: tobu-fnx beendet, {why}; Anfragen {len(f['anfragen'])}; Bericht {path}", flush=True)
            spawn_supplement(path)
            self._engine = (path, why)
            return self._engine

    def _defer(self, r: dict, t: float, container: bool, coredump: bool) -> None:
        """Was dauern kann, als offen eintragen; supplement() füllt es."""
        r["kernel"] = PENDING
        r["container"] = PENDING if container else "kein Container"
        if coredump:
            r["coredump"] = PENDING
        r["nachtrag"] = {"offen": True, "t0": self.t0, "t": t, "pid": self.pid, "signal": r["engine"]["signal"],
                         "core_mb": env_int("TOBU_FNX_CORE_MB", 0)}

    @staticmethod
    def _why(reason: str, out) -> str:
        """Kurzgrund: Exit/Signal und die letzte eindeutige Fehlerzeile der Engine."""
        lines = out["zeilen"] if isinstance(out, dict) else []
        hit = next((x for x in reversed(lines) if re.search(r"FATAL|Memory access fault|terminate called|HIP error|"
                                                            r"GGML_A|GPU Hang|out of memory", x)), "")
        return reason + (f" – {hit[:160]}" if hit else "")

    def write_server(self, reason: str, code: int | None = None) -> Path | None:
        """Bericht zum Ende des Servers. Nach einem Engine-Bericht überflüssig (der steht schon)."""
        if self._engine is not None:
            return self._engine[0]
        r = self._base("server")
        r["server"]["exit_code"] = code
        r["kurzgrund"] = f"Server-Ende: {reason}"
        r["melden"] = self.stop_reason is None
        r["engine_ausgabe"] = {"zeilen": list(self.proc.log.lines)} if getattr(self.proc, "log", None) else UNREADABLE
        if r["melden"]:
            self._defer(r, self.freeze()["t"], container=False, coredump=False)
        path = self._store(r, self.freeze()["t"])
        print(f"{r['kurzgrund']}; Anfragen {len(r['anfragen'])}; Bericht {path}", flush=True)
        if r["melden"]:
            spawn_supplement(path)
        return path

    def _store(self, r: dict, t: float, path: Path | None = None) -> Path | None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)
            if path is None:
                base = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t)) + "-" + r["art"]
                path, i = self.folder / f"{base}.json", 1
                while path.exists():
                    path, i = self.folder / f"{base}-{i}.json", i + 1
            write_json(path, r)
            # gemeldete Abstürze und gewollte Stopps getrennt aufräumen: viele Neustarts verdrängen keinen Absturz
            keep = max(1, env_int("TOBU_CRASH_KEEP", 50))
            for art in ("engine", "server"):
                for old in sorted(self.folder.glob(f"*-{art}*.json"))[:-keep]:
                    old.unlink(missing_ok=True)
            return path
        except OSError as e:
            print(f"Absturzbericht nicht geschrieben: {e}", flush=True)
            return None


CURRENT: Reporter | None = None


def install(port: int | None = None) -> Reporter | None:
    """Vom Server (--engine flashnext) vor dem Start der Engine: Reporter anlegen, Server-Ende festhalten."""
    global CURRENT
    d = crash_dir()
    if d is None:
        return None
    import atexit
    import faulthandler

    faulthandler.enable()                        # Absturz des Servers selbst: Python-Stapel ins Log
    CURRENT = rep = Reporter(d, port=port)
    last: dict = {}
    hook = sys.excepthook

    def _hook(tp, e, tb):
        last["why"] = f"Ausnahme {tp.__name__}"   # ohne Text: kann Inhalte enthalten
        hook(tp, e, tb)
    sys.excepthook = _hook

    def _exit():
        try:
            p = rep.proc
            if rep.stop_reason is None and p is not None and not p.closing and p.p.poll() is not None:
                rep.write_engine()
            else:
                rep.write_server(rep.stop_reason or last.get("why") or "Prozess endet")
        except Exception as e:  # noqa: BLE001
            print(f"Absturzbericht gescheitert: {type(e).__name__}: {e}", flush=True)
    atexit.register(_exit)
    return rep


def engine_end(timeout_s: float = 6.0) -> tuple[Path | None, str]:
    """Für den Wächter vor os._exit: Bericht schreiben, höchstens timeout_s."""
    rep = CURRENT
    if rep is None:
        return None, ""
    res: list = []

    def run():
        try:
            res.append(rep.write_engine())
        except Exception as e:  # noqa: BLE001
            print(f"Absturzbericht gescheitert: {type(e).__name__}: {e}", flush=True)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout_s)
    return res[0] if res else (None, "")


__all__ = ["CURRENT", "EngineLog", "LineCleaner", "Reporter", "clean_line", "crash_dir", "engine_end", "exit_info", "install",
           "supplement"]

if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--nachtrag":
    supplement(Path(sys.argv[2]))
