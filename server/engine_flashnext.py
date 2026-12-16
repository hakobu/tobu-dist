"""tobu/qwen38-flash-next-gfx1151: Rechenkern tobu-fnx (editions/qwen38-flash-next-gfx1151/engine) als Engine des
Agent-Servers (`--engine flashnext`). Schnittstelle wie engine_tobu/engine_bonsai: make(ids) -> Verifier mit start,
verify(draft), self_draft, logits/resample.

tobu-fnx rechnet wie Gufo: eine Decode-Runde wählt das nächste Token selbst, entwirft mit dem MTP-Kopf, prüft und
schreibt die angenommenen Tokens sofort fest (Zustand und Logits stehen danach hinter dem letzten Token). Abbildung
auf den tobu-Decoder (kaizen/decoder.py) in zwei Modi je Anfrage:

* Strom (greedy ohne Grammatik/Sampling, Standard): festgeschriebene Tokens kommen in eine Warteschlange.
  self_draft() füllt sie mit einer Runde und bietet alles bis auf das letzte Token als Entwurf an; verify(d) vergleicht
  d mit der Warteschlange (n = gemeinsamer Anfang) und liefert deren nächstes Token. Die Ausgabe ist damit immer die
  Greedy-Folge der Engine, unabhängig vom Entwurf (wie OracleVerifier); fremde Entwürfe (kaizen) beschleunigen hier
  noch nicht – dafür braucht tobu-fnx einen Prüfbefehl für externe Entwürfe (Plan E4).
* Schritt (sobald jemand logits() braucht: Sampling, Formatgrammatik, Denk-Budget): LOGITS -> der Server wählt das
  Token (argmax bzw. Maske/Ziehung/erzwungenes Token via resample) -> EVAL(token). Nur aus dem Anfangszustand
  (leere Warteschlange) erlaubt; ein Wechsel mitten im Strom ist ein Fehler.

Prefix-Cache, Slots und tobu-link-Vorab-Prefill folgen in E3 (SAVE/LOAD an Rasterpunkten); bis dahin rechnet jede
Anfrage den Prompt kalt (RESET + SYNC), das Ergebnis hängt also nur vom Prompt ab.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import secrets
import select
import shlex
import struct
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

import crash_report

INFO, RESET, SYNC, STEP, EVAL, LOGITS, SAVE, LOAD, DROP, SYNCCP, CONFIG, PEEK, CORPUS_SET, CORPUS_DROP, SELECT, STEPB, \
    USAGE = range(17)
PERSIST, LOADFILE, PERSIST_WAIT = 22, 23, 24
IMAGE, VPROMPT, IMAGE_DROP = 19, 20, 21
STATS = 25
EFFECTIVE_CONFIG = 27
STATS_KEYS = ("cycles", "drafted", "accepted", "lookup", "lookup_accepted", "lookup_cycles", "corpus", "corpus_accepted",
              "corpus_cycles", "store", "store_accepted", "store_cycles", "dflash_cycles")
CMD_NAMES = {INFO: "INFO", RESET: "RESET", SYNC: "SYNC", STEP: "STEP", EVAL: "EVAL", LOGITS: "LOGITS", SAVE: "SAVE",
             LOAD: "LOAD", DROP: "DROP", SYNCCP: "SYNCCP", CONFIG: "CONFIG", PEEK: "PEEK", CORPUS_SET: "CORPUS_SET",
             CORPUS_DROP: "CORPUS_DROP", SELECT: "SELECT", STEPB: "STEPB", USAGE: "USAGE", PERSIST: "PERSIST",
             LOADFILE: "LOADFILE", PERSIST_WAIT: "PERSIST_WAIT", IMAGE: "IMAGE", VPROMPT: "VPROMPT",
             IMAGE_DROP: "IMAGE_DROP", STATS: "STATS", EFFECTIVE_CONFIG: "EFFECTIVE_CONFIG"}
XSTORE_BASE = 1 << 24                       # Korpus-Ids des Antwort-Speichers (Dateien zählen ab 1)
XSTORE_STRIDE = 1 << 16                     # 65.536 Docs je Mandant/Scope (16.384 isolierte Buckets)
XSTORE_SCOPES = 1 << 14
XMAX_SLOTS = 128
XPRED_BASE = XSTORE_BASE - 512              # Korpus-Ids für Predicted Outputs je Slot (Basis c85987f-ABI-kompatibel, Slots 0..127)
XTOOL_BASE = XPRED_BASE - 256               # Korpus-Ids für Qwen-XML Tool-Hints je Slot (Basis c85987f-ABI-kompatibel, Slots 0..127)
IMG_SNAP_VERSION = 2                        # Rechenweg der Bild-Checkpoints (PrefixStore.key)
GRID = int(os.environ.get("TOBU_FNX_GRID", "4"))
# Faire Prefills (Vorfall 20.11.: ein kalter 105k-Prompt hielt die Leitung ~2 min, alle Slots standen): Prefill in
# Stücken an Rasterpunkten, zwischen den Stücken ist die Leitung frei für Decode-Runden und andere Prefills.
# Teilen an Vielfachen von GRID ist bitgleich zum Stück am Stück (Gate test_parity/--splits). 0 = aus.
CHUNK = int(os.environ.get("TOBU_FNX_PREFILL_CHUNK", "4096")) // GRID * GRID
# Allein im Server (kein anderer Slot belegt) nützt das kleine Stück niemandem: dann das große Stück der Edition
# (MESSUNG-flash-next „Prefill-Stück“: 16.384 statt 4.096 = +6–10 % kalt, bitgleich). Sobald ein zweiter Slot belegt ist,
# gilt wieder CHUNK – eine neu eintreffende Anfrage wartet höchstens ein großes Stück. 0 = aus (immer CHUNK).
CHUNK_ALONE = int(os.environ.get("TOBU_FNX_PREFILL_CHUNK_ALONE", "16384")) // GRID * GRID
# TOB-80: adaptive Stücke. Wartet oder läuft eine judge-Anfrage (Richter des Guards), rechnen alle anderen Prefills in
# kleinen Stücken (CHUNK_URGENT) und lassen ihr nach jedem Stück die Leitung, solange sie sie will; die judge-Anfrage
# selbst rechnet ihren (kleinen) Prompt in einem Stück und gibt nichts ab. 0 = aus (dann CHUNK wie bisher).
CHUNK_URGENT = int(os.environ.get("TOBU_FNX_PREFILL_CHUNK_URGENT", "2048")) // GRID * GRID
# Mit reservierten judge-Sessions (--priority-slots) kann der Richter jederzeit kommen; ein schon laufendes Stück lässt
# sich nicht unterbrechen. Dann allein höchstens CHUNK_GUARDED statt CHUNK_ALONE (kostet etwas kalten Prefill, spart dem
# Richter bis zu einem 16k-Stück Wartezeit). 0 = aus (allein wie bisher CHUNK_ALONE).
CHUNK_GUARDED = int(os.environ.get("TOBU_FNX_PREFILL_CHUNK_GUARDED", "4096")) // GRID * GRID
# TOB-84: decodiert ein anderer Slot, dauert ein Prefill-Stück höchstens etwa SLICE_S Sekunden (Stückgröße aus dem Tempo
# des vorigen Stücks dieses Prefills, mindestens CHUNK_MIN, höchstens CHUNK). Ein Stück lässt sich nicht unterbrechen und
# tobu-fnx bündelt Prefill und Decode nicht in einem Schritt (SYNC und STEPB sind getrennte Befehle): während eines
# Stücks steht der Decode der anderen. Bei 100k Kontext dauerte ein 4k-Stück mehrere Sekunden (Sägezahn, Decode 0).
# Kurze Stücke im Wechsel mit Decode-Runden (_yield) halten die Lücken kurz. 0 = aus (dann CHUNK wie bisher).
SLICE_S = float(os.environ.get("TOBU_FNX_PREFILL_SLICE_S", "1.0"))
CHUNK_MIN = max(GRID, int(os.environ.get("TOBU_FNX_PREFILL_CHUNK_MIN", "512")) // GRID * GRID)
YIELD_MAX_S = float(os.environ.get("TOBU_FNX_PREFILL_YIELD_S", "2.0"))   # Anteil der anderen je Stück (höchstens)   # Rasterpunkte des Prefix-Speichers (Vielfache des Kompressionsfaktors 4)


def auto_tools_cp_enabled() -> bool:
    """Opt-in automatischer </tools>-Checkpoint auch ohne cache_control (Standard aus)."""
    return os.environ.get("TOBU_FNX_AUTO_TOOLS_CP", "0").strip().lower() in ("1", "true", "yes", "on")


def pin_sys_mb() -> int:
    """Opt-in Auto-Pin-Budget in MiB für häufige System+Tools-Checkpoints (0 = aus, max. 25 % RAM-Budget)."""
    try:
        return max(0, int(os.environ.get("TOBU_FNX_PIN_SYS_MB", "0")))
    except ValueError:
        return 0


def pin_sys_ttl_s() -> float:
    """Leerlauf-TTL in Sekunden für Auto-Pinned-Checkpoints (Standard 7200 s = 2 h; 0 = kein Ablauf)."""
    try:
        return max(0.0, float(os.environ.get("TOBU_FNX_PIN_SYS_TTL_S", "7200")))
    except ValueError:
        return 7200.0


def msg_cp_enabled() -> bool:
    """Opt-in Checkpoints an <|im_start|>-Nachrichtengrenzen mit Mindestabstand (Standard aus)."""
    return os.environ.get("TOBU_FNX_MSG_CP", "0").strip().lower() in ("1", "true", "yes", "on")


def msg_cp_step() -> int:
    try:
        return max(GRID, int(os.environ.get("TOBU_FNX_MSG_CP_STEP", "16384")))
    except ValueError:
        return 16384


def msg_cp_max() -> int:
    try:
        return max(1, int(os.environ.get("TOBU_FNX_MSG_CP_MAX", "4")))
    except ValueError:
        return 4
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EDITION = ROOT
EDITION_Q4 = ROOT


class FnxError(RuntimeError):
    pass


_LIVE_PROCS_LOCK = threading.Lock()
_LIVE_PROCS: list["FnxProc"] = []
_SHUTDOWN_REQUESTED = threading.Event()


def request_shutdown() -> None:
    """Stopp-Signal merken, damit während des Herunterfahrens kein neuer Engine-Prozess startet."""
    _SHUTDOWN_REQUESTED.set()


def reset_shutdown() -> None:
    """Stopp-Merker zurücksetzen (für Tests)."""
    _SHUTDOWN_REQUESTED.clear()


def close_active_procs(timeout: float = 3.0) -> bool:
    """Alle laufenden FnxProc-Instanzen (inkl. Docker-Container während Modell-Start) begrenzt schließen."""
    end = time.monotonic() + max(0.5, float(timeout))
    ok = True
    seen: set[int] = set()
    while True:
        with _LIVE_PROCS_LOCK:
            procs = [p for p in _LIVE_PROCS if id(p) not in seen]
        if not procs:
            break
        for proc in procs:
            seen.add(id(proc))
            rem = max(0.5, end - time.monotonic())
            try:
                if not proc.close(timeout=rem):
                    ok = False
            except Exception:  # noqa: BLE001
                ok = False
    return ok


def _words(text: str) -> list[int]:
    """UTF-8-Text als [Länge in Bytes, int32-Wörter...] (Rahmenprotokoll, Befehl CONFIG)."""
    b = text.encode("utf-8")
    pad = b + b"\0" * (-len(b) % 4)
    return [len(b), *struct.unpack(f"<{len(pad) // 4}i", pad)]


class FnxProc:
    """Kindprozess tobu-fnx mit Rahmenprotokoll (engine/tobu/tobu_fnx.cpp)."""

    @staticmethod
    def _is_docker_launcher(cmd: list[str]) -> bool:
        for tok in cmd[:2]:
            base = os.path.basename(str(tok))
            if base in ("docker", "run-fnx.sh", "run-q4-35b.sh") or base.startswith("run-fnx") or base.startswith("run-q4"):
                return True
        return False

    def __init__(self, cmd: list[str], stderr=None):
        self.cmd = list(cmd)
        self.closing = False                      # close(): gewolltes Ende, kein Absturzbericht
        self.current = None                       # laufender Befehl (Name, Slot, Wortzahl, Beginn) für den Absturzbericht
        self._broken = False                      # nach Sende-/Lese-Timeout oder Teilfehler: Pipe desynchronisiert
        self._rxbuf = bytearray()                 # eigener unbuffered Empfangspuffer für raw os.read + poll
        self._close_lock = threading.Lock()
        self._container_name: str | None = None
        env = None
        if self._is_docker_launcher(self.cmd):
            self._container_name = f"tobu-eng-{os.getpid()}-{id(self) & 0xffff:04x}-{secrets.token_hex(3)}"
            env = dict(os.environ)
            env["TOBU_ENGINE_CONTAINER"] = self._container_name
        if _SHUTDOWN_REQUESTED.is_set():
            raise FnxError("Server-Stopp während Engine-Start")
        # TOB-75: stderr mitlesen (weiter ins Server-Log, die letzten 200 Zeilen für den Absturzbericht)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE if stderr is None else stderr, bufsize=0, env=env)
        with _LIVE_PROCS_LOCK:
            _LIVE_PROCS.append(self)
        if _SHUTDOWN_REQUESTED.is_set():
            self.close(timeout=3.0)
            raise FnxError("Server-Stopp während Engine-Start")
        for stream in (self.p.stdin, self.p.stdout):
            try:
                if stream is not None and hasattr(os, "set_blocking"):
                    os.set_blocking(stream.fileno(), False)
            except (OSError, AttributeError, ValueError):
                pass
        self.log = crash_report.EngineLog(os.fdopen(os.dup(self.p.stderr.fileno()), "rb")) if stderr is None else None
        self.lock = threading.RLock()             # Prefix-Speicher und Korpus: ein Thread zur Zeit (Slots)
        self.waiting = 0                          # Threads, die gerade auf die Leitung warten (faire Prefills)
        self._wl = threading.Lock()
        if crash_report.CURRENT is not None:
            crash_report.CURRENT.attach(self)

    def _ended(self) -> FnxError:
        """Engine weg (EOF/BrokenPipe): Stand einfrieren, bevor die Anfragen ihre Einträge abräumen; Fehler mit Grund."""
        self._broken = True
        rep = crash_report.CURRENT
        if rep is not None and rep.proc is self and not self.closing and rep.stop_reason is None:
            rep.freeze()
        self.current = None
        try:
            return FnxError(f"tobu-fnx beendet ({crash_report.exit_info(self.p.wait(timeout=3))['grund']})")
        except subprocess.TimeoutExpired:
            return FnxError("tobu-fnx beendet")

    def _container_running(self, timeout: float = 2.0) -> bool | None:
        """True = läuft noch, False = sicher beendet/entfernt, None = Status nicht prüfbar (Daemon-/Socket-Fehler)."""
        name = getattr(self, "_container_name", None)
        if not name:
            return False
        try:
            r = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Running}}", name],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(0.5, timeout), text=True,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0:
            err = (r.stderr or "").lower()
            if "no such container" in err or "no such object" in err or "not found" in err:
                return False   # Container mit --rm nachweislich verschwunden
            return None        # Daemon-/Berechtigungs-/Socket-Fehler ist kein Beweis fürs Ende!
        return r.stdout.strip().lower() == "true"

    def _stop_container(self, timeout: float = 5.0, force: bool = False) -> bool:
        """Prüfen (und bei Bedarf per docker kill beenden), dass der gestartete Engine-Container wirklich beendet ist."""
        name = getattr(self, "_container_name", None)
        if not name:
            return True
        end = time.monotonic() + max(0.5, timeout)
        st = self._container_running(timeout=min(2.0, max(0.5, end - time.monotonic())))
        if st is False:
            return True
        if force or st is True:
            try:
                subprocess.run(
                    ["docker", "kill", name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=min(3.0, max(0.5, end - time.monotonic())),
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        while time.monotonic() < end:
            st = self._container_running(timeout=min(1.5, max(0.2, end - time.monotonic())))
            if st is False:
                return True
            time.sleep(0.1)
        return self._container_running(timeout=0.5) is False

    def _mark_broken(self, why: str) -> FnxError:
        """Nach Timeout oder Teilübertragung: Pipe ist nicht mehr synchron -> markieren, Kind + Container beenden."""
        self._broken = True
        rep = crash_report.CURRENT
        if rep is not None and rep.proc is self and not self.closing and rep.stop_reason is None:
            rep.freeze()
        self.current = None
        try:
            if getattr(self, "p", None) is not None:
                try:
                    self.p.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
                self.p.kill()
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "_container_name", None):
            threading.Thread(target=self._stop_container, args=(4.0, True), daemon=True).start()
        return FnxError(why)

    @staticmethod
    def _poll_fd(fd: int, write: bool, timeout_s: float | None) -> bool:
        """Wartet mit poll() (kein FD_SETSIZE=1024-Limit) auf Les-/Schreibbarkeit; True = bereit, False = Timeout."""
        if hasattr(select, "poll"):
            p = select.poll()
            mask = select.POLLOUT if write else select.POLLIN
            p.register(fd, mask)
            while True:
                t_ms = None if timeout_s is None else max(0, int(timeout_s * 1000))
                try:
                    ev = p.poll(t_ms)
                    return bool(ev)
                except InterruptedError:
                    if timeout_s is not None and timeout_s <= 0:
                        return False
                    continue
        while True:
            try:
                r, w, _ = select.select([] if write else [fd], [fd] if write else [], [], timeout_s)
                return bool(w if write else r)
            except InterruptedError:
                if timeout_s is not None and timeout_s <= 0:
                    return False
                continue

    def _write(self, cmd: int, buf: bytes, words: int, deadline: float | None = None):
        self.current = (CMD_NAMES.get(cmd, str(cmd)), getattr(self, "cur", 0), words, time.time())
        wfd = None
        try:
            wfd = self.p.stdin.fileno()
        except Exception:  # noqa: BLE001
            wfd = None
        if wfd is not None:
            if deadline is not None:
                try:
                    if hasattr(os, "set_blocking"):
                        os.set_blocking(wfd, False)
                except OSError:
                    pass
            view = memoryview(buf)
            off = 0
            while off < len(buf):
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise self._mark_broken("tobu-fnx Schreib-Zeitüberschreitung")
                    try:
                        ready = self._poll_fd(wfd, True, left)
                    except OSError as err:
                        raise self._mark_broken(f"tobu-fnx Schreib-Poll fehlgeschlagen: {err}") from None
                    if not ready:
                        raise self._mark_broken("tobu-fnx Schreib-Zeitüberschreitung")
                else:
                    left = None
                try:
                    n = os.write(wfd, view[off:])
                except BlockingIOError:
                    try:
                        ready = self._poll_fd(wfd, True, left)
                    except OSError as err:
                        raise self._mark_broken(f"tobu-fnx Schreib-Poll fehlgeschlagen: {err}") from None
                    if not ready:
                        raise self._mark_broken("tobu-fnx Schreib-Zeitüberschreitung")
                    continue
                except InterruptedError:
                    continue
                except BrokenPipeError:
                    raise self._ended() from None
                except OSError as err:
                    if err.errno in (errno.EPIPE, errno.EBADF):
                        raise self._ended() from None
                    raise self._mark_broken(f"tobu-fnx Schreibfehler: {err}") from None
                if n <= 0:
                    raise self._ended()
                off += n
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise self._mark_broken("tobu-fnx Schreib-Zeitüberschreitung")
        try:
            self.p.stdin.write(buf)
            self.p.stdin.flush()
        except BrokenPipeError:
            raise self._ended() from None
        except OSError as err:
            raise self._mark_broken(f"tobu-fnx Schreibfehler: {err}") from None

    @contextlib.contextmanager
    def hold(self):
        """Leitung nehmen und dabei als Wartender zählen (yield_pipe sieht, ob jemand dran will)."""
        with self._wl:
            self.waiting += 1
        acquired = False
        try:
            self.lock.acquire()
            acquired = True
        finally:
            with self._wl:
                self.waiting -= 1
        try:
            yield
        finally:
            if acquired:
                self.lock.release()

    def yield_pipe(self, max_s: float, quiet_s: float = 0.02, busy=None):
        """Faire Prefills: zwischen zwei Stücken die Leitung anderen überlassen (Decode-Runden, kurze Prefills), bis
        quiet_s lang niemand wartet (und busy() nicht meldet, dass andere Slots noch decodieren) oder max_s vorbei
        ist."""
        t0 = q0 = time.perf_counter()
        while (now := time.perf_counter()) - t0 < max_s:
            if self.waiting or (busy is not None and busy()):
                q0 = now
            elif now - q0 >= quiet_s:
                return
            time.sleep(0.002)

    def _read(self, n: int, deadline: float | None = None) -> bytes:
        rx = getattr(self, "_rxbuf", None)
        if rx is None:
            rx = bytearray()
            self._rxbuf = rx
        rfd = None
        try:
            rfd = self.p.stdout.fileno()
        except Exception:  # noqa: BLE001
            rfd = None
        if rfd is not None and deadline is not None:
            try:
                if hasattr(os, "set_blocking"):
                    os.set_blocking(rfd, False)
            except OSError:
                pass
        while len(rx) < n:
            if rfd is not None:
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise self._mark_broken("tobu-fnx Lese-Zeitüberschreitung")
                    try:
                        ready = self._poll_fd(rfd, False, left)
                    except OSError as err:
                        raise self._mark_broken(f"tobu-fnx Lese-Poll fehlgeschlagen: {err}") from None
                    if not ready:
                        raise self._mark_broken("tobu-fnx Lese-Zeitüberschreitung")
                else:
                    left = None
                try:
                    # Raw os.read direkt auf dem O_NONBLOCK-fd (nie Python-BufferedReader + poll mischen)
                    b = os.read(rfd, max(4096, n - len(rx)))
                except BlockingIOError:
                    try:
                        ready = self._poll_fd(rfd, False, left)
                    except OSError as err:
                        raise self._mark_broken(f"tobu-fnx Lese-Poll fehlgeschlagen: {err}") from None
                    if not ready:
                        raise self._mark_broken("tobu-fnx Lese-Zeitüberschreitung")
                    continue
                except InterruptedError:
                    continue
                except OSError as err:
                    raise self._mark_broken(f"tobu-fnx Lesefehler: {err}") from None
            else:
                if deadline is not None and time.monotonic() >= deadline:
                    raise self._mark_broken("tobu-fnx Lese-Zeitüberschreitung")
                try:
                    b = self.p.stdout.read(n - len(rx))
                except OSError as err:
                    raise self._mark_broken(f"tobu-fnx Lesefehler: {err}") from None
            if not b:
                raise self._ended()
            rx += b
        out = bytes(rx[:n])
        del rx[:n]
        return out

    def _send(self, cmd: int, data, deadline: float | None = None) -> tuple[int, bytes]:
        if getattr(self, "_broken", False):
            raise FnxError("tobu-fnx Verbindung abgebrochen (Protokoll-Desync)")
        try:
            self._write(cmd, struct.pack(f"<ii{len(data)}i", cmd, len(data), *data), len(data), deadline=deadline)
            st, n = struct.unpack("<ii", self._read(8, deadline=deadline))
            body = self._read(4 * n, deadline=deadline) if n > 0 else b""
            self.current = None
            return st, body
        except FnxError:
            self._broken = True
            self.current = None
            raise
        except BaseException as err:
            self._mark_broken(f"tobu-fnx unvollständiger Austausch ({type(err).__name__})")
            raise

    def call_blob(self, cmd: int, head: list[int], blob: bytes) -> list[int]:
        """Befehl mit int32-Kopf und rohen Bytes (auf 4 gepolstert) – Bilder ohne Umweg über eine Int-Liste."""
        pad = blob + b"\0" * (-len(blob) % 4)
        with self.hold():
            if getattr(self, "_broken", False):
                raise FnxError("tobu-fnx Verbindung abgebrochen (Protokoll-Desync)")
            try:
                self._write(cmd, struct.pack(f"<ii{len(head)}i", cmd, len(head) + len(pad) // 4, *head) + pad,
                            len(head) + len(pad) // 4)
                st, n = struct.unpack("<ii", self._read(8))
                body = self._read(4 * n) if n > 0 else b""
                self.current = None
            except FnxError:
                self._broken = True
                self.current = None
                raise
            except BaseException as err:
                self._mark_broken(f"tobu-fnx unvollständiger Austausch ({type(err).__name__})")
                raise
        if st != 0:
            raise FnxError(f"tobu-fnx Befehl {cmd}: Status {st}")
        return list(struct.unpack(f"<{len(body) // 4}i", body))

    def call(self, cmd: int, *data: int, raw: bool = False, slot: int | None = None,
             deadline: float | None = None):
        """Ein Befehl; mit `slot` vorher SELECT (atomar unter derselben Sperre, parallele Anfragen je Slot)."""
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise FnxError(f"tobu-fnx Befehl {cmd}: Zeitüberschreitung")
            with self._wl:
                self.waiting += 1
            acquired = False
            try:
                acquired = self.lock.acquire(timeout=left)
            finally:
                with self._wl:
                    self.waiting -= 1
            if not acquired:
                raise FnxError(f"tobu-fnx Befehl {cmd}: Zeitüberschreitung")
            try:
                if slot is not None and slot != getattr(self, "cur", 0):
                    st, _ = self._send(SELECT, [slot], deadline=deadline)
                    if st != 0:
                        raise FnxError(f"tobu-fnx SELECT {slot}: Status {st}")
                    self.cur = slot
                st, body = self._send(cmd, data, deadline=deadline)
            finally:
                self.lock.release()
        else:
            with self.hold():
                if slot is not None and slot != getattr(self, "cur", 0):
                    st, _ = self._send(SELECT, [slot])
                    if st != 0:
                        raise FnxError(f"tobu-fnx SELECT {slot}: Status {st}")
                    self.cur = slot
                st, body = self._send(cmd, data)
        if st != 0:
            raise FnxError(f"tobu-fnx Befehl {cmd}: Status {st}")
        return body if raw else list(struct.unpack(f"<{len(body) // 4}i", body))

    def close(self, timeout: float = 10.0) -> bool:
        """Kindprozess (und ggf. Docker-Container) sauber beenden; True nur wenn beide bestätigt beendet sind."""
        lock = getattr(self, "_close_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self.closing = True
            end = time.monotonic() + max(0.5, float(timeout))
            frac = 0.4 if getattr(self, "_container_name", None) else 0.6
            grace = max(0.2, min(2.0 if getattr(self, "_container_name", None) else float(timeout) * frac,
                                 float(timeout) * frac, end - time.monotonic()))
            try:
                self.p.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            forced = False
            try:
                self.p.wait(timeout=grace)
            except Exception:  # noqa: BLE001
                forced = True
                try:
                    self.p.kill()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self.p.wait(timeout=max(0.2, min(2.0, end - time.monotonic())))
                except Exception:  # noqa: BLE001
                    pass
            child_exited = self.p.poll() is not None
            container_exited = self._stop_container(timeout=max(0.5, end - time.monotonic()), force=forced)
            done = bool(child_exited and container_exited)
            if done:
                with _LIVE_PROCS_LOCK:
                    try:
                        _LIVE_PROCS.remove(self)
                    except ValueError:
                        pass
            return done
        finally:
            if lock is not None:
                lock.release()


def engine_schema(schema):
    """JSON-Schema für Gufos JsonConstraint aufbereiten (Bedeutung unverändert): `enum`/`const` ohne `type` bekommen den
    Typ ihrer Werte (Gufo verlangt einen Typ; JSON Schema und llama.cpp nicht) – os ask-core erzeugt `{"enum": [...]}`
    (Quarantäne, Produktionsrechner 20.11.). Rekursiv über alle Unterschemata; das Original bleibt unverändert."""
    def typ(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "boolean"
        if isinstance(v, int):
            return "integer"
        if isinstance(v, float):
            return "number"
        if isinstance(v, str):
            return "string"
        return "array" if isinstance(v, list) else "object"

    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if not isinstance(x, dict):
            return x
        out = {k: walk(v) for k, v in x.items()}
        if "type" not in out and ("enum" in out or "const" in out):
            vals = out["enum"] if "enum" in out and isinstance(out["enum"], list) else [out.get("const")]
            ts = sorted({typ(v) for v in vals})
            if "integer" in ts and "number" in ts:
                ts.remove("integer")
            if ts:
                out["type"] = ts[0] if len(ts) == 1 else ts
        return out
    return walk(schema)


class _StepBatcher:
    """S2: gebündelter Decode. Jeder Slot meldet seine Engine-Runde an; wer die Leitung (FnxProc.lock) bekommt, wartet
    kurz, bis alle gerade decodierenden Slots angemeldet sind (höchstens `wait_s`, höchstens 8), und schickt sie als
    ein STEPB. Je Slot ist das Ergebnis bitgleich zu STEP (Gufo DecodeBatch/EvaluateBatch, exakt geprüft); nur der
    Durchsatz ändert sich (eine Runde für alle statt eine je Slot)."""

    def __init__(self, proc: "FnxProc", wait_s: float = 0.004):
        self.proc, self.wait_s = proc, wait_s
        self.cv = threading.Condition()
        self.q: list[dict] = []
        self.decoding: set[int] = set()
        self.sizes: Counter = Counter()           # Bündelgrößen (Diagnose, /props)

    def part(self, slot: int):
        with self.cv:
            self.decoding.discard(slot)
            self.cv.notify_all()

    def step(self, slot: int, max_tokens: int) -> list[int]:
        me = {"slot": slot, "n": max_tokens, "res": None, "err": None}
        with self.cv:
            self.decoding.add(slot)
            self.q.append(me)
            self.cv.notify_all()
        while me["res"] is None and me["err"] is None:
            with self.proc.hold():
                if me["res"] is not None or me["err"] is not None:
                    break
                with self.cv:
                    end = time.monotonic() + self.wait_s
                    while len(self.q) < min(8, len(self.decoding)):
                        left = end - time.monotonic()
                        if left <= 0:
                            break
                        self.cv.wait(left)
                    batch, self.q = self.q[:8], self.q[8:]
                if batch:
                    self._run(batch)
        if me["err"] is not None:
            raise me["err"]
        return me["res"]

    def _run(self, batch: list[dict]):
        self.sizes[len(batch)] += 1
        try:
            if len(batch) == 1:                    # allein: derselbe Weg wie ohne Bündel
                b = batch[0]
                b["res"] = self.proc.call(STEP, b["n"], slot=b["slot"])
                return
            data = [len(batch)] + [v for b in batch for v in (b["slot"], b["n"])]
            st, body = self.proc._send(STEPB, data)
            if st != 0:
                raise FnxError(f"tobu-fnx STEPB: Status {st}")
            r, i = list(struct.unpack(f"<{len(body) // 4}i", body)), 0
            for b in batch:
                status, n = r[i], r[i + 2]
                if status != 0:
                    b["err"] = FnxError(f"tobu-fnx STEPB Slot {b['slot']}: Status {status}")
                else:
                    b["res"] = r[i + 1:i + 3 + n + 3]     # wie STEP: stop, n, tok[n], cycles, drafted, accepted
                i += 3 + n + 3
        except Exception as e:  # noqa: BLE001 – Fehler an alle Wartenden der Runde
            for b in batch:
                if b["res"] is None:
                    b["err"] = e


class DiskTier:
    """Persistenter Prefix-Speicher (Vorfall 20.11.: nach Neustart/LRU-Überlauf kalte 105k-Prompts): Snapshots im
    Gufo-Format (Prüfkopf: Magic, Version, Vokabular, Größe) als Dateien unter <dir>/<Fingerabdruck>/, Index in
    index.json. Fingerabdruck = Startbefehl der Engine samt Größe/Zeit aller Dateien darin (Modell, MTP-Kopf, PLE,
    Binärdatei) -> nach jeder Änderung ein neues Verzeichnis, nie fremde Zustände. Geschrieben wird beim Verdrängen
    aus dem RAM und beim Stopp (nur Einträge ab min_n Tokens), gelesen bei einem Treffer (LOADFILE). Budget in MiB, LRU.
    Ordner 0700: Zustände stammen aus Kunden-Prompts und bleiben lokal."""

    def __init__(self, root: str, fingerprint: str, budget_mb: int, min_n: int, reconcile_s: float = 1.0,
                 max_pending_s: float = 60.0, snap_hdr_bytes: int = 0, snap_img_id_off: int = 0,
                 vocab: int = 0, poll_fn=None):
        import fcntl
        import shutil

        self._lock = threading.RLock()
        self._save_seq = 0
        self._pending_gen = 0
        self._closed = False
        self._reconcile_s = max(0.05, float(reconcile_s))
        self._max_pending_s = max(0.2, float(max_pending_s))
        self._snap_hdr_bytes = int(snap_hdr_bytes or 0)
        self._snap_img_id_off = int(snap_img_id_off or 0)
        self._vocab = int(vocab or 0)
        self._poll_fn = poll_fn
        self._timer: threading.Timer | None = None
        self._owner_fd: int | None = None
        self._index_mtime_ns: int = 0
        self.exclusive = False
        base = Path(root).expanduser()
        base.mkdir(parents=True, exist_ok=True)
        os.chmod(base, 0o700)
        self.dir = base / fingerprint
        self.dir.mkdir(exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.budget, self.min_n = budget_mb, min_n
        # Genau ein schreibender Besitzer je Fingerabdruck-Verzeichnis (flock wird bei Prozessende automatisch frei).
        lock_path = self.dir / ".owner.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._owner_fd = fd
            self.exclusive = True
        except OSError:
            os.close(fd)
            self.exclusive = False
            print(f"Prefix-Speicher: {self.dir} bereits von anderer Instanz gesperrt – SSD-Schreiben deaktiviert",
                  flush=True)
        if self.exclusive:
            for old in base.iterdir():           # alte Fingerabdrücke (andere Engine/Modelle) nach 7 Tagen weg – nur wenn ungesperrt
                if old.is_dir() and old != self.dir and time.time() - old.stat().st_mtime > 7 * 86400:
                    old_fd = None
                    try:
                        old_fd = os.open(str(old / ".owner.lock"), os.O_CREAT | os.O_RDWR, 0o600)
                        fcntl.flock(old_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        shutil.rmtree(old, ignore_errors=True)
                    except OSError:
                        pass
                    finally:
                        if old_fd is not None:
                            try:
                                os.close(old_fd)
                            except OSError:
                                pass
            for pat in ("*.tmp", "*.tmp.*", "index.json.new*"):   # abgebrochene Schreibvorgänge (altes & PID/seq-Schema)
                for t in self.dir.glob(pat):
                    t.unlink(missing_ok=True)
        self.entries: dict[str, dict] = {}
        self._reload_index_locked()
        if self.exclusive:
            # Nach Absturz/Stopp nach letztem _save() bereits umbenannte gültige .snap-Dateien übernehmen statt löschen;
            # nur unlesbare/gekürzte/fremde .snap-Waisen entfernen, damit das Plattenbudget exakt bleibt.
            tracked = {e["file"] for e in self.entries.values()}
            for snap in self.dir.glob("*.snap"):
                if snap.name in tracked:
                    continue
                adopted = self._probe_snap(snap, hdr_bytes=self._snap_hdr_bytes,
                                           img_id_off=self._snap_img_id_off, vocab=self._vocab)
                if adopted is not None:
                    self.entries[snap.stem] = adopted
                else:
                    snap.unlink(missing_ok=True)
            self._enforce_budget()
        self.pending: dict[str, dict] = {}        # in tobu-fnx eingereihte, noch nicht auf Platte bestätigte Writes
        self.loads = self.writes = self.write_failures = 0
        if self.exclusive:
            self._save()

    def _reload_index_locked(self):
        idx_path = self.dir / "index.json"
        try:
            st = idx_path.stat()
            if not self.exclusive and st.st_mtime_ns == self._index_mtime_ns:
                return
            idx = json.loads(idx_path.read_text())
            self._index_mtime_ns = st.st_mtime_ns
        except (OSError, ValueError):
            if not self.exclusive:
                return
            idx = {}
        self.entries = {k: e for k, e in idx.items() if (self.dir / e["file"]).exists()}

    @staticmethod
    def _probe_snap(snap: Path, hdr_bytes: int = 0, img_id_off: int = 0, vocab: int = 0) -> dict | None:
        """Vollständigen SessionSnapshotHeader (Magic, Version, Vokabular, Tokenzahl, Executor-Größe) und Dateigröße
        prüfen, bevor eine verwaiste .snap-Datei übernommen wird (exakte Dateigröße wie engine.cpp:711-716 wenn
        hdr_bytes/img_id_off aus INFO vorliegen, damit gekürzte Waisen nie LRU-Budget belegen)."""
        try:
            st = snap.stat()
            need_hdr = hdr_bytes if (32 <= hdr_bytes <= 512) else 32
            if st.st_size < need_hdr:
                return None
            with snap.open("rb") as f:
                hdr = f.read(need_hdr)
            if len(hdr) < need_hdr or hdr[:8] != b"QFNSESS1":
                return None
            ver, hdr_vocab, tok_n, _hid_rows, exec_bytes = struct.unpack("<IIIIQ", hdr[8:32])
            if ver == 0 or hdr_vocab == 0 or tok_n == 0 or exec_bytes == 0:
                return None
            if vocab > 0 and hdr_vocab != vocab:
                return None
            if hdr_bytes >= 32 and 32 <= img_id_off <= hdr_bytes - 4:
                img_bytes = struct.unpack("<I", hdr[img_id_off:img_id_off + 4])[0]
                if img_bytes not in (0, 32):
                    return None
                exact_sz = hdr_bytes + img_bytes + tok_n * 4 + hdr_vocab * 4 + exec_bytes
                if st.st_size != exact_sz:
                    return None
            else:
                # Fallback ohne INFO-Metadaten (Standalone-Tests)
                min_sz = 32 + tok_n * 4 + hdr_vocab * 4 + exec_bytes
                max_sz = 544 + tok_n * 4 + hdr_vocab * 4 + exec_bytes
                if not (min_sz <= st.st_size <= max_sz):
                    return None
            mb = max(1, (st.st_size + (1 << 20) - 1) >> 20)
            return {"n": int(tok_n), "mb": int(mb), "t": st.st_mtime, "file": snap.name}
        except OSError:
            return None

    def _schedule_reconcile_locked(self):
        if self._closed or not self.exclusive or not self.pending:
            return
        if self._timer is not None and self._timer.is_alive():
            return
        t = threading.Timer(self._reconcile_s, self._bg_reconcile)
        t.daemon = True
        self._timer = t
        t.start()

    def apply_outcomes(self, outcomes: list[tuple[int, int]] | None, remaining: int | None = None,
                       expected_gen: int | None = None) -> int:
        """Per-Job-Ergebnisse aus PERSIST_WAIT übernehmen: (job_id, status) mit 1=ok, 0=fail, -1=cancel.
        Fehlgeschlagene Jobs sofort austragen; aktive/wartende Jobs (remaining > 0) NIEMALS vorzeitig ablaufen lassen.
        Ein veraltetes remaining==0 aus einem Hintergrund-Poll darf neu eingereihte Jobs (gen geändert) nicht austragen."""
        with self._lock:
            if not self.exclusive:
                self._reload_index_locked()
                return 0
            changed = False
            failed_now = 0
            by_id = {e.get("job_id"): k for k, e in self.pending.items() if e.get("job_id") is not None}
            for jid, st in (outcomes or ()):
                k = by_id.get(jid)
                if k is None or k not in self.pending:
                    continue
                e = self.pending[k]
                if st == 1 and (self.dir / e["file"]).exists():
                    self.pending.pop(k, None)
                    self.entries[k] = {fld: e[fld] for fld in ("n", "mb", "t", "file")}
                    self.writes += 1
                    changed = True
                elif st == 0:
                    self.pending.pop(k, None)
                    failed_now += 1
                elif st < 0:
                    self.pending.pop(k, None)
            if failed_now:
                self.write_failures += failed_now
            if changed:
                self._enforce_budget()
                self._save()
            idle_ok = remaining == 0 and (expected_gen is None or expected_gen == self._pending_gen)
            if idle_ok:
                failed_now += self.reconcile(idle=True)
            else:
                self.reconcile(idle=False)
            return failed_now

    def _bg_reconcile(self):
        # Engine-Poll außerhalb von self._lock, damit kein Lock-Ordering-Problem entsteht; Generation vor dem Poll
        # merken, damit ein während des Polls neu eingereihter Job nicht von einem veralteten remaining=0 entfernt wird.
        with self._lock:
            gen_before = self._pending_gen
            poll_fn = getattr(self, "_poll_fn", None)
            closed = self._closed
        polled = False
        if poll_fn is not None and not closed:
            try:
                res = poll_fn()
                if res is not None:
                    rem, outcomes = res
                    self.apply_outcomes(outcomes, remaining=rem, expected_gen=gen_before)
                    polled = True
            except Exception:  # noqa: BLE001
                polled = False
        with self._lock:
            self._timer = None
            if self._closed:
                return
            try:
                self.reconcile(idle=False)
                # Nur ohne Live-Engine-Poll (Standalone-DiskTier) zeitbasiert verfallen lassen; mit Engine-Poll
                # entscheiden ausschließlich die exakten Job-Ergebnisse (kein Verlust wartender >60s-Writes!).
                if poll_fn is None and not polled:
                    now = time.monotonic()
                    expired = []
                    for k, e in list(self.pending.items()):
                        if now - e.get("queued_at", now) >= self._max_pending_s:
                            has_tmp = any(self.dir.glob(f"{e['file']}.tmp*"))
                            if not has_tmp and not (self.dir / e["file"]).exists():
                                expired.append(k)
                    for k in expired:
                        self.pending.pop(k, None)
                        self.write_failures += 1
            except OSError as err:
                print(f"Prefix-Speicher: Hintergrund-Abgleich fehlgeschlagen ({err})", flush=True)
            finally:
                if not self._closed and self.pending:
                    self._schedule_reconcile_locked()

    def close(self):
        with self._lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._owner_fd is not None:
                try:
                    os.close(self._owner_fd)
                except OSError:
                    pass
                self._owner_fd = None

    def path(self, k: str) -> str:
        with self._lock:
            return str(self.dir / self.entries[k]["file"]) if k in self.entries else str(self.dir / f"{k}.snap")

    def has_or_pending(self, k: str) -> bool:
        with self._lock:
            e = self.entries.get(k)
            if e is not None:
                if (self.dir / e["file"]).exists():
                    return True
                # Extern gelöscht (z. B. Watchdog-TTL): veralteten Indexeintrag sofort austragen, damit Spill wieder greift
                self.entries.pop(k, None)
                if self.exclusive:
                    self._save()
            return k in self.pending

    def mark_pending(self, k: str, n: int, mb: int, t: float, job_id: int | None = None):
        with self._lock:
            if not self.exclusive:
                return
            self._pending_gen += 1
            self.pending[k] = {"n": n, "mb": mb, "t": t, "file": f"{k}.snap",
                               "queued_at": time.monotonic(), "job_id": job_id}
            self._schedule_reconcile_locked()

    def reconcile(self, idle: bool = False) -> int:
        """Abgeschlossene Hintergrund-Schreibvorgänge in den Index übernehmen, fehlende Dateien (Watchdog-TTL) aus
        entries austragen; bei idle=True fehlgeschlagene aus pending austragen und in write_failures zählen.
        Gibt die Zahl der als fehlgeschlagen ausgetragenen Pending-Jobs zurück."""
        with self._lock:
            if not self.exclusive:
                self._reload_index_locked()
                return 0
            changed = False
            failed_now = 0
            for k in list(self.entries):
                if not (self.dir / self.entries[k]["file"]).exists():
                    self.entries.pop(k, None)
                    changed = True
            for k in list(self.pending):
                e = self.pending[k]
                if (self.dir / e["file"]).exists():
                    self.pending.pop(k, None)
                    self.entries[k] = {fld: e[fld] for fld in ("n", "mb", "t", "file")}
                    self.writes += 1
                    changed = True
                elif idle:
                    self.pending.pop(k, None)
                    failed_now += 1
            if failed_now:
                self.write_failures += failed_now
            if changed and self.exclusive:
                self._enforce_budget()
                self._save()
            return failed_now

    def _enforce_budget(self):
        while sum(e["mb"] for e in self.entries.values()) > self.budget and len(self.entries) > 1:
            old = min(self.entries, key=lambda x: self.entries[x]["t"])
            (self.dir / self.entries.pop(old)["file"]).unlink(missing_ok=True)

    def has_readonly(self, k: str) -> bool:
        """Strikt lesender Check ohne Index-Mutation oder _save() (für Voice-Attach lookup_readonly)."""
        with self._lock:
            e = self.entries.get(k)
            if e is None:
                return False
            return (self.dir / e["file"]).exists()

    def ready(self, k: str) -> bool:
        with self._lock:
            if not self.exclusive:
                self._reload_index_locked()
            elif k in self.pending and (self.dir / self.pending[k]["file"]).exists():
                self.reconcile(idle=False)
            e = self.entries.get(k)
            if e is None:
                return False
            if (self.dir / e["file"]).exists():
                return True
            self.entries.pop(k, None)
            if self.exclusive:
                self._save()
            return False

    def add(self, k: str, n: int, mb: int, t: float):
        with self._lock:
            if not self.exclusive:
                return
            self.pending.pop(k, None)
            self.entries[k] = {"n": n, "mb": mb, "t": t, "file": f"{k}.snap"}
            self.writes += 1
            self._enforce_budget()
            self._save()

    def touch(self, k: str):
        with self._lock:
            if k in self.entries:
                self.entries[k]["t"] = time.time()
                if self.exclusive:
                    self._save()

    def remove(self, k: str):
        with self._lock:
            self.pending.pop(k, None)
            e = self.entries.pop(k, None)
            if e is not None and self.exclusive:
                (self.dir / e["file"]).unlink(missing_ok=True)
                self._save()

    def _save(self):
        if not self.exclusive:
            return
        self._save_seq += 1
        tmp = self.dir / f"index.json.new.{os.getpid()}.{self._save_seq}"
        tmp.write_text(json.dumps(self.entries))
        os.chmod(tmp, 0o600)
        tmp.replace(self.dir / "index.json")

    def info(self) -> dict:
        with self._lock:
            return {"entries": len(self.entries), "mb": sum(e["mb"] for e in self.entries.values()),
                    "pending": len(self.pending), "loads": self.loads, "writes": self.writes,
                    "write_failures": self.write_failures, "exclusive": self.exclusive, "dir": str(self.dir)}


def session_args(session_ctx: list[int] | None, max_len: int) -> list[str]:
    """TOB-70: --session-contexts für tobu-fnx, nur wenn eine Session kleiner ist als max_len (sonst wie bisher)."""
    ctx = [c if c and c < max_len else 0 for c in (session_ctx or [])]
    return ["--session-contexts", ",".join(map(str, ctx))] if any(ctx) else []


def fingerprint(cmd: list[str], state_id: str = "") -> str:
    """Schlüssel des SSD-Speichers. Mit state_id (tobu-fnx INFO, Hash der zustandsbestimmenden Quellen): Startbefehl
    ohne ausführbare Dateien (Binärdatei, Wrapper) und ohne --mmproj (Bilder werden nicht gespeichert) + Größe/Zeit der
    übrigen genannten Dateien (Modell-Teile, MTP-Kopf, PLE) + state_id – ein neuer Bau mit gleichem Zustand behält den
    Speicher. Ohne state_id (alte Binärdatei): wie bisher über alles, auch die Binärdatei."""
    import hashlib

    h = hashlib.blake2b(digest_size=8)
    if state_id:
        h.update(b"state:" + state_id.encode() + b"\0")
        keep, skip = [], False
        for a in cmd:
            if skip:
                skip = False
                continue
            if a in ("--mmproj", "--session-contexts"):   # Snapshots sind kontextunabhängig (TOB-70)
                skip = True
                continue
            if os.path.isfile(a) and os.access(a, os.X_OK):
                continue
            keep.append(a)
        cmd = keep
    for a in cmd:
        h.update(a.encode() + b"\0")
        for f in [a] + ([str(Path(a).parent / Path(a).name.replace("-00001-of-", f"-{i:05d}-of-"))
                         for i in range(2, 10)] if "-00001-of-" in a else []):
            if os.path.isfile(f):
                st = os.stat(f)
                h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


class PrefixStore:
    """Prefix-Speicher (E3): Zustände nur an Rasterpunkten des Prompt-Prefills (Vielfache von GRID), festgehalten im
    selben Durchgang (tobu-fnx SYNCCP = Gufo SyncThrough); nie Zustände aus dem Decode (Decode rechnet mit anderen
    Kernels als der Prefill – Fortsetzen des lebenden Zustands ist nicht bitgleich zum Kaltstart, gemessen). Ein
    Treffer rechnet ab dem Rasterpunkt wie ein Kaltstart -> Ausgabe hängt nur vom Prompt ab.

    GRID (TOBU_FNX_GRID, Standard 4 = Kompressionsfaktor der Attention): Snapshots an Vielfachen von 4 sind bitgleich
    zum Kaltstart (Logits + Tokens, ctx-8k, Grenzen 4100…8700), beliebige Grenzen nicht (8701, 8703, 4359). Feines
    Raster = ein Agenten-Zug rechnet nur seinen neuen Teil (höchstens GRID-1 Tokens mehr) statt bis zu 1023.
    Schlüssel: Hash des ganzen Präfixes je Eintrag; LRU nach MiB-Budget."""

    MAX_SESSIONS = 1024
    MAX_PD_KEYS = 4096

    @staticmethod
    def _calc_pd_budget(budget_mb: int) -> int:
        if budget_mb <= 0:
            return 0
        raw = os.environ.get("TOBU_FNX_POSTDECODE_MB", "").strip()
        if raw:
            try:
                v = int(raw)
                if v > 0:
                    return min(budget_mb, v)
            except ValueError:
                pass
        return max(1, budget_mb // 4)

    @staticmethod
    def _calc_msg_budget(budget_mb: int) -> int:
        if budget_mb <= 0:
            return 0
        raw = os.environ.get("TOBU_FNX_MSG_CP_MB", "").strip()
        if raw:
            try:
                v = int(raw)
                if v > 0:
                    return min(budget_mb, v)
            except ValueError:
                pass
        return max(1, budget_mb // 4)

    def __init__(self, proc: "FnxProc", budget_mb: int, disk: DiskTier | None = None,
                 supports_persist_seq: bool = False):
        from collections import OrderedDict
        self.p, self.budget, self.disk = proc, budget_mb, disk
        self.pd_budget = self._calc_pd_budget(budget_mb)
        self.msg_budget = self._calc_msg_budget(budget_mb)
        self.supports_persist_seq = bool(supports_persist_seq)
        self.entries: dict[bytes, dict] = {}     # key -> {n, slot, mb, t, [pd], [msg]}
        self.pinned: set[bytes] = set()          # während Compaction vor Verdrängung geschützte System+Tools-Schlüssel
        self.auto_pinned: OrderedDict[bytes, int] = OrderedDict()      # Opt-in PIN_SYS_MB: key -> mb (LRU)
        self.auto_pinned_ts: dict[bytes, float] = {}                   # Opt-in PIN_SYS_MB: key -> letzter Treffer (monotonic)
        self._pin_lock = threading.Lock()                              # Blatt-Sperre für nebenläufig lesendes info()/metrics
        self.sess_keys: OrderedDict[str, set[bytes]] = OrderedDict()   # Sitzung -> gespeicherte Präfix-Schlüssel (LRU)
        self.sess_sys: OrderedDict[str, bytes] = OrderedDict()         # Sitzung -> System+Tools-Schlüssel (LRU)
        self.pd_keys: OrderedDict[bytes, None] = OrderedDict()         # Schlüssel von Post-Decode-Checkpoints (für Trefferzähler)
        self.msg_keys: OrderedDict[bytes, None] = OrderedDict()        # Schlüssel von MSG_CP-Checkpoints (für Trefferzähler)
        self.next_slot, self.clock, self.pd_clock, self.msg_clock = 1, 0, 0, 0
        self.hits = self.misses = self.pd_hits = self.msg_hits = self.auto_pinned_hits = 0
        self.persist_declined = self.persist_oversize = self.persist_dropped = self.persist_errors = 0
        self.last_persist_hot: dict = {}

    def _touch_session(self, session_id: str, k: bytes | None = None, is_sys: bool = False) -> None:
        if session_id in self.sess_keys:
            self.sess_keys.move_to_end(session_id)
        else:
            self.sess_keys[session_id] = set()
            while len(self.sess_keys) > self.MAX_SESSIONS:
                old_sid, _ = self.sess_keys.popitem(last=False)
                self.sess_sys.pop(old_sid, None)
        if k is not None:
            self.sess_keys[session_id].add(k)
        if is_sys and k is not None:
            self.sess_sys[session_id] = k
            self.sess_sys.move_to_end(session_id)
            while len(self.sess_sys) > self.MAX_SESSIONS:
                self.sess_sys.popitem(last=False)

    def _prune_auto_pinned(self, now: float | None = None) -> None:
        """Nur unter Engine-self.lock aufrufen (_touch_auto_pin / _evict); nie aus info() oder /tobu/metrics."""
        if not self.auto_pinned:
            return
        ttl = pin_sys_ttl_s()
        t_now = time.monotonic() if now is None else now
        with self._pin_lock:
            for ak in list(self.auto_pinned):
                if ak not in self.entries or (ttl > 0 and (t_now - self.auto_pinned_ts.get(ak, t_now)) > ttl):
                    self.auto_pinned.pop(ak, None)
                    self.auto_pinned_ts.pop(ak, None)

    def _touch_auto_pin(self, k: bytes, mb: int, pin_mb: int | None = None) -> None:
        req_mb = pin_sys_mb() if pin_mb is None else pin_mb
        cap = min(req_mb, max(0, self.budget // 4))
        if cap <= 0 or mb <= 0 or mb > cap or k not in self.entries:
            return
        now = time.monotonic()
        self._prune_auto_pinned(now)
        with self._pin_lock:
            self.auto_pinned[k] = mb
            self.auto_pinned_ts[k] = now
            self.auto_pinned.move_to_end(k)
            while sum(self.auto_pinned.values()) > cap and self.auto_pinned:
                old_k, _ = self.auto_pinned.popitem(last=False)
                self.auto_pinned_ts.pop(old_k, None)

    def auto_pinned_stats(self) -> tuple[int, int]:
        """Rein lesender Schnappschuss (Anzahl, MiB) aktiver Auto-Pins ohne Mutation (sicher für info() & /tobu/metrics)."""
        if not self.auto_pinned:
            return 0, 0
        ttl = pin_sys_ttl_s()
        now = time.monotonic()
        with self._pin_lock:
            items = [(k, mb, self.auto_pinned_ts.get(k, now)) for k, mb in self.auto_pinned.items()]
        cnt = 0
        total_mb = 0
        for k, mb, ts in items:
            if k in self.entries and (ttl <= 0 or (now - ts) <= ttl):
                cnt += 1
                total_mb += mb
        return cnt, total_mb

    def _entries_values(self) -> list[dict]:
        for _ in range(4):
            try:
                return list(self.entries.values())
            except RuntimeError:
                continue
        return []

    @staticmethod
    def key(ids, n: int, vision: list | None = None) -> bytes:
        """Hash des Präfixes ids[:n]. TOB-37 Phase 5: alle Bild-Tokens haben dieselbe Id – Bilder, die vor n beginnen,
        gehen mit Inhalt (sha), Raster und Lage in den Schlüssel ein; ohne solche Bilder ist er gleich wie für Text."""
        import hashlib

        h = hashlib.blake2b(np.asarray(ids[:n], dtype=np.int32).tobytes(), digest_size=16)
        imgs = [(img, off) for img, off in vision or [] if off < n]
        if imgs:
            # Version der Bild-Snapshots: v2 = Stückgrenzen auf Rasterpunkten + volles Layout nach LOAD (Fix 20.11.);
            # Snapshots älterer Rechenwege passen nie (sonst warm != kalt). Text-Schlüssel bleiben unverändert.
            h.update(f"|imgv{IMG_SNAP_VERSION}".encode())
        for img, off in imgs:
            h.update(f"|img:{off}:{img.gh}x{img.gw}:{img.detail}:{img.sha}".encode())
        return h.digest()

    @staticmethod
    def inside_image(n: int, vision: list | None) -> bool:
        return any(off < n < off + img.tokens for img, off in vision or [])

    def lookup(self, ids: list[int], vision: list | None = None, count_pd: bool = True) -> tuple[int, int | str | None]:
        """Längster gespeicherter Rasterpunkt g < len(ids), dessen Präfix passt -> (g, slot) oder (0, None).
        Frisch gehalten (LRU) werden alle passenden Einträge, nicht nur der benutzte: der Snapshot vor der ersten
        Nutzernachricht (System + Werkzeuge) ist Präfix jedes Agenten-Zugs und wird erst nach einer Kompaktierung
        gebraucht – ohne das fiele er im langen Gespräch als ältester Eintrag heraus."""
        best = None
        best_key: bytes | None = None
        ns = {e["n"] for e in self.entries.values() if e["n"] < len(ids)}
        if self.disk is not None:
            if hasattr(self.disk, "reconcile"):
                self.disk.reconcile(idle=False)
            dlock = getattr(self.disk, "_lock", None)
            if dlock is not None:
                with dlock:
                    ns |= {e["n"] for e in self.disk.entries.values() if e["n"] < len(ids)}
            else:
                ns |= {e["n"] for e in self.disk.entries.values() if e["n"] < len(ids)}
        for n in sorted(ns, reverse=True):
            if self.inside_image(n, vision):
                continue
            k = self.key(ids, n, vision)
            e = self.entries.get(k)
            if e is not None:
                if not e.get("pd") and not e.get("msg"):
                    self.clock += 1
                    e["t"] = self.clock
                    if k in self.auto_pinned:
                        with self._pin_lock:
                            if k in self.auto_pinned:
                                self.auto_pinned.move_to_end(k)
                                self.auto_pinned_ts[k] = time.monotonic()
                if best is None:
                    best = e
                    best_key = k
            elif best is None and self.disk is not None and self.disk.ready(k.hex()):
                best = {"n": n, "file": k.hex()}       # SSD: nur wenn kein längerer RAM-Treffer
                best_key = k
        if best is not None and "file" in best:
            self.hits += 1
            if count_pd:
                if best_key in self.pd_keys:
                    self.pd_hits += 1
                if best_key in self.msg_keys:
                    self.msg_hits += 1
            self.disk.touch(best["file"])
            return best["n"], self.disk.path(best["file"])
        if best is not None:
            self.clock += 1
            best["t"] = self.clock            # der benutzte Eintrag zuletzt (promotet auch kalte PD/MSG-Einträge)
            if count_pd:
                if best.get("pd"):
                    best["pd"] = False
                if best.get("msg"):
                    best["msg"] = False
                if best_key in self.pd_keys:
                    self.pd_hits += 1
                if best_key in self.msg_keys:
                    self.msg_hits += 1
                if best_key in self.auto_pinned:
                    self.auto_pinned_hits += 1
                    with self._pin_lock:
                        if best_key in self.auto_pinned:
                            self.auto_pinned.move_to_end(best_key)
                            self.auto_pinned_ts[best_key] = time.monotonic()
            self.hits += 1
            return best["n"], best["slot"]
        self.misses += 1
        return 0, None

    def lookup_readonly(self, ids: list[int], vision: list | None = None) -> tuple[int, int | str | None]:
        """Rein lesender Prefix-Lookup ohne LRU-/Treffer-/disk.touch()-Mutation (für Voice-Attach)."""
        if not ids:
            return 0, None
        ns = {e["n"] for e in self._entries_values() if e["n"] < len(ids)}
        if self.disk is not None:
            dlock = getattr(self.disk, "_lock", None)
            if dlock is not None:
                with dlock:
                    ns |= {e["n"] for e in self.disk.entries.values() if e["n"] < len(ids)}
            else:
                ns |= {e["n"] for e in self.disk.entries.values() if e["n"] < len(ids)}
        for n in sorted(ns, reverse=True):
            if self.inside_image(n, vision):
                continue
            k = self.key(ids, n, vision)
            e = self.entries.get(k)
            if e is not None:
                return n, e["slot"]
            if self.disk is not None:
                has_fn = getattr(self.disk, "has_readonly", None) or self.disk.ready
                if has_fn(k.hex()):
                    return n, self.disk.path(k.hex())
        return 0, None

    def peek_source(self, ids: list[int], vision: list | None = None) -> tuple[int, str]:
        """Rein lesender Cache-Check ohne LRU-/Treffer-Mutation: liefert (cached_tokens, 'ram'|'ssd'|'miss')."""
        n, snap = self.lookup_readonly(ids, vision)
        if snap is None:
            return 0, "miss"
        return n, ("ssd" if isinstance(snap, str) else "ram")

    def drop_point(self, ids: list[int], n: int, vision: list | None = None):
        """Eintrag (RAM und SSD) eines Rasterpunkts entfernen, z. B. wenn die Engine ihn abweist."""
        k = self.key(ids, n, vision)
        e = self.entries.pop(k, None)
        self.pinned.discard(k)
        with self._pin_lock:
            self.auto_pinned.pop(k, None)
            self.auto_pinned_ts.pop(k, None)
        self.pd_keys.pop(k, None)
        self.msg_keys.pop(k, None)
        if e is not None and "slot" in e:
            self.p.call(DROP, e["slot"])
        if self.disk is not None:
            self.disk.remove(k.hex())

    def plan(self, ids: list[int], start: int, marks: list[int], vision: list | None = None) -> list[int]:
        """Neue Rasterpunkte (> start, < len(ids)): je Marke (z. B. erste Nutzernachricht, Prompt-Ende) der letzte
        Rasterpunkt davor, der noch nicht gespeichert ist (nie mitten in einem Bild)."""
        pts = set()
        for m in marks:
            g = (min(m, len(ids) - 1) // GRID) * GRID
            while g > start and self.inside_image(g, vision):
                g -= GRID
            if g > start and self.key(ids, g, vision) not in self.entries:
                pts.add(g)
        return sorted(pts)

    def new_slot(self) -> int:
        self.next_slot += 1
        return self.next_slot

    def add(self, ids: list[int], points: list[int], slots: list[int], mbs: list[int], vision: list | None = None,
            session_id: str | None = None, sys_n: int = 0, postdecode: bool = False,
            sys_marks: list[int] | None = None, cold_points: set[int] | None = None):
        new_cold: set[bytes] = set()
        pin_mb = 0 if postdecode else pin_sys_mb()
        smarks: list[int] = []
        if pin_mb > 0:
            smarks = [m for m in (sys_marks or ()) if m > 0]
            if sys_n > 0:
                smarks.append(sys_n)
        for g, sl, mb in zip(points, slots, mbs):
            if mb <= 0:
                continue
            k = self.key(ids, g, vision)
            is_msg_cold = bool(cold_points and g in cold_points and not postdecode)
            if k in self.entries:   # paralleler Prefill hat denselben Punkt schon gespeichert
                self.p.call(DROP, sl)
            elif postdecode:
                # LRU-kalt einfuegen (t < 0): wird bei normalem Cache-Druck zuerst verdraengt,
                # bis ein echter Folgeturn trifft und den Eintrag heiss promotet.
                self.pd_clock += 1
                self.entries[k] = {"n": g, "slot": sl, "mb": mb, "t": self.pd_clock - (1 << 30), "pd": True}
                new_cold.add(k)
                self.pd_keys[k] = None
                self.pd_keys.move_to_end(k)
                while len(self.pd_keys) > self.MAX_PD_KEYS:
                    self.pd_keys.popitem(last=False)
            elif is_msg_cold:
                # MSG_CP-Zwischenpunkte ebenfalls LRU-kalt (t < 0) und ohne SSD-Spill bis zum echten Treffer.
                self.msg_clock += 1
                self.entries[k] = {"n": g, "slot": sl, "mb": mb, "t": self.msg_clock - (1 << 30), "msg": True}
                new_cold.add(k)
                self.msg_keys[k] = None
                self.msg_keys.move_to_end(k)
                while len(self.msg_keys) > self.MAX_PD_KEYS:
                    self.msg_keys.popitem(last=False)
            else:
                self.clock += 1
                self.entries[k] = {"n": g, "slot": sl, "mb": mb, "t": self.clock}
            if session_id:
                is_sys = sys_n > 0 and abs(g - sys_n) <= GRID
                self._touch_session(session_id, k, is_sys=is_sys)
            if pin_mb > 0 and not is_msg_cold and any(abs(g - m) <= GRID for m in smarks):
                self._touch_auto_pin(k, self.entries[k]["mb"], pin_mb=pin_mb)
        self._evict(protect=new_cold if new_cold else None)

    def _evict_one(self, k: bytes, retry_ms: int) -> None:
        e = self.entries.pop(k)
        self.pinned.discard(k)
        with self._pin_lock:
            self.auto_pinned.pop(k, None)
            self.auto_pinned_ts.pop(k, None)
        if not e.get("msg"):
            st = self.persist_status(k, e)       # vor dem Verwerfen auf die SSD (falls an und groß genug)
            if st == "declined":
                if retry_ms > 0:
                    try:
                        rem = self.p.call(PERSIST_WAIT, retry_ms)[0]
                        if hasattr(self.disk, "reconcile"):
                            self.disk.reconcile(idle=(rem == 0))
                        st = self.persist_status(k, e)
                    except FnxError:
                        pass
                if st == "declined":
                    self.persist_dropped += 1
                    print(f"Prefix-Speicher: SSD-Spill abgelehnt (-3, Queue/Budget voll), Eintrag verworfen "
                          f"(gesamt {self.persist_dropped})", flush=True)
            elif st == "oversize":
                self.persist_dropped += 1
        self.p.call(DROP, e["slot"])

    def _evict(self, protect: set[bytes] | None = None):
        # Standard 0 ms im Live-Pfad (kein Inline-Stall auf der gemeinsamen IPC-Leitung); optional per Env > 0.
        retry_ms = max(0, int(os.environ.get("TOBU_FNX_EVICT_RETRY_MS", "0")))
        if self.auto_pinned:
            self._prune_auto_pinned()
        # 1a. Separates RAM-Limit fuer noch ungetroffene Post-Decode-Checkpoints (Default 25 % des RAM-Budgets)
        if self.pd_budget > 0:
            while sum(e["mb"] for e in self.entries.values() if e.get("pd")) > self.pd_budget:
                pd_cand = [k for k, e in self.entries.items() if e.get("pd") and (not protect or k not in protect)]
                if not pd_cand:
                    pd_cand = [k for k, e in self.entries.items() if e.get("pd")]
                if not pd_cand:
                    break
                k = min(pd_cand, key=lambda x: self.entries[x]["t"])
                self._evict_one(k, retry_ms)
        # 1b. Separates RAM-Limit fuer noch ungetroffene MSG_CP-Zwischenpunkte (Default 25 % des RAM-Budgets)
        if self.msg_budget > 0:
            while sum(e["mb"] for e in self.entries.values() if e.get("msg")) > self.msg_budget:
                msg_cand = [k for k, e in self.entries.items() if e.get("msg") and (not protect or k not in protect)]
                if not msg_cand:
                    msg_cand = [k for k, e in self.entries.items() if e.get("msg")]
                if not msg_cand:
                    break
                k = min(msg_cand, key=lambda x: self.entries[x]["t"])
                self._evict_one(k, retry_ms)
        # 2. Gesamtbudget: ungetroffene PD/MSG-Eintraege (t < 0) fallen bei normalem Druck zuerst heraus
        while sum(e["mb"] for e in self.entries.values()) > self.budget and (len(self.entries) > 1 or self.disk is not None):
            over = [k for k in self.entries if self.entries[k]["mb"] > self.budget] if self.disk is not None else []
            cand = (over
                    or [k for k in self.entries if k not in self.pinned and k not in self.auto_pinned
                        and (not protect or k not in protect)]
                    or [k for k in self.entries if k not in self.pinned and k not in self.auto_pinned]
                    or [k for k in self.entries if k not in self.pinned]
                    or list(self.entries))
            k = min(cand, key=lambda x: self.entries[x]["t"])
            self._evict_one(k, retry_ms)

    def on_compaction(self, session_id: str, phase: str) -> dict:
        """tobu-link compaction:start|done: bei start System+Tools im RAM festpinnen (überlebt Zusammenfassung),
        bei done alte Gesprächs-Checkpoints (> System+Tools) der Sitzung sofort freigeben."""
        sys_k = self.sess_sys.get(session_id)
        pinned, dropped = False, 0
        if sys_k is not None and sys_k in self.entries:
            self.clock += 1
            self.entries[sys_k]["t"] = self.clock
            if phase == "start":
                self.pinned.add(sys_k)
                pinned = True
            else:
                self.pinned.discard(sys_k)
        if phase == "done":
            sys_n = self.entries[sys_k]["n"] if sys_k in self.entries else 0
            keys = self.sess_keys.get(session_id)
            if keys:
                for k in list(keys):
                    if k == sys_k:
                        continue
                    e = self.entries.get(k)
                    if e is not None and (sys_n == 0 or e["n"] > sys_n):
                        self.entries.pop(k, None)
                        self.pinned.discard(k)
                        self.p.call(DROP, e["slot"])
                        dropped += 1
                    keys.discard(k)
        return {"pinned": pinned, "dropped": dropped}

    def _proc_call(self, cmd: int, *data: int, deadline: float | None = None):
        if deadline is not None:
            try:
                return self.p.call(cmd, *data, deadline=deadline)
            except TypeError:
                return self.p.call(cmd, *data)
        return self.p.call(cmd, *data)

    def _parse_persist_wait(self, r: list[int]) -> tuple[int, list[tuple[int, int]]]:
        rem = int(r[0]) if r else 0
        outcomes: list[tuple[int, int]] = []
        if len(r) >= 3:
            n_done = max(0, int(r[2]))
            pos = 3
            for _ in range(n_done):
                if pos + 2 >= len(r):
                    break
                seq = (r[pos] & 0xffffffff) | ((r[pos + 1] & 0xffffffff) << 32)
                outcomes.append((seq, int(r[pos + 2])))
                pos += 3
        return rem, outcomes

    def _poll_persist(self, timeout_ms: int = 0, deadline: float | None = None) -> tuple[int, list[tuple[int, int]]]:
        if self.supports_persist_seq:
            r = self._proc_call(PERSIST_WAIT, timeout_ms, 1, deadline=deadline)
        else:
            r = self._proc_call(PERSIST_WAIT, timeout_ms, deadline=deadline)
        return self._parse_persist_wait(r)

    def poll_persist_nonblocking(self) -> tuple[int, list[tuple[int, int]]] | None:
        """Nicht-blockierender Abruf für DiskTier._bg_reconcile: gibt None zurück, wenn die Leitung belegt ist."""
        if getattr(self.p, "_broken", False) or getattr(self.p, "closing", False):
            return None
        if not self.p.lock.acquire(timeout=0.05):
            return None
        try:
            return self._poll_persist(0, deadline=time.monotonic() + 1.0)
        except FnxError:
            return None
        finally:
            self.p.lock.release()

    def persist_status(self, k: bytes, e: dict, deadline: float | None = None) -> str:
        """RAM-Eintrag nicht-blockierend auf die SSD einreihen: 'ok' | 'skipped' | 'declined' | 'oversize' | 'error'."""
        d = self.disk
        if d is None or e["n"] < d.min_n or not getattr(d, "exclusive", True):
            return "skipped"
        if getattr(d, "pending", None):
            try:
                rem, outcomes = self._poll_persist(0, deadline=deadline)
                if hasattr(d, "apply_outcomes"):
                    d.apply_outcomes(outcomes, remaining=rem)
                else:
                    d.reconcile(idle=(rem == 0))
            except FnxError:
                d.reconcile(idle=False)
        kh = k.hex()
        if d.has_or_pending(kh) if hasattr(d, "has_or_pending") else (kh in d.entries):
            return "skipped"
        try:
            r = self._proc_call(PERSIST, e["slot"], *_words(d.path(kh)), deadline=deadline)
            mb = r[0]
            job_id = ((r[1] & 0xffffffff) | ((r[2] & 0xffffffff) << 32)) if len(r) >= 3 else None
        except FnxError as err:
            s = str(err)
            if "Status -4" in s:
                self.persist_oversize += 1
                print(f"Prefix-Speicher: Eintrag größer als Schreib-Budget (-4), übersprungen "
                      f"(gesamt {self.persist_oversize})", flush=True)
                return "oversize"
            if "Status -3" in s:
                self.persist_declined += 1
                return "declined"
            self.persist_errors += 1
            print(f"Prefix-Speicher: SSD-Schreiben fehlgeschlagen ({err})", flush=True)
            return "error"
        if hasattr(d, "mark_pending"):
            try:
                d.mark_pending(kh, e["n"], mb, time.time(), job_id=job_id)
            except TypeError:
                d.mark_pending(kh, e["n"], mb, time.time())
            d.reconcile(idle=False)
        else:
            d.add(kh, e["n"], mb, time.time())
        return "ok"

    def persist(self, k: bytes, e: dict) -> bool:
        """Kompatibilitäts-Hülle: True genau dann, wenn der Eintrag eingereiht/gespeichert wurde."""
        return self.persist_status(k, e) == "ok"

    def persist_hot(self, budget_s: float = 20.0) -> int:
        """Beim Stopp: jüngste RAM-Einträge innerhalb einer einzigen Frist auf die SSD, abgelehnte (-3) bei freiem
        Platz nochmals versuchen; getrennte Zähler für abgeschlossen / abgelehnt / oversize / unfertig / fehlgeschlagen /
        übersprungen (Frist)."""
        if self.disk is None or not getattr(self.disk, "exclusive", True):
            self.last_persist_hot = {
                "completed": 0, "accepted": 0, "declined": 0, "oversize": 0,
                "unfinished": 0, "failed": 0, "skipped_budget": 0, "lock_timeout": False,
            }
            return 0
        deadline = time.monotonic() + max(0.0, float(budget_s))
        if hasattr(self.disk, "reconcile"):
            self.disk.reconcile(idle=False)
        writes_before = self.disk.writes
        fails_before = getattr(self.disk, "write_failures", 0)
        errs_before = self.persist_errors
        accepted = 0
        oversize = 0
        skipped_budget = 0
        declined_items: list[tuple[bytes, dict]] = []
        items = sorted(self.entries.items(), key=lambda kv: -kv[1]["t"])
        for idx, (k, e) in enumerate(items):
            if time.monotonic() >= deadline:
                skipped_budget = sum(1 for _, ee in items[idx:] if ee["n"] >= self.disk.min_n)
                break
            st = self.persist_status(k, e, deadline=deadline)
            if st == "ok":
                accepted += 1
            elif st == "declined":
                declined_items.append((k, e))
            elif st == "oversize":
                oversize += 1
            elif st == "error" and getattr(self.p, "_broken", False):
                skipped_budget = sum(1 for _, ee in items[idx + 1:] if ee["n"] >= self.disk.min_n)
                break
        # Abgelehnte Einträge (-3) innerhalb der verbleibenden Frist nochmals probieren, sobald Schreiber Platz frei machen
        while declined_items and time.monotonic() < deadline and not getattr(self.p, "_broken", False):
            wait_ms = min(500, max(1, int((deadline - time.monotonic()) * 1000)))
            try:
                rem, outcomes = self._poll_persist(wait_ms, deadline=deadline)
            except FnxError:
                break
            if hasattr(self.disk, "apply_outcomes"):
                self.disk.apply_outcomes(outcomes, remaining=rem)
            elif hasattr(self.disk, "reconcile"):
                self.disk.reconcile(idle=(rem == 0))
            still_declined: list[tuple[bytes, dict]] = []
            progressed = False
            for k, e in declined_items:
                if time.monotonic() >= deadline or getattr(self.p, "_broken", False):
                    still_declined.append((k, e))
                    continue
                st = self.persist_status(k, e, deadline=deadline)
                if st == "ok":
                    accepted += 1
                    progressed = True
                elif st == "declined":
                    still_declined.append((k, e))
                elif st == "oversize":
                    oversize += 1
            declined_items = still_declined
            if rem == 0 and not progressed:
                break
        rem_ms = max(0, int((deadline - time.monotonic()) * 1000))
        unfinished = 0
        if not getattr(self.p, "_broken", False):
            try:
                rem, outcomes = self._poll_persist(rem_ms, deadline=deadline + 0.05)
                if hasattr(self.disk, "apply_outcomes"):
                    self.disk.apply_outcomes(outcomes, remaining=rem)
                elif hasattr(self.disk, "reconcile"):
                    self.disk.reconcile(idle=(rem == 0))
                unfinished = max(int(rem), len(getattr(self.disk, "pending", ())))
            except FnxError:
                if hasattr(self.disk, "reconcile"):
                    self.disk.reconcile(idle=False)
                unfinished = len(getattr(self.disk, "pending", ()))
        else:
            if hasattr(self.disk, "reconcile"):
                self.disk.reconcile(idle=False)
            unfinished = len(getattr(self.disk, "pending", ()))
        completed = max(0, self.disk.writes - writes_before)
        failed = max(0, getattr(self.disk, "write_failures", 0) - fails_before) + max(0, self.persist_errors - errs_before)
        self.last_persist_hot = {
            "completed": completed,
            "accepted": accepted,
            "declined": len(declined_items),
            "oversize": oversize,
            "unfinished": unfinished,
            "failed": failed,
            "skipped_budget": skipped_budget,
            "lock_timeout": False,
        }
        return completed

    def clear(self):
        for e in self.entries.values():
            self.p.call(DROP, e["slot"])
        self.entries.clear()
        self.pinned.clear()
        with self._pin_lock:
            self.auto_pinned.clear()
            self.auto_pinned_ts.clear()
        self.sess_keys.clear()
        self.sess_sys.clear()
        self.pd_keys.clear()
        self.msg_keys.clear()

    def info(self) -> dict:
        vals = self._entries_values()
        ap_n, ap_mb = self.auto_pinned_stats()
        return {"entries": len(vals), "mb": sum(e["mb"] for e in vals),
                "hits": self.hits, "misses": self.misses, "grid": GRID,
                "pd_hits": self.pd_hits,
                "pd_mb": sum(e["mb"] for e in vals if e.get("pd")),
                "pd_budget": self.pd_budget,
                "msg_hits": self.msg_hits,
                "msg_mb": sum(e["mb"] for e in vals if e.get("msg")),
                "msg_budget": self.msg_budget,
                "auto_pinned": ap_n, "auto_pinned_mb": ap_mb,
                "auto_pinned_hits": self.auto_pinned_hits,
                "persist_declined": self.persist_declined, "persist_oversize": self.persist_oversize,
                "persist_dropped": self.persist_dropped, "persist_errors": self.persist_errors,
                **({"disk": self.disk.info()} if self.disk is not None else {})}


class _FreeSlots:
    """Freie Slots (Ersatz für queue.Queue, TOB-70): kleine Sessions (eigener, kleiner Kontext für den Vorrang-Slot)
    bekommen nur Vorrang-Anfragen. Vorrang nimmt zuerst einen kleinen Slot, sonst einen großen; normale Anfragen nur
    große. qsize() = alle freien Slots (Belegung für Prefill-Stücke/Kennzahlen wie bisher)."""

    def __init__(self, small=(), loop=()):
        self.small = frozenset(small)
        self.loop = frozenset(loop)               # Looped-Adapter: Slots nur für Anfragen mit T ≥ 2 (und nur die)
        self.cv = threading.Condition()
        self.items: list[int] = []

    def put(self, k: int) -> None:
        with self.cv:
            self.items.append(k)
            self.cv.notify_all()

    def _pick(self, prio: bool, prefer: int | None = None, loop: bool = False):
        if loop or self.loop:
            if loop:                               # T ≥ 2: nur Looped-Slots, Affinität innerhalb
                if prefer in self.loop and prefer in self.items:
                    return prefer
                return next((k for k in self.items if k in self.loop), None)
            if prefer in self.loop:
                prefer = None
            items = [k for k in self.items if k not in self.loop]
        else:
            items = self.items
        return self._pick_from(items, prio, prefer)

    def _pick_from(self, items: list[int], prio: bool, prefer: int | None):
        if prefer is not None and prefer in items and (prefer in self.small) == (
                prio and any(k in self.small for k in items)):
            # TOB-80: Affinität (derselbe Client/Chat wie zuletzt). Korrektur 2: Vorrang nimmt dafür nie einen großen
            # Slot, solange ein kleiner frei ist – sonst fehlt der großen Slot einer normalen Anfrage, die die Zulassung
            # schon gestartet hat, und sie hängt in get() (Pool-Thread blockiert)
            return prefer
        if prio:
            for k in items:
                if k in self.small:
                    return k
        for k in items:
            if k not in self.small:
                return k
        return None

    def get(self, prio: bool = False, prefer: int | None = None, loop: bool = False) -> int:
        with self.cv:
            while (k := self._pick(prio, prefer, loop)) is None:
                self.cv.wait()
            self.items.remove(k)
            return k

    def try_get_normal(self, prefer: int | None = None, timeout: float | None = None) -> int | None:
        """Non-blocking (or bounded-wait if timeout > 0) acquire of a free normal (non-small, non-loop) slot."""
        with self.cv:
            k = self._pick(prio=False, prefer=prefer, loop=False)
            if k is None and timeout is not None and timeout > 0:
                deadline = time.monotonic() + timeout
                while (k := self._pick(prio=False, prefer=prefer, loop=False)) is None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self.cv.wait(timeout=rem)
            if k is None:
                return None
            self.items.remove(k)
            return k

    def qsize(self) -> int:
        with self.cv:
            return len(self.items)


class LiveAttachNotCachedError(RuntimeError):
    """Geworfen, wenn hello.attach keinen Prefix-Cache-Treffer hat oder das Delta zu groß für Fast-Attach ist."""

    code = "attach_not_cached"

    def __init__(self, message: str, cached_tokens: int = 0, delta_tokens: int = 0):
        super().__init__(message)
        self.cached_tokens = int(cached_tokens)
        self.delta_tokens = int(delta_tokens)


class FlashNextEngine:
    def __init__(self, gguf: str, exe: str = "", mtp: str = "", max_len: int = 65536, kmax: int = 8, sessions: int = 1,
                 session_ctx: list[int] | None = None, dflash: str = ""):
        import gguf_read as G

        h = G.read_header(gguf)
        self.hf_tok = G.tokenizer(h)
        self.template = h.meta.get("tokenizer.chat_template")
        self.is_qwen4_35b = (
            h.meta.get("qwen4exp.embedding_length") == 2048
            and h.meta.get("qwen4exp.block_count") in (40, 41)
        )
        if not exe:
            env_exe = os.environ.get("TOBU_Q4_35B" if self.is_qwen4_35b else "TOBU_FNX") or os.environ.get("TOBU_FNX")
            if env_exe:
                exe = env_exe
            elif self.is_qwen4_35b:
                q4_bin = ROOT / "engine" / "build" / "tobu-q4-35b"
                runner = ROOT / "scripts" / "run-fnx.sh"
                exe = f"{runner} {q4_bin if q4_bin.exists() else ROOT / 'engine/build/tobu-fnx'}"
            else:
                exe = f"{ROOT}/scripts/run-fnx.sh {ROOT}/engine/build/tobu-fnx"
        ple = os.environ.get("TOBU_FNX_PLE", "")      # TOB-40: N-Gramm-Tabelle aus eigener GGUF (engram)
        mmproj = os.environ.get("TOBU_FNX_MMPROJ", "")  # TOB-37: Vision-Turm (lazy: GPU erst beim ersten Bild)
        cmd = shlex.split(exe) + ["--model", gguf, "--context", str(max_len), "--sessions", str(max(1, sessions))] + \
            session_args(session_ctx, max_len) + \
            (["--mtp", mtp] if mtp else []) + (["--ple", ple] if ple else []) + (["--mmproj", mmproj] if mmproj else []) + \
            (["--dflash", dflash] if dflash else [])
        self._attach(cmd, max_len, kmax, sessions=max(1, sessions), session_ctx=session_ctx)

    @classmethod
    def from_proc(cls, cmd: list[str], hf_tok=None, template: str | None = None, max_len: int = 65536,
                  kmax: int = 8, stderr=None, sessions: int = 1,
                  session_ctx: list[int] | None = None) -> "FlashNextEngine":
        """Naht für Tests ohne GGUF/GPU (test_fnx_adapter.py): Kindprozess `cmd` direkt starten (z. B. die
        Attrappe fixtures/fake_fnx.py), Tokenizer und Chat-Vorlage fertig übergeben statt aus dem GGUF-Kopf lesen.
        Sonst wie der normale Konstruktor (INFO, max_len, MTP, Name)."""
        fe = cls.__new__(cls)
        fe.hf_tok, fe.template = hf_tok, template
        fe._attach(cmd + session_args(session_ctx, max_len), max_len, kmax, stderr, sessions=max(1, sessions),
                   session_ctx=session_ctx)
        return fe

    def _attach(self, cmd: list[str], max_len: int, kmax: int, stderr=None, sessions: int = 1,
                session_ctx: list[int] | None = None):
        self.proc = FnxProc(cmd, stderr=stderr)
        info = self.proc.call(INFO)
        self.vocab, ctx, has_mtp, self.eos, _ = info[:5]
        # Zustands-Kennung (neuere tobu-fnx): 16 Bytes -> hex; alte Binärdatei: leer (Fingerabdruck wie bisher)
        self.state_id = struct.pack("<4i", *info[5:9]).hex() if len(info) >= 9 else ""
        # Capabilities aus INFO[9..11]: bit0 = scoped CORPUS_DROP(-2, scope), bit1 = per-job PERSIST seq/outcomes,
        # bit3 = EFFECTIVE_CONFIG (cmd 27, aufgelöste Laufzeit-Konfiguration als JSON)
        self.caps = int(info[9]) if len(info) >= 10 else 0
        self.supports_scoped_drop = bool(self.caps & 1)
        self.supports_persist_seq = bool(self.caps & 2)
        self.supports_effective_config = bool(self.caps & 8)
        self.snap_hdr_bytes = int(info[10]) if len(info) >= 11 else 0
        self.snap_img_id_off = int(info[11]) if len(info) >= 12 else 0
        self.effective_config: dict | None = None
        if self.supports_effective_config:
            try:
                raw_cfg = self.proc.call(EFFECTIVE_CONFIG)
                if raw_cfg:
                    self.effective_config = json.loads(
                        struct.pack(f"<{len(raw_cfg)}i", *raw_cfg).decode("utf-8").strip()
                    )
            except (FnxError, UnicodeDecodeError, json.JSONDecodeError, struct.error):
                self.effective_config = None
        self._closing = threading.Event()
        self.max_len = min(max_len, ctx)
        self.kmax = kmax
        self.mtp = True if has_mtp else None      # der Server nimmt Engine-Entwürfe nur, wenn mtp nicht None ist
        self.name = ("tobu-q4-35b" if getattr(self, "is_qwen4_35b", False) else "tobu/qwen38-flash-next-gfx1151") + \
            ("+mtp" if has_mtp else "")
        # TOB-71: DFlash2-Entwürfe (Pilot). „exact“ = jedes Token prüft das Zielmodell; einen lossy-Modus gibt es nicht
        self.dflash = {"mode": "exact", "model": Path(cmd[cmd.index("--dflash") + 1]).name} if "--dflash" in cmd else \
            {"mode": "off"}
        if isinstance(self.effective_config, dict) and isinstance(self.effective_config.get("dflash"), dict):
            df_eff = self.effective_config["dflash"]
            self.dflash = {
                **self.dflash,
                "loaded": bool(df_eff.get("loaded", False)),
                "weight_format": df_eff.get("weight_format", "none"),
                "source_mode": df_eff.get("mode", "off"),
                **({"fallback_reason": df_eff["fallback_reason"]} if df_eff.get("fallback_reason") else {}),
            }
        # Werkzeug-Grammatik, Denk-Budget und Sampling setzt tobu-fnx selbst durch (CONFIG), auch in MTP-Runden
        self.native_constraints = True
        # Sampling mit Entwürfen rechnet tobu-fnx selbst (Session::DecodeStep: Vorschlag aus der Verteilung des MTP-Kopfs,
        # Annahme min(1, p/q), sonst Rest-Verteilung; Kopien als Punktmaß) – exakt in der Verteilung, mit Seed
        # wiederholbar. Der Server lässt die Engine deshalb auch bei temperature > 0 in voller Breite entwerfen
        # (--no-spec-sampling bzw. X-Tobu-Spec-Sampling: off = höchstens ein Entwurf je Runde wie bis 22.11.2026).
        self.native_spec_sampling = bool(has_mtp)
        # Slots (parallele Anfragen, --slots): je Slot eine Session in tobu-fnx; eine Anfrage hält ihren Slot von
        # make() bis leave() (der Server ruft leave() nach jeder Anfrage, L49). Ohne enable_slots: nur Slot 0.
        self.sessions = sessions
        # TOB-70: Kontext je Session (session_ctx, 0/fehlend = max_len); kleinere Sessions nur für Vorrang-Anfragen
        self.slot_len = [min(c, self.max_len) if c else self.max_len
                         for c in (list(session_ctx or []) + [0] * sessions)[:sessions]]
        self.small = {k for k, c in enumerate(self.slot_len) if c < self.max_len}
        if 0 in self.small:
            raise ValueError("Session 0 braucht den vollen Kontext (Aufwärmen, Startcheck, normale Anfragen)")
        # Looped-Adapter (T je Anfrage): die letzten TOBU_FNX_LOOP_SLOTS Sessions (tobu-fnx legt sie mit Zuständen bis
        # TOBU_FNX_LOOP_TMAX an) nehmen nur Anfragen mit T ≥ 2; ohne Prefix-Speicher (Snapshots anderer Slots passen
        # nicht), Wiederverwendung über den gemeinsamen Präfix im Slot selbst (SYNC)
        k_loop = max(0, int(os.environ.get("TOBU_FNX_LOOP_SLOTS", "0") or 0))
        self.loop_slots = set(range(sessions - k_loop, sessions)) if 0 < k_loop < sessions else set()
        self.small -= self.loop_slots             # kleinerer Kontext der Looped-Slots ist kein Vorrang-Slot
        self.free = _FreeSlots(self.small, self.loop_slots)
        self.free.put(0)
        # TOB-80: Slots mit judge-Anfrage (Prefill der anderen in kleinen Stücken) und Rückfrage an die Zulassung
        # (urgent_fn: wartet dort eine judge-Anfrage?); Affinität Schlüssel -> zuletzt benutzter Slot
        self.prio_slots: set[int] = set()
        self.urgent_fn = None
        # Korrektur 26.11.: Slots mit background-Anfrage; others_fn: wartet in der Zulassung etwas anderes?
        self.bg_slots: set[int] = set()
        self.pd_slots: set[int] = set()           # Post-Decode-Warmup-Slots (kleine Stuecke, nicht als busy gezaehlt)
        self.live_slots: set[int] = set()         # Live-Voice-Slots (privat, kein PrefixStore-Write, außerhalb StepBatcher)
        self.live_leases: dict[int, int] = {}     # slot -> monotone Lease-Generation (Schutz gegen späte STEP/SYNC)
        self.live_active_slots: set[int] = set()  # Nur gerade aktiv rechnende Live-Voice-Slots (Idle zählt nicht als busy)
        self.quarantined_slots: set[int] = set()  # Slots mit hängendem Worker: nie an Coding-Agents zurückgeben
        self._live_lease_gen: int = 0
        self._live_op_locks: dict[int, threading.Lock] = {}
        self.others_fn = None
        self.guarded = bool(self.small)           # Server setzt True bei --priority-slots (judge kann jederzeit kommen)
        self.affinity: dict = {}
        self.aff_lock = threading.Lock()          # Affinität, prio_slots, bg_slots (mehrere Arbeiter-Threads)
        self.affinity_stats = {"hit": 0, "miss": 0, "new": 0}
        self.chunk_stats = Counter()              # Stückgrößen je Art (alone/normal/urgent/judge/shared) für /tobu/metrics
        self.pf_rate: dict[int, float] = {}       # TOB-84: Prefill-Tempo (Tokens/s) des letzten Stücks je Slot
        self.tl = threading.local()
        self.lock = threading.Lock()
        disk = None
        if os.environ.get("TOBU_FNX_DISK_DIR"):   # persistenter Prefix-Speicher auf der SSD (übersteht Neustarts)
            try:
                disk = DiskTier(os.environ["TOBU_FNX_DISK_DIR"], fingerprint(cmd, self.state_id),
                                int(os.environ.get("TOBU_FNX_DISK_MB", "65536")),
                                int(os.environ.get("TOBU_FNX_DISK_MIN", "2048")),
                                snap_hdr_bytes=self.snap_hdr_bytes, snap_img_id_off=self.snap_img_id_off,
                                vocab=self.vocab)
                print(f"Prefix-Speicher SSD: {disk.dir} ({len(disk.entries)} Einträge, Zustand "
                      f"{self.state_id[:12] or 'Binärdatei'})", flush=True)
            except OSError as e:
                print(f"Prefix-Speicher SSD aus ({e})", flush=True)
        self.store = PrefixStore(self.proc, int(os.environ.get("TOBU_FNX_CACHE_MB", "8192")), disk,
                                 supports_persist_seq=self.supports_persist_seq)
        if disk is not None:
            disk._poll_fn = self.store.poll_persist_nonblocking
        self.use_store = os.environ.get("TOBU_FNX_CACHE", "1") != "0"
        self.postdecode_stats = {"saved": 0, "exists": 0, "cancelled": 0, "skipped": 0, "errors": 0,
                                 "last_g": 0, "last_ms": 0.0}
        # S2: Runden paralleler Slots bündeln (STEPB); TOBU_FNX_BATCH=0 schaltet ab (Slots nehmen dann abwechselnd STEP)
        self.batcher = _StepBatcher(self.proc, float(os.environ.get("TOBU_FNX_BATCH_WAIT_MS", "4")) / 1000) \
            if sessions > 1 and os.environ.get("TOBU_FNX_BATCH", "1") != "0" else None
        self.vision = "--mmproj" in cmd           # TOB-37: Bilder möglich
        self._imgs: dict[str, int] = {}           # sha -> Id im Bildspeicher der Engine
        # TOB-75: je Slot {cached, from, to} des laufenden bzw. letzten Prefill-Stücks (Absturzbericht, nur Zahlen)
        self.chunks: dict[int, dict] = {}
        self.user_marker: list[int] = []
        self.tools_end_marker: list[int] = []
        self.im_start_id: int | None = None
        if self.hf_tok is not None:              # Anfang der ersten Nutzernachricht (System + Werkzeuge davor)
            self.im_start_id = self.hf_tok.token_to_id("<|im_start|>")
            um = self.hf_tok.encode("<|im_start|>user", add_special_tokens=False).ids
            self.user_marker = um if um and um[0] == self.im_start_id else []
            te = self.hf_tok.encode("</tools>", add_special_tokens=False).ids
            self.tools_end_marker = te if te else []

    def enable_slots(self, n: int, *_a, **_k):
        """L49-Schnittstelle des Servers: n parallele Anfragen (höchstens so viele wie Sessions in tobu-fnx)."""
        if n > self.sessions:
            raise ValueError(f"--slots {n} > Sessions in tobu-fnx ({self.sessions})")
        for k in range(1, n):
            self.free.put(k)
        for k in sorted(self.loop_slots):         # Looped-Slots zusätzlich zu n (eigener Pool)
            if k >= n:
                self.free.put(k)
        self.enabled = n

    def set_lane(self, prio: bool, affinity=None, background: bool = False, loop: bool = False) -> None:
        """Server (vor make): die Anfrage dieses Threads hat Vorrang -> darf einen kleinen Vorrang-Slot nehmen.
        affinity (TOB-80): Schlüssel aus Client und Chat; ist sein letzter Slot frei, bekommt die Anfrage ihn.
        background: Klasse background -> kleine Prefill-Stücke, sobald etwas anderes wartet oder läuft."""
        self.tl.prio = bool(prio)
        self.tl.aff = affinity
        self.tl.bg = bool(background) and not prio
        self.tl.loop = bool(loop) and bool(self.loop_slots)

    def _acquire(self) -> int:
        k = getattr(self.tl, "slot", None)
        if k is None:
            prio, aff = getattr(self.tl, "prio", False), getattr(self.tl, "aff", None)
            with self.aff_lock:
                want = self.affinity.get(aff) if aff is not None else None
            k = self.free.get(prio, want, getattr(self.tl, "loop", False))   # wartet, bis ein passender Slot frei ist
            # Korrektur 2 (Session-Leck): Slot sofort dem Thread zuordnen – fliegt danach etwas, gibt leave() ihn
            # zurück. Vorher konnte die Affinitäts-Buchhaltung (Dict ohne Lock, mehrere Arbeiter) zwischen get() und
            # tl.slot werfen; die Session war dann für immer weg.
            self.tl.slot = k
            with self.aff_lock:
                if prio:
                    self.prio_slots.add(k)
                elif getattr(self.tl, "bg", False):
                    self.bg_slots.add(k)
                if aff is not None:
                    self.affinity_stats["new" if want is None else "hit" if k == want else "miss"] += 1
                    self.affinity.pop(aff, None)
                    self.affinity[aff] = k
                    while len(self.affinity) > 4096:   # älteste Einträge zuerst raus
                        self.affinity.pop(next(iter(self.affinity)))
        return k

    def leave(self):
        k = getattr(self.tl, "slot", None)
        self.tl.prio = False
        self.tl.aff = None
        self.tl.bg = False
        self.tl.loop = False
        if k is not None:
            self.clear_prediction(k)
            if 0 <= k < XMAX_SLOTS:
                try:
                    self.proc.call(CORPUS_DROP, XTOOL_BASE + k)  # Tool-Hints des abgeschlossenen Requests entfernen
                except FnxError:
                    pass
            with self.aff_lock:
                self.prio_slots.discard(k)
                self.bg_slots.discard(k)
                self.pd_slots.discard(k)
            self.tl.slot = None
            if self.batcher is not None:
                self.batcher.part(k)
            self.free.put(k)

    def slot_info(self) -> dict:
        with self.aff_lock:
            pd_busy = len(self.pd_slots)
            live_busy = len(self.live_slots)
            live_active = len(self.live_active_slots)
            quarantined = len(self.quarantined_slots)
        info = {"slots": self.sessions, "free": self.free.qsize()}
        if pd_busy:
            info["postdecode_busy"] = pd_busy
        if live_busy:
            info["live_busy"] = live_busy
            info["live_active"] = live_active
        if quarantined:
            info["quarantined"] = quarantined
        if self.small:
            info["contexts"] = list(self.slot_len)
        if self.batcher is not None:
            info["batches"] = dict(sorted(self.batcher.sizes.items()))
        info["prefill_chunks"] = dict(self.chunk_stats)
        info["affinity"] = dict(self.affinity_stats)
        return info

    def round(self, slot: int, max_tokens: int) -> list[int]:
        """Eine Engine-Runde des Slots: stop, n, tok[n], cycles, drafted, accepted (gebündelt, wenn S2 an ist)."""
        if self.batcher is not None:
            return self.batcher.step(slot, max_tokens)
        return self.proc.call(STEP, max_tokens, slot=slot)

    def make(self, prompt_ids: list[int]):
        return _Verifier(self, self._acquire())

    def clear_cache(self, disk: bool = True):
        self.store.clear()

    def draft_stats(self, slot: int) -> dict | None:
        """B: Entwurfszähler des Slots seit Start (tobu-fnx STATS); None bei alter Binärdatei."""
        try:
            v = self.proc.call(STATS, slot=slot)
        except FnxError:
            return None
        return {k: (v[2 * i] & 0xffffffff) | ((v[2 * i + 1] & 0xffffffff) << 32) for i, k in enumerate(STATS_KEYS)}

    # --- Live-Voice-Fastlane (dynamisches Slot-Leasing mit Lease-Generation, privat ohne PrefixStore-Writes) ---
    def _live_lock(self, slot: int) -> threading.Lock:
        with self.aff_lock:
            lk = self._live_op_locks.get(slot)
            if lk is None:
                lk = threading.Lock()
                self._live_op_locks[slot] = lk
            return lk

    def acquire_live_slot(self, prefer: int | None = None, blocking: bool = False,
                          timeout: float | None = None) -> int | None:
        """Belegt einen freien normalen Slot (nie Vorrang-/Looped-Slot) exklusiv für eine Live-Voice-Session."""
        if blocking:
            k = self.free.get(prio=False, prefer=prefer, loop=False)
        else:
            k = self.free.try_get_normal(prefer=prefer, timeout=timeout)
            if k is None:
                return None
        with self.aff_lock:
            self._live_lease_gen += 1
            self.live_slots.add(k)
            self.live_leases[k] = self._live_lease_gen
            self.live_active_slots.discard(k)
        return k

    def live_lease_token(self, slot: int | None) -> int | None:
        if slot is None:
            return None
        with self.aff_lock:
            return self.live_leases.get(slot)

    def _assert_live_lease(self, slot: int | None, lease: int | None = None) -> None:
        if slot is None:
            raise RuntimeError("live voice operation on slot=None")
        with self.aff_lock:
            if slot not in self.live_slots:
                raise RuntimeError(f"slot {slot} is not leased for live voice")
            if lease is not None and self.live_leases.get(slot) != lease:
                raise RuntimeError(f"stale live lease for slot {slot}")

    def set_live_active(self, slot: int | None, active: bool, lease: int | None = None) -> None:
        if slot is None:
            return
        with self.aff_lock:
            if slot not in self.live_slots:
                return
            if lease is not None and self.live_leases.get(slot) != lease:
                return
            if active:
                self.live_active_slots.add(slot)
            else:
                self.live_active_slots.discard(slot)

    def release_live_slot(self, slot: int, lease: int | None = None) -> None:
        """Setzt den privaten Live-Slot nach Ende laufender Live-Ops sauber zurück (RESET) und gibt ihn idempotent frei."""
        if slot is None:
            return
        with self._live_lock(slot):
            with self.aff_lock:
                if slot not in self.live_slots:
                    return
                if lease is not None and self.live_leases.get(slot) != lease:
                    return
                self.live_slots.discard(slot)
                self.live_leases.pop(slot, None)
                self.live_active_slots.discard(slot)
            try:
                if slot in getattr(self, "vis_slots", set()):
                    self.proc.call(VPROMPT, 0, slot=slot)
                    self.vis_slots.discard(slot)
                self.proc.call(RESET, slot=slot)
            except FnxError:
                pass
            self.free.put(slot)

    def quarantine_live_slot(self, slot: int, lease: int | None = None) -> None:
        """Entzieht einen Slot mit hängendem Worker dem Live-Lease, OHNE ihn an Coding-Agents zurückzugeben."""
        if slot is None:
            return
        with self.aff_lock:
            if lease is not None and self.live_leases.get(slot) != lease:
                return
            self.live_slots.discard(slot)
            self.live_leases.pop(slot, None)
            self.live_active_slots.discard(slot)
            self.quarantined_slots.add(slot)

    def reclaim_quarantined_slot(self, slot: int) -> bool:
        """Holt einen quarantänisierten Slot nach bestätigtem Worker-Exit via RESET sauber in den Free-Pool zurück."""
        if slot is None:
            return False
        with self._live_lock(slot):
            with self.aff_lock:
                if slot not in self.quarantined_slots:
                    return False
                self.quarantined_slots.discard(slot)
                self.live_slots.discard(slot)
                self.live_leases.pop(slot, None)
                self.live_active_slots.discard(slot)
            try:
                if slot in getattr(self, "vis_slots", set()):
                    self.proc.call(VPROMPT, 0, slot=slot)
                    self.vis_slots.discard(slot)
                self.proc.call(RESET, slot=slot)
            except FnxError:
                pass
            self.free.put(slot)
            return True

    def peek_prefix_cache(self, ids: list[int], vision: list | None = None) -> tuple[int, str]:
        """Rein lesende Abfrage gegen PrefixStore (ohne LRU-Mutation): liefert (cached_tokens, 'ram'|'ssd'|'miss')."""
        st = getattr(self, "store", None)
        if not getattr(self, "use_store", False) or st is None or not ids:
            return 0, "miss"
        return st.peek_source(ids, vision=vision)

    def live_attach_prefix(
        self,
        slot: int,
        ids: list[int],
        config: dict | None = None,
        lease: int | None = None,
        on_stage=None,
        max_delta: int = 8192,
        vision: list | None = None,
    ) -> dict:
        """Lädt den längsten passenden PrefixStore-Checkpoint (RAM LOAD / SSD LOADFILE) in den privaten Live-Slot
        und synchronisiert nur das Rest-Delta via SYNC (in Chunks).

        Strikt read-only gegenüber fremden Sessions/PrefixStore:
        - Nutzt st.lookup_readonly() (kein LRU-/Hit-/disk.touch()-Seiteneffekt)
        - Unterstützt auch Sessions mit historischen Bildern vor dem Checkpoint (via _vprompt + LOAD/LOADFILE)
        - Niemals SYNCCP, niemals st.add() (keine neuen Snapshots durch Voice)
        - Niemals Kalt-Prefill einer riesigen Session: bei Miss, unencoded Bild oder delta > max_delta wird
          LiveAttachNotCachedError geworfen (verhindert 2-Min-GPU-Freeze bei 360k Eviction!).
        """
        with self._live_lock(slot):
            self._assert_live_lease(slot, lease)
            n_ctx = self.slot_len[slot] if slot < len(self.slot_len) else self.max_len
            if len(ids) + 64 > n_ctx:
                raise ValueError(f"Live attach prompt {len(ids)} Tokens > max_len {n_ctx} (Slot {slot})")
            st = getattr(self, "store", None)
            use_store = bool(getattr(self, "use_store", False) and st is not None)
            max_d = max(256, int(max_delta or 8192))
            vis = list(vision) if vision else None

            # 1) Rein lesender Vorab-Peek (ohne self.lock und ohne LRU-Mutation)
            peek_g, peek_src = st.peek_source(ids, vision=vis) if use_store else (0, "miss")
            delta_est = max(0, len(ids) - peek_g)
            if peek_src == "miss" or delta_est > max_d:
                raise LiveAttachNotCachedError(
                    f"attach prefix not sufficiently cached (src={peek_src}, cached={peek_g}, delta={delta_est} > {max_d})",
                    cached_tokens=peek_g,
                    delta_tokens=delta_est,
                )
            if vis and any(off + img.tokens > peek_g for img, off in vis):
                raise LiveAttachNotCachedError(
                    f"attach session has uncached image past checkpoint g={peek_g}",
                    cached_tokens=peek_g,
                    delta_tokens=delta_est,
                )
            if peek_src == "ssd":
                eta_ms = int(round(peek_g * 0.025 + delta_est * 0.35))
            else:
                eta_ms = int(round(peek_g * 0.0008 + delta_est * 0.35))
            if on_stage is not None:
                try:
                    on_stage({
                        "cache_src": peek_src,
                        "cached_tokens": peek_g,
                        "total_tokens": len(ids),
                        "delta_tokens": delta_est,
                        "eta_ms": eta_ms,
                    })
                except Exception:
                    pass

            with self.aff_lock:
                self.live_active_slots.add(slot)
            try:
                if not vis and slot in getattr(self, "vis_slots", set()):
                    self.proc.call(VPROMPT, 0, slot=slot)
                    self.vis_slots.discard(slot)
                t_load0 = time.perf_counter()
                g = 0
                cache_src = "miss"
                ssd_snap: str | None = None
                with self.lock:
                    g_lu, snap = st.lookup_readonly(ids, vision=vis)
                    delta_now = max(0, len(ids) - g_lu)
                    if snap is None or delta_now > max_d:
                        raise LiveAttachNotCachedError(
                            f"attach prefix evicted before load (cached={g_lu}, delta={delta_now} > {max_d})",
                            cached_tokens=g_lu,
                            delta_tokens=delta_now,
                        )
                    if vis and any(off + img.tokens > g_lu for img, off in vis):
                        raise LiveAttachNotCachedError(
                            f"attach session has uncached image past checkpoint g={g_lu}",
                            cached_tokens=g_lu,
                            delta_tokens=delta_now,
                        )
                    img_hit = bool(vis and g_lu > vis[0][1])
                    if img_hit:
                        self._vprompt(slot, vis)
                    if isinstance(snap, str):
                        g = g_lu
                        ssd_snap = snap
                        cache_src = "ssd"
                    else:
                        self.proc.call(LOAD, snap, slot=slot)
                        g = g_lu
                        cache_src = "ram"
                        if img_hit:
                            self._vprompt(slot, vis)

                # SSD-Load außerhalb self.lock; falls die Datei inzwischen gelöscht/evictet wurde -> hart abbrechen statt 360k kalt!
                if ssd_snap is not None:
                    if not self._loadfile(ssd_snap, slot):
                        raise LiveAttachNotCachedError(
                            "attach SSD snapshot unavailable during load (evicted or unreadable)",
                            cached_tokens=0,
                            delta_tokens=len(ids),
                        )
                    if vis and g > vis[0][1]:
                        self._vprompt(slot, vis)
                load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

                if config is not None:
                    self.proc.call(CONFIG, *_words(json.dumps(config, ensure_ascii=False)), slot=slot)

                t_sync0 = time.perf_counter()
                total = len(ids)
                done = g
                pos = g
                while done < total:
                    chunk = max(1024, self._chunk_now(slot))
                    e = min(total, done + chunk)
                    tc = time.perf_counter()
                    res = self.proc.call(SYNC, *ids[:e], slot=slot)
                    dt = time.perf_counter() - tc
                    pos = int(res[0]) if res else e
                    done = e
                    if done < total:
                        self._yield(slot, dt)
                sync_ms = round((time.perf_counter() - t_sync0) * 1000.0, 2)
                return {
                    "pos": pos,
                    "cached_tokens": g,
                    "delta_tokens": max(0, total - g),
                    "total_tokens": total,
                    "cache_src": cache_src,
                    "load_ms": load_ms,
                    "sync_ms": sync_ms,
                }
            finally:
                with self.aff_lock:
                    self.live_active_slots.discard(slot)

    def live_sync(self, slot: int, ids: list[int], config: dict | None = None,
                  reset: bool = False, lease: int | None = None) -> tuple[int, float]:
        """Synchronisiert einen privaten Live-Slot direkt via SYNC (behält gemeinsamen Präfix inkl. GDN/QSA/MTP/DFlash)."""
        with self._live_lock(slot):
            self._assert_live_lease(slot, lease)
            n_ctx = self.slot_len[slot] if slot < len(self.slot_len) else self.max_len
            if len(ids) + 64 > n_ctx:
                raise ValueError(f"Live prompt {len(ids)} Tokens > max_len {n_ctx} (Slot {slot})")
            with self.aff_lock:
                self.live_active_slots.add(slot)
            try:
                if reset:
                    self.proc.call(RESET, slot=slot)
                if config is not None:
                    self.proc.call(CONFIG, *_words(json.dumps(config, ensure_ascii=False)), slot=slot)
                t0 = time.perf_counter()
                res = self.proc.call(SYNC, *ids, slot=slot)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pos = int(res[0]) if res else len(ids)
                return pos, round(dt_ms, 2)
            finally:
                with self.aff_lock:
                    self.live_active_slots.discard(slot)

    def live_peek(self, slot: int, lease: int | None = None) -> int | None:
        """Liest das erste Token unmittelbar nach SYNC via PEEK (<0,2 ms, ohne auf einen ganzen STEP-Zyklus zu warten)."""
        with self._live_lock(slot):
            self._assert_live_lease(slot, lease)
            try:
                r = self.proc.call(PEEK, slot=slot)
                return int(r[0]) if r else None
            except FnxError:
                return None

    def live_step(self, slot: int, max_tokens: int = 8, lease: int | None = None) -> dict:
        """Einzelne Decode-Runde (STEP) direkt auf dem Live-Slot außerhalb von StepBatcher, inkl. Draft-Metriken."""
        with self._live_lock(slot):
            self._assert_live_lease(slot, lease)
            with self.aff_lock:
                self.live_active_slots.add(slot)
            try:
                before = self.draft_stats(slot)
                t0 = time.perf_counter()
                r = self.proc.call(STEP, max(1, int(max_tokens)), slot=slot)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                after = self.draft_stats(slot)
            finally:
                with self.aff_lock:
                    self.live_active_slots.discard(slot)
            stop = bool(r[0])
            n = int(r[1])
            toks = list(r[2:2 + n])
            tail = r[2 + n:]
            cycles = int(tail[0]) if len(tail) > 0 else 0
            drafted = int(tail[1]) if len(tail) > 1 else 0
            accepted = int(tail[2]) if len(tail) > 2 else 0
            dflash_cycles = 0
            if before and after:
                dflash_cycles = max(0, int(after.get("dflash_cycles", 0)) - int(before.get("dflash_cycles", 0)))
            return {
                "stop": stop,
                "tokens": toks,
                "cycles": cycles,
                "drafted": drafted,
                "accepted": accepted,
                "dflash_cycles": dflash_cycles,
                "step_ms": round(dt_ms, 2),
            }

    # Korpus der Engine (tobu/corpus.hpp, Copy-Quelle der Entwürfe – nur Geschwindigkeit, jede Kopie wird geprüft).
    # Corpus::Set(did, toks) ersetzt eine bestehende did in O(Dokument) per lazy Tombstone + schrittweisem Sweep (TOB-57),
    # Corpus::Drop(did) entfernt sofort in O(1) ohne Neuaufbau. Jede Workspace-Datei behält eine stabile did < XTOOL_BASE;
    # geänderte Dateien werden in-place ersetzt, gelöschte/verdrängte Dateien explizit gedroppt (kein CORPUS_DROP -1 mehr).
    def _corpus_init(self) -> None:
        if getattr(self, "_cthread", None) is not None:
            return
        import collections
        self._clock = threading.Lock()                     # Korpus-Zustand (nicht die Leitung, nicht self.lock)
        self._cmut = threading.Lock()                      # serialisiert CORPUS_SET/DROP + _corpus zwischen Worker & urgent
        self._ccv = threading.Condition(self._clock)
        self._ctarget, self._cgen, self._cdone = None, 0, 0   # Sollstand {rel: (h, ids)}, Generation, umgesetzt bis
        self._corpus: dict = {}                            # rel -> (did, h, n) in der Engine (lebend)
        self._corpus_free = collections.deque()            # freigegebene dids < XTOOL_BASE zur Wiederverwendung
        self._corpus_next, self._clive, self._cstale = 0, 0, 0
        self._ccompact, self._cbusy, self._cfailed = False, False, False
        self.__dict__.setdefault("_xstore", collections.deque())   # (did, array)
        self._xstore_n = getattr(self, "_xstore_n", 0)
        self.__dict__.setdefault("_pred_docs", {})                 # did -> array (aktive Predicted Outputs je Slot)
        self.__dict__.setdefault("_pred_gen", {})                  # did -> int (Generation gegen set/clear-Rennen)
        self.__dict__.setdefault("_diff_tok_cache", {})            # hash -> array (Diff-Zeilen-Tokens, max 64)
        self._cstop = False
        self._cthread = threading.Thread(target=self._corpus_worker, name="tobu-corpus", daemon=True)
        self._cthread.start()

    def _corpus_alloc_did(self) -> int:
        """Unter self._clock: freie Workspace-Id < XTOOL_BASE vergeben (kein Überlauf in XTOOL_BASE)."""
        if self._corpus_next + 1 < XTOOL_BASE:
            self._corpus_next += 1
            return self._corpus_next
        if self._corpus_free:
            return self._corpus_free.popleft()
        raise FnxError("Korpus-Id-Raum erschöpft")

    def _corpus_set(self, did: int, ids) -> None:
        self.proc.call(CORPUS_SET, did, *ids)

    def _corpus_worker(self) -> None:
        import array
        slice_tok = max(1, int(os.environ.get("TOBU_FNX_CORPUS_SLICE", "100000")))
        while True:
            with self._ccv:
                while not self._cstop and self._cdone == self._cgen:
                    self._ccv.wait()
                if self._cstop:
                    return
                gen, target = self._cgen, dict(self._ctarget or {})
                order = list(getattr(self, "_corder", ()) or target.keys())
                have = dict(self._corpus)
                self._cbusy = True
            try:
                # 1. Weggefallene Dateien sofort per CORPUS_DROP(did) aus der Engine entfernen (serialisiert über _cmut;
                #    Buchführung erst nach erfolgreichem CORPUS_DROP bereinigen, damit fehlgeschlagene Drops nachgeholt werden).
                removed = [(rel, did, n) for rel, (did, _h, n) in have.items() if rel not in target]
                aborted = False
                failed = False
                for rel, did, n in removed:
                    with self._cmut:
                        with self._clock:
                            if self._cgen != gen:
                                aborted = True
                                break
                            cur_ent = self._corpus.get(rel)
                            if cur_ent is None or cur_ent[0] != did or (self._ctarget is not None and rel in self._ctarget):
                                continue
                        try:
                            self.proc.call(CORPUS_DROP, did)
                        except FnxError:
                            failed = True
                            continue
                        with self._clock:
                            cur_ent = self._corpus.get(rel)
                            if cur_ent is not None and cur_ent[0] == did:
                                del self._corpus[rel]
                                self._clive = max(0, self._clive - cur_ent[2])
                                self._corpus_free.append(did)
                            if self._cgen != gen:
                                aborted = True
                                break
                # 2. Neue und geänderte Dateien in Scheiben setzen (serialisiert über _cmut gegen corpus_urgent;
                #    Sollstand je Pfad unter _cmut/_clock erneut prüfen, damit kein veralteter Snapshot urgent überschreibt).
                budget = 0
                if not aborted:
                    for rel in order:
                        if rel not in target:
                            continue
                        h, ids = target[rel]
                        arr = ids if isinstance(ids, array.array) else array.array("i", ids)
                        with self._cmut:
                            with self._clock:
                                if self._cgen != gen:
                                    aborted = True
                                    break
                                live_tgt = (self._ctarget or {}).get(rel)
                                if live_tgt is None or live_tgt[0] != h:
                                    continue
                                prev = self._corpus.get(rel)
                                if prev is not None and prev[1] == h:
                                    continue
                                did = prev[0] if prev is not None else self._corpus_alloc_did()
                            try:
                                self._corpus_set(did, arr)
                            except FnxError:
                                failed = True
                                with self._clock:
                                    if prev is None:
                                        self._corpus_free.append(did)
                                continue
                            with self._clock:
                                prev2 = self._corpus.get(rel)
                                if prev2 is not None:
                                    self._clive = max(0, self._clive - prev2[2])
                                self._corpus[rel] = (did, h, len(arr))
                                self._clive += len(arr)
                        budget += len(arr)
                        if budget >= slice_tok:
                            budget = 0
                            time.sleep(0)                    # Leitung frei für Slots (FnxProc.hold je Befehl)
                            with self._clock:
                                if self._cgen != gen:
                                    aborted = True
                                    break
                with self._ccv:
                    if not aborted:
                        self._cdone = gen
                        self._cfailed = failed
                    self._cbusy = False
                    self._ccv.notify_all()
            except Exception as e:                           # noqa: BLE001 – nur Entwürfe; nächster Sollstand neu
                print(f"Korpus-Abgleich: {type(e).__name__}: {e}"[:300], flush=True)
                with self._ccv:
                    self._cdone = gen
                    self._cfailed = True
                    self._cbusy = False
                    self._ccv.notify_all()

    def corpus_idle(self, timeout: float = 10.0) -> bool:
        """Für Tests/Kennzahlen: wartet, bis der Hintergrund-Abgleich fertig ist; False bei Timeout oder Fehler."""
        if getattr(self, "_cthread", None) is None:
            return True
        with self._ccv:
            settled = self._ccv.wait_for(lambda: self._cdone == self._cgen and not self._cbusy, timeout)
            return bool(settled and not getattr(self, "_cfailed", False))

    def remember_output(self, ids: list[int], scope: int = 0) -> None:
        """Speicher früherer Antworten (PLAN-link 3, wie vLLM suffix / llama.cpp dynamic cache): fertige Antworten als
        Korpus-Dokumente, partitioniert je Mandant/Client-Scope (`scope` in 0..16383, <0 = aus).
        Höchstens TOBU_FNX_XSTORE_TOKENS Tokens (0 = aus); über dem Limit fallen die ältesten im Schub (bis 3/4) aus der
        Liste UND werden sofort per CORPUS_DROP aus der Engine entfernt (generation-sicher auch bei >65.536 Inserts)."""
        cap = int(os.environ.get("TOBU_FNX_XSTORE_TOKENS", "1000000"))
        if cap <= 0 or scope < 0 or scope >= XSTORE_SCOPES or len(ids) < 16:
            return
        if getattr(self, "_closing", None) is not None and self._closing.is_set():
            return
        import array
        self._corpus_init()
        arr = array.array("i", ids[-cap:])
        bucket = int(scope)
        with self._ccv:                                      # unter _clock: konsistent gegen parallele Evictions
            seqs = getattr(self, "_xstore_seqs", None)
            if seqs is None:
                seqs = {}
                self._xstore_seqs = seqs
            live_map = getattr(self, "_xstore_live", None)
            if live_map is None:
                live_map = {}
                self._xstore_live = live_map
            xgens = getattr(self, "_xstore_gens", None)
            if xgens is None:
                from collections import deque
                xgens = deque()
                self._xstore_gens = xgens
            gen = getattr(self, "_xstore_gen", 0) + 1
            self._xstore_gen = gen
            seq = seqs.get(bucket, 0) + 1
            seqs[bucket] = seq
            did = XSTORE_BASE + bucket * XSTORE_STRIDE + (seq % XSTORE_STRIDE)
            try:
                self._corpus_set(did, arr)                   # ein kleines Dokument: Index O(Antwort), kein Neuaufbau
            except FnxError:
                return
            live_map[did] = gen                              # neueste Generation für diese did (wrap-sicher!)
            self._xstore.append((did, arr))
            xgens.append(gen)
            self._xstore_n += len(arr)
            if self._xstore_n > cap and len(self._xstore) > 1:
                while self._xstore_n > cap * 3 // 4 and len(self._xstore) > 1:
                    old_did, old_arr = self._xstore.popleft()
                    old_gen = xgens.popleft() if xgens else -1
                    self._xstore_n -= len(old_arr)
                    # Erst nach bestätigtem CORPUS_DROP aus live_map entfernen; bei Fehler behalten, damit
                    # clear_store_scope() den Bucket nicht mit verwaisten Dokumenten freigeben kann.
                    if live_map.get(old_did) == old_gen:
                        try:
                            self.proc.call(CORPUS_DROP, old_did)
                            del live_map[old_did]
                        except FnxError:
                            pass

    def clear_store_scope(self, scope: int) -> bool:
        """Alle Response-Store-Dokumente eines Mandanten-Scopes engine-seitig per CORPUS_DROP(-2, scope) entfernen
        (vor Wiederverwendung einer Scope-Id -> schließt Mandanten-Lecks auch nach früheren Einzelfehlern).
        Verlangt ausdrückliche Engine-Capability (INFO bit0), damit ältere Binärdateien nie still global leeren.
        True nur wenn der engine-seitige Bucket-Clear bestätigt wurde."""
        if scope < 0 or scope >= XSTORE_SCOPES:
            return True
        if getattr(self, "_closing", None) is not None and self._closing.is_set():
            return False
        if not getattr(self, "supports_scoped_drop", False):
            return False
        if getattr(self, "_cthread", None) is None:
            return True
        lo = XSTORE_BASE + int(scope) * XSTORE_STRIDE
        hi = lo + XSTORE_STRIDE
        with self._ccv:
            if getattr(self, "_closing", None) is not None and self._closing.is_set():
                return False
            try:
                self.proc.call(CORPUS_DROP, -2, int(scope))
            except FnxError:
                return False
            live_map = getattr(self, "_xstore_live", None)
            if live_map:
                for did in [d for d in list(live_map) if lo <= d < hi]:
                    live_map.pop(did, None)
            xgens = getattr(self, "_xstore_gens", None)
            from collections import deque
            new_q = deque()
            new_g = deque() if xgens is not None else None
            for idx, (d, arr) in enumerate(self._xstore):
                g = xgens[idx] if xgens is not None and idx < len(xgens) else None
                if lo <= d < hi:
                    self._xstore_n = max(0, self._xstore_n - len(arr))
                else:
                    new_q.append((d, arr))
                    if new_g is not None and g is not None:
                        new_g.append(g)
            self._xstore = new_q
            if new_g is not None:
                self._xstore_gens = new_g
            seqs = getattr(self, "_xstore_seqs", None)
            if seqs is not None:
                seqs.pop(int(scope), None)
        return True

    def corpus_urgent(self, rel: str, h, ids) -> bool:
        """E4/tobu-link: mitten in einer Antwort per `need why="path"` eingetroffene Datei sofort per CORPUS_SET in
        die Engine schieben (O(Dokument), serialisiert über _cmut gegen den Korpus-Worker -> keine verwaisten dids)."""
        if len(ids) < 16:
            return False
        import array
        self._corpus_init()
        arr = ids if isinstance(ids, array.array) else array.array("i", ids)
        with self._cmut:
            with self._clock:
                old = self._corpus.get(rel)
                if old is not None and old[1] == h:
                    return False
                did = old[0] if old is not None else self._corpus_alloc_did()
            try:
                self._corpus_set(did, arr)
            except FnxError:
                with self._clock:
                    if old is None:
                        self._corpus_free.append(did)
                return False
            with self._clock:
                prev = self._corpus.get(rel)
                if prev is not None:
                    self._clive = max(0, self._clive - prev[2])
                self._corpus[rel] = (did, h, len(arr))
                self._clive += len(arr)
                if self._ctarget is not None:
                    self._ctarget[rel] = (h, arr)
        return True

    def set_prediction(self, slot: int, ids: list[int], ids_esc: list[int] | None = None) -> int:
        """OpenAI Predicted Outputs -> transientes Korpus-Dokument des Slots (XPRED_BASE, greift ab 5 Tokens).
        Wird in leave() wieder entfernt. Nur Geschwindigkeit (Zielmodell prüft jedes Token)."""
        import array
        cap = 65536
        if slot < 0 or slot >= XMAX_SLOTS or len(ids) < 8:
            return 0
        self._corpus_init()
        n_set = 0
        pairs = [(XPRED_BASE + 2 * slot, ids[:cap])]
        if ids_esc and len(ids_esc) >= 8 and ids_esc != ids:
            pairs.append((XPRED_BASE + 2 * slot + 1, ids_esc[:cap]))
        for did, toks in pairs:
            arr = array.array("i", toks)
            with self._clock:
                gen = self._pred_gen.get(did, 0) + 1
                self._pred_gen[did] = gen
            try:
                self._corpus_set(did, arr)
            except FnxError:
                continue
            drop_stale = False
            with self._clock:
                if self._pred_gen.get(did) == gen:
                    self._pred_docs[did] = arr
                    n_set += 1
                else:
                    drop_stale = True
            if drop_stale:
                try:
                    self.proc.call(CORPUS_DROP, did)
                except FnxError:
                    pass
        return n_set

    def clear_prediction(self, slot: int) -> None:
        preds = getattr(self, "_pred_docs", None)
        if preds is None:
            return
        for did in (XPRED_BASE + 2 * slot, XPRED_BASE + 2 * slot + 1):
            with self._clock:
                self._pred_gen[did] = self._pred_gen.get(did, 0) + 1
                had = preds.pop(did, None) is not None
            if had:
                try:
                    self.proc.call(CORPUS_DROP, did)
                except FnxError:
                    pass

    def _diff_tokens(self, h, text: str):
        """Diff-Zeilenform (" " vor jeder Zeile für apply_patch/unified-diff) lazily tokenisieren & cachen."""
        if self.hf_tok is None or "\n" not in text or len(text) > 131072:
            return None
        cache = self.__dict__.setdefault("_diff_tok_cache", {})
        hit = cache.get(h)
        if hit is not None:
            return hit
        if len(cache) >= 64:
            cache.pop(next(iter(cache)))
        diff_text = " " + text.replace("\n", "\n ")
        ids = self.hf_tok.encode(diff_text, add_special_tokens=False).ids
        cache[h] = ids
        return ids

    def sync_corpus(self, files: dict, prefer: list[str] | None = None,
                    want_esc: bool = False, want_diff: bool = False) -> dict:
        """E4: Dateien des Arbeitsstands (drafts.WorkspaceCache: {rel: (mtime, size, ids_raw, ids_esc, text)}) als
        Copy-Quelle der Engine, höchstens TOBU_FNX_CORPUS_TOKENS Tokens. Aktive Dateien (prefer: mentioned/recent/diff)
        werden zuerst ins Budget aufgenommen und zuletzt indiziert (jüngstes Ende der Kandidatenliste -> überleben
        Verdrängung und gewinnen Gleichstände in Corpus::Find); für die heißesten aktiven Dateien werden zusätzlich
        Ausgabeformen (JSON-escaped / Diff-Zeilen) indiziert. Der Rest kleinste zuerst. Kehrt sofort zurück."""
        self._corpus_init()
        cap = int(os.environ.get("TOBU_FNX_CORPUS_TOKENS", "2000000"))
        hot_variants = os.environ.get("TOBU_FNX_CORPUS_HOT_VARIANTS", "1") != "0" and (want_esc or want_diff)
        pref_rank = {r: i for i, r in enumerate(dict.fromkeys(prefer or ()))}
        # Aufnahme ins Budget: bevorzugte Dateien in Prioritätsreihenfolge zuerst, Rest kleinste zuerst
        admit = sorted(files.items(), key=lambda kv: (0, pref_rank[kv[0]]) if kv[0] in pref_rank else (1, len(kv[1][2])))
        want, total, skipped = {}, 0, {"short": 0, "cap": 0}
        rest_order, pref_order = [], []
        hot_var_files, hot_var_toks = 0, 0
        for rel, e in admit:
            ids = e[2]
            if len(ids) < 16 or total + len(ids) > cap:
                skipped["short" if len(ids) < 16 else "cap"] += 1
                continue
            # tobu-link liefert bereits den Inhalts-Hash (sha256-Hex) in e[0] -> O(1) statt tuple-Hash über Millionen Tokens
            h = e[0] if (isinstance(e[0], str) and len(e[0]) >= 16) else hash(tuple(ids))
            want[rel] = (h, ids)
            total += len(ids)
            if rel in pref_rank:
                pref_order.append(rel)
                if hot_variants and hot_var_files < 12 and hot_var_toks < 100000:
                    added_var = False
                    if want_esc and len(e) > 3 and e[3] and len(e[3]) >= 16 and e[3] != ids and total + len(e[3]) <= cap:
                        k_esc = rel + "#esc"
                        want[k_esc] = ((h, "esc"), e[3])
                        pref_order.append(k_esc)
                        total += len(e[3])
                        hot_var_toks += len(e[3])
                        added_var = True
                    if want_diff and len(e) > 4 and isinstance(e[4], str):
                        d_ids = self._diff_tokens(h, e[4])
                        if d_ids and len(d_ids) >= 16 and total + len(d_ids) <= cap:
                            k_diff = rel + "#diff"
                            want[k_diff] = ((h, "diff"), d_ids)
                            pref_order.append(k_diff)
                            total += len(d_ids)
                            hot_var_toks += len(d_ids)
                            added_var = True
                    if added_var:
                        hot_var_files += 1
            else:
                rest_order.append(rel)
        # Indizier-Reihenfolge: Rest zuerst, dann bevorzugte (höchste Priorität ganz zum Schluss -> jüngste Fundstelle)
        order = rest_order + list(reversed(pref_order))
        with self._ccv:
            cur = self._ctarget or {}
            target_changed = want.keys() != cur.keys() or any(want[r][0] != cur[r][0] for r in want)
            # Identische sync_corpus-Aufrufe während eines laufenden Abgleichs dürfen _cgen NICHT hochzählen (kein Starvation).
            # Erst nach Abschluss (settled) wird ein früherer Fehler bzw. eine Abweichung zu _corpus erneut angestoßen.
            settled = (not self._cbusy) and (self._cdone == self._cgen)
            settled_drift = settled and (
                getattr(self, "_cfailed", False)
                or want.keys() != self._corpus.keys()
                or any(self._corpus[r][1] != want[r][0] for r in want)
            )
            if target_changed or settled_drift:
                self._cfailed = False
                self._ctarget, self._corder, self._cgen = want, order, self._cgen + 1
                self._ccv.notify_all()
            return {"docs": len(self._corpus), "tokens": self._clive, "target_docs": len(want), "target_tokens": total,
                    "pending": self._cdone != self._cgen or getattr(self, "_cfailed", False),
                    "failed": getattr(self, "_cfailed", False), "stale": self._cstale, "skipped": skipped, "cap": cap}

    def first_user(self, ids: list[int]) -> int:
        um = self.user_marker
        if not um:
            return 0
        for i in range(len(ids) - len(um) + 1):
            if ids[i:i + len(um)] == um:
                return i
        return 0

    def tools_end(self, ids: list[int], limit: int = 0) -> int:
        """Position direkt hinter </tools> im System-Block (Subagent/Summary mit gleichem Werkzeugblock)."""
        tm = self.tools_end_marker
        if not tm:
            return 0
        hi = min(len(ids), limit) if limit > 0 else len(ids)
        for i in range(hi - len(tm) + 1):
            if ids[i:i + len(tm)] == tm:
                return i + len(tm)
        return 0

    def msg_marks(self, ids: list[int], start: int, fu: int, step: int | None = None,
                  max_marks: int | None = None) -> list[int]:
        """Opt-in Nachrichtengrenzen (<|im_start|>) zwischen max(start, fu) und len(ids)-1 mit Mindestabstand.
        Nutzt C-schnelle list.index-Sprünge (überspringt ganze st_step-Blöcke in O(1)) und läuft außerhalb self.lock."""
        im = self.im_start_id
        if im is None or not ids:
            return []
        st_step = msg_cp_step() if step is None else max(GRID, int(step))
        cap = msg_cp_max() if max_marks is None else max(1, int(max_marks))
        lo = max(start, fu)
        hi = len(ids) - 1
        if hi - lo < st_step:
            return []
        out: list[int] = []
        pos = lo + st_step
        while pos < hi and len(out) < cap:
            try:
                i = ids.index(im, pos, hi)
            except ValueError:
                break
            out.append(i)
            pos = i + st_step
        return out

    def cache_marks(self, ids: list[int], messages: list[dict], breaks: list, has_tools: bool = False) -> list[int]:
        """cache_control-Marken ("tools" | "system" | msg_idx) -> Token-Positionen in `ids` ohne Neu-Tokenisierung
        (höchstens 4 Marken, scannt nur <|im_start|> und </tools>)."""
        if not breaks or not ids:
            return []
        fu = self.first_user(ids)
        marks: list[int] = []
        if "tools" in breaks:
            te = self.tools_end(ids, fu)
            if te >= GRID and (fu == 0 or fu - te >= 1024):
                marks.append(te)
        if "system" in breaks:
            if getattr(self, "is_qwen4_35b", False) and messages and messages[0].get("role") in ("system", "developer"):
                breaks = list(breaks) + [0]
            elif fu >= GRID:
                marks.append(fu)
        msg_idxs = sorted({b for b in breaks if isinstance(b, int) and 0 <= b < len(messages)})
        if msg_idxs and self.im_start_id is not None:
            turn_of: dict[int, int] = {}
            if getattr(self, "is_qwen4_35b", False):
                # Qwen4: Turn 0 ist immer Reasoning-Effort (+ Tools); jede Nachricht (auch system/developer/tool)
                # bekommt ihren eigenen <|im_start|>-Block.
                for i in range(len(messages)):
                    turn_of[i] = i + 1
            else:
                # Qwen3.8 / chat.py: System-Turn wird nur gerendert, wenn fu > 0 (z. B. leere System-Nachricht bei
                # thinking=False und ohne Werkzeuge erzeugt keinen System-Turn -> Marke nicht auf Assistant verschieben).
                has_sys_turn = fu > 0
                t = 0 if has_sys_turn else -1
                for i, m in enumerate(messages):
                    r = m.get("role")
                    if r in ("system", "developer"):
                        if has_sys_turn:
                            turn_of[i] = 0
                    elif r == "tool":
                        if i == 0 or messages[i - 1].get("role") != "tool":
                            t += 1
                        turn_of[i] = t
                    else:
                        t += 1
                        turn_of[i] = t
            starts = [i for i, tok in enumerate(ids) if tok == self.im_start_id]
            for idx in msg_idxs:
                nxt_turn = turn_of.get(idx, -1) + 1
                if 0 < nxt_turn < len(starts):
                    marks.append(starts[nxt_turn])
        return sorted(set(m for m in marks if GRID <= m < len(ids)))[-4:]

    def on_compaction(self, session_id: str, phase: str) -> dict:
        """tobu-link compaction:start|done an den PrefixStore weitergeben (thread-sicher)."""
        if not session_id or not self.use_store:
            return {"pinned": False, "dropped": 0}
        with self.lock:
            return self.store.on_compaction(session_id, phase)

    def _image_id(self, img) -> int:
        """Bild in den Bildspeicher der Engine (einmal je Inhalt); prüft das Raster gegen media.grid()."""
        with self.__dict__.setdefault("img_lock", threading.RLock()):
            iid = self._imgs.get(img.sha)
            if iid is not None:
                return iid
            iid = len(self._imgs) + 1 + getattr(self, "_img_base", 0)
            r = self.proc.call_blob(IMAGE, [iid, img.detail, img.width, img.height, img.max_pixels], img.rgb)
            if (r[0], r[1]) != (img.gh, img.gw):
                raise FnxError(f"Bildraster der Engine {r[0]}x{r[1]} != Server {img.gh}x{img.gw}")
            self._imgs[img.sha] = iid
            return iid

    def _vprompt(self, sess: int, vision: list):
        for attempt in (0, 1):
            data = [len(vision)]
            for img, off in vision:
                data += [self._image_id(img), off]
            try:
                self.proc.call(VPROMPT, *data, slot=sess)
                self.__dict__.setdefault("vis_slots", set()).add(sess)   # Layout am Slot (Text-Prefill löst es)
                return
            except FnxError as e:
                if attempt or "Status -4" not in str(e):
                    raise
                with self.__dict__.setdefault("img_lock", threading.RLock()):   # Engine hat verdrängt: neu hochladen
                    self._img_base = getattr(self, "_img_base", 0) + len(self._imgs) + 1
                    self._imgs.clear()

    def _loadfile(self, snap: str, sess: int) -> bool:
        """SSD-Snapshot in Slot laden; Datei NUR bei ausdrücklichem LOADFILE Status -2 (beschädigt/inkompatibel)
        löschen. Transport-, SELECT-, Speichermangel- (-3), Größenlimit- (-4) und Slot-Kontextfehler (-5) erhalten
        die gültige SSD-Datei."""
        try:
            self.proc.call(LOADFILE, *_words(snap), slot=sess)
            self.store.disk.loads += 1
            return True
        except FnxError as e:
            s = str(e)
            if f"Befehl {LOADFILE}: Status -2" in s:
                print(f"Prefix-Speicher: SSD-Snapshot ungültig, verworfen ({e})", flush=True)
                self.store.disk.remove(Path(snap).stem)
                return False
            print(f"Prefix-Speicher: SSD-Snapshot erhalten, übersprungen ({e})", flush=True)
            if getattr(self.proc, "_broken", False) or not self.alive():
                raise
            return False

    def prefill(self, ids: list[int], use_cache: bool = True, slot: int | None = None, progress=None,
                vision: list | None = None, marks: list[int] | None = None, session_id: str | None = None,
                cancel=None, postdecode: bool = False) -> int:
        """Prompt in den Zustand bringen: längster Rasterpunkt aus dem Speicher (LOAD), sonst kalt (RESET); den Rest
        mit SYNC/SYNCCP rechnen und dabei neue Rasterpunkte festhalten (vor der ersten Nutzernachricht, optionale
        cache_control-Marken und vor dem Prompt-Ende). Der Rest läuft in Stücken von CHUNK Tokens (Rasterpunkte); nur
        Speicher-Zugriffe stehen unter self.lock, jedes Stück nimmt die Leitung einzeln -> andere Slots kommen dazwischen.
        progress(done, total, eta_s | None) nach jedem Stück. -> wiederverwendete Tokens."""
        st = self.store
        sess = self._acquire() if slot is None else slot      # rewarm/Aufwärmen ohne Verifier: Slot des Threads
        self.chunks.pop(sess, None)
        self.pf_rate.pop(sess, None)
        vision = vision or []
        if vision:
            return self._prefill_vision(ids, use_cache, sess, progress, vision, marks=marks, session_id=session_id,
                                        cancel=cancel)
        if sess in getattr(self, "vis_slots", set()):
            # Phase 5: nach einem LOAD eines Bild-Snapshots bleibt das Layout am Slot (tobu-fnx hält es für gelöst) –
            # vor Text ausdrücklich lösen, sonst rechnete ein späterer RESET/SYNC mit alten Bildpositionen
            self.proc.call(VPROMPT, 0, slot=sess)
            self.vis_slots.discard(sess)
        if sess in self.loop_slots:               # Looped-Slot: kein Prefix-Speicher, SYNC behält den gemeinsamen Präfix
            return self._prefill_loop(ids, sess, progress, cancel=cancel)
        fu = self.first_user(ids)
        te = self.tools_end(ids, fu) if auto_tools_cp_enabled() else 0
        if not (te >= 1024 and (fu == 0 or fu - te >= 1024)):
            te = 0
        pin_mb = 0 if postdecode else pin_sys_mb()
        sys_marks = [x for x in (te, fu) if x >= GRID] if pin_mb > 0 else None
        use_msg = msg_cp_enabled() and not postdecode and self.use_store
        base_marks = [*(x for x in (te, fu) if x > 0), *(marks or ()), len(ids) - 1]
        with self.lock:
            g, snap = st.lookup(ids, count_pd=not postdecode) if (use_cache and self.use_store) else (0, None)
            if isinstance(snap, str):            # Treffer auf der SSD
                if not self._loadfile(snap, sess):
                    g, snap = 0, None
            elif snap is not None:
                self.proc.call(LOAD, snap, slot=sess)
            # Herkunft des Treffers fürs Protokoll (cache_src): ram | ssd | miss
            self.tl.cache_src = "miss" if snap is None else "ssd" if isinstance(snap, str) else "ram"
            if snap is None:
                self.proc.call(RESET, slot=sess)
            if not use_msg:
                pts = st.plan(ids, g, base_marks) if self.use_store else []
                cps = [st.new_slot() for _ in pts]
                cold_msg_pts: set[int] | None = None
                if session_id and fu >= GRID:
                    sys_g = (min(fu, len(ids) - 1) // GRID) * GRID
                    sk = st.key(ids, sys_g)
                    if sk in st.entries:
                        st._touch_session(session_id, sk, is_sys=True)
                if pin_mb > 0 and sys_marks:
                    for sm in sys_marks:
                        sg = (min(sm, len(ids) - 1) // GRID) * GRID
                        sk = st.key(ids, sg)
                        if sk in st.entries:
                            st._touch_auto_pin(sk, st.entries[sk]["mb"], pin_mb=pin_mb)
        if use_msg:
            # Scan außerhalb self.lock, damit andere Slots nicht blockiert werden
            extra_msg = self.msg_marks(ids, g, fu)
            with self.lock:
                base_pts = set(st.plan(ids, g, base_marks))
                pts = st.plan(ids, g, [*base_marks, *extra_msg])
                cold_msg_pts = {p for p in pts if p not in base_pts} or None
                cps = [st.new_slot() for _ in pts]
                if session_id and fu >= GRID:
                    sys_g = (min(fu, len(ids) - 1) // GRID) * GRID
                    sk = st.key(ids, sys_g)
                    if sk in st.entries:
                        st._touch_session(session_id, sk, is_sys=True)
                if pin_mb > 0 and sys_marks:
                    for sm in sys_marks:
                        sg = (min(sm, len(ids) - 1) // GRID) * GRID
                        sk = st.key(ids, sg)
                        if sk in st.entries:
                            st._touch_auto_pin(sk, st.entries[sk]["mb"], pin_mb=pin_mb)
        total, done, t0 = len(ids), g, time.perf_counter()
        while done < total:
            if cancel is not None and cancel():
                raise FnxError("cancelled")
            e = self._next_end(done, total, pts, self._chunk_now(sess))
            self.chunks[sess] = {"cached": g, "from": done, "to": e}
            if progress is not None:
                el = time.perf_counter() - t0
                progress(done, total, round((total - done) * el / (done - g), 1) if done > g and el > 0 else None)
            tc = time.perf_counter()
            mine = [(p, c) for p, c in zip(pts, cps) if done < p < e]
            if mine:
                r = self.proc.call(SYNCCP, len(mine), *[p for p, _ in mine], *[c for _, c in mine], *ids[:e], slot=sess)
                with self.lock:
                    st.add(ids, [p for p, _ in mine], [c for _, c in mine], r[2:2 + len(mine)],
                           session_id=session_id, sys_n=fu, postdecode=postdecode, sys_marks=sys_marks,
                           cold_points=cold_msg_pts)
            else:
                self.proc.call(SYNC, *ids[:e], slot=sess)
            dt = time.perf_counter() - tc
            if dt > 0:
                self.pf_rate[sess] = (e - done) / dt
            done = e
            if done < total:
                self._yield(sess, dt)
        if progress is not None:
            progress(total, total, 0.0)
        return g

    def warm_checkpoint(self, ids: list[int], mark: int, session_id: str | None = None, cancel=None) -> str:
        """Opt-in Post-Decode-Checkpoint (TOBU_FNX_POSTDECODE_CP=1): legt den Zustand am GRID-Rasterpunkt
        vor <|im_end|> per regulärem SYNCCP-Prefill im PrefixStore ab (bit-identisch zum Kaltstart).
        Nimmt einen freien Normal-Slot ohne zu blockieren und bricht bei neuer Echt-Anfrage sofort ab."""
        st = self.store
        if not self.use_store or st is None or not ids or mark < GRID:
            self.postdecode_stats["skipped"] += 1
            return "skipped"
        g = (min(mark, len(ids) - 1) // GRID) * GRID
        if g < GRID or g >= len(ids):
            self.postdecode_stats["skipped"] += 1
            return "skipped"
        if cancel is not None and cancel():
            self.postdecode_stats["cancelled"] += 1
            return "cancelled"
        sync_ids = ids[:g + 1]
        with self.lock:
            k = st.key(sync_ids, g)
            in_ram = k in st.entries
            in_disk = st.disk is not None and (
                st.disk.has_or_pending(k.hex()) if hasattr(st.disk, "has_or_pending") else st.disk.ready(k.hex())
            )
        if in_ram or in_disk:
            self.postdecode_stats["exists"] += 1
            return "exists"
        slot = self.free.try_get_normal()
        if slot is None:
            self.postdecode_stats["skipped"] += 1
            return "busy"
        t0 = time.perf_counter()
        self.tl.prio = False
        self.tl.aff = None
        self.tl.bg = True
        self.tl.loop = False
        self.tl.slot = slot
        with self.aff_lock:
            self.bg_slots.add(slot)
            self.pd_slots.add(slot)
        try:
            self.prefill(sync_ids, use_cache=True, slot=slot, marks=[g], session_id=session_id,
                         cancel=cancel, postdecode=True)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.postdecode_stats["saved"] += 1
            self.postdecode_stats["last_g"] = g
            self.postdecode_stats["last_ms"] = dt_ms
            return "saved"
        except FnxError as e:
            if str(e) == "cancelled" or (cancel is not None and cancel()):
                self.postdecode_stats["cancelled"] += 1
                return "cancelled"
            self.postdecode_stats["errors"] += 1
            return "error"
        except Exception:  # noqa: BLE001 – Hintergrund-Aufwärmen darf den Server nie stören
            self.postdecode_stats["errors"] += 1
            return "error"
        finally:
            self.leave()

    def _prefill_loop(self, ids: list[int], sess: int, progress, cancel=None) -> int:
        """Looped-Slot (T ≥ 2): Snapshots anderer Slots passen nicht (andere Zustandszahl bzw. anderes T), also kein
        Prefix-Speicher. tobu-fnx SYNC behält den Zustand, wenn er Präfix des Prompts ist (sonst von vorn); das erste
        Stück reicht deshalb mindestens bis zur Position des Slots. -> wiederverwendete Tokens (Schätzung: Position,
        wenn sie im Prompt liegt)."""
        self.tl.cache_src = "slot"
        with self.proc.hold():
            st_, body = self.proc._send(SELECT, [sess])
            if st_ != 0:
                raise FnxError(f"tobu-fnx SELECT {sess}: Status {st_}")
            self.proc.cur = sess
        pos = struct.unpack("<i", body[:4])[0] if len(body) >= 4 else 0
        total, done, t0 = len(ids), 0, time.perf_counter()
        first = True
        while done < total:
            if cancel is not None and cancel():
                raise FnxError("cancelled")
            e = min(total, done + max(1, self._chunk_now(sess)))
            if first and pos <= total:
                e = max(e, pos)
            first = False
            self.chunks[sess] = {"cached": 0, "from": done, "to": e}
            if progress is not None:
                progress(done, total, None)
            tc = time.perf_counter()
            self.proc.call(SYNC, *ids[:e], slot=sess)
            dt = time.perf_counter() - tc
            if dt > 0:
                self.pf_rate[sess] = (e - done) / dt
            done = e
            if done < total:
                self._yield(sess, dt)
        if progress is not None:
            progress(total, total, 0.0)
        return 0

    def urgent(self, sess: int) -> bool:
        """TOB-80: läuft (in einem anderen Slot) oder wartet (in der Zulassung) eine judge-Anfrage?"""
        if self._prio_other(sess):
            return True
        f = self.urgent_fn
        try:
            return bool(f()) if f is not None else False
        except Exception:  # noqa: BLE001 – Kennzahl, nie ein Grund für einen Fehler im Prefill
            return False

    def _prio_other(self, sess: int) -> bool:
        with self.aff_lock:
            return bool(self.prio_slots - {sess})

    def background_yield(self, sess: int) -> bool:
        """Korrektur 26.11.: background-Slot und irgendetwas anderes wartet (Zulassung) oder läuft (anderer Slot)?"""
        if sess not in self.bg_slots:
            return False
        if getattr(self, "enabled", 1) - self.free.qsize() > 1:
            return True
        f = self.others_fn
        try:
            return bool(f()) if f is not None else False
        except Exception:  # noqa: BLE001
            return False

    def _chunk_now(self, sess: int | None = None) -> int:
        """Größe des nächsten Prefill-Stücks, vor jedem Stück neu entschieden:
        - judge-Slot: ein großes Stück (sein Prompt ist klein; er soll nicht auf andere warten),
        - judge wartet/läuft woanders: CHUNK_URGENT (klein, die judge-Anfrage kommt nach höchstens einem kleinen Stück dran),
        - ein anderer Slot decodiert: so groß, dass das Stück etwa SLICE_S dauert (TOB-84, Decode-Lücken kurz halten),
        - allein im Server: CHUNK_ALONE (falls größer; mit reservierten judge-Sessions höchstens CHUNK_GUARDED),
          sonst CHUNK."""
        if sess is not None and sess in self.pd_slots:
            # Post-Decode-Warmup immer mit kleinen Stuecken (<= CHUNK_URGENT), damit echte Anfragen sofort uebernehmen.
            if CHUNK_URGENT > 0:
                c = min(CHUNK, CHUNK_URGENT) if CHUNK > 0 else CHUNK_URGENT
            else:
                c = CHUNK
            self.chunk_stats["postdecode"] += 1
            return c
        if CHUNK <= 0:
            return CHUNK
        big = max(CHUNK, CHUNK_ALONE)
        if sess is not None and sess in self.prio_slots:
            kind, c = "judge", big
        elif sess is not None and CHUNK_URGENT > 0 and self.urgent(sess):
            kind, c = "urgent", min(CHUNK, CHUNK_URGENT)
        elif sess is not None and CHUNK_URGENT > 0 and self.background_yield(sess):
            kind, c = "background", min(CHUNK, CHUNK_URGENT)
        elif sess is not None and SLICE_S > 0 and self.others_decoding(sess):
            kind, c = "shared", self._slice_chunk(sess)
        elif CHUNK_ALONE > CHUNK and self._busy_without_idle_live() <= 1:
            kind, c = "alone", CHUNK_ALONE
            if self.guarded and 0 < CHUNK_GUARDED < CHUNK_ALONE:
                kind, c = "guarded", CHUNK_GUARDED
        else:
            kind, c = "normal", CHUNK
        self.chunk_stats[kind] += 1
        return c

    def _busy_without_idle_live(self) -> int:
        """Belegte Slots ohne schlafende (idle) Live-Voice-Sessions, damit Agent-Prefill nicht unnötig klein stückelt."""
        with self.aff_lock:
            idle_live = len(self.live_slots - self.live_active_slots)
        return max(0, getattr(self, "enabled", 1) - self.free.qsize() - idle_live)

    def others_decoding(self, sess: int) -> bool:
        """TOB-84: decodiert gerade ein anderer Slot (gebündelter Decode oder aktiver Live-Voice-Decode)?"""
        with self.aff_lock:
            if self.live_active_slots - {sess}:
                return True
        bt = getattr(self, "batcher", None)
        if bt is None:
            return False
        with bt.cv:
            return bool(bt.decoding - {sess})

    def _slice_chunk(self, sess: int) -> int:
        """TOB-84: Stückgröße für etwa SLICE_S Sekunden nach dem Tempo des vorigen Stücks (erstes Stück: 2048)."""
        rate = getattr(self, "pf_rate", {}).get(sess)
        want = int(rate * SLICE_S) if rate else 2048
        return max(CHUNK_MIN, min(CHUNK, want // GRID * GRID))

    @staticmethod
    def _next_end(done: int, total: int, points: list[int], chunk: int) -> int:
        """Ende des nächsten Stücks ab `done` (wie _chunk_ends, aber Stück für Stück mit wählbarer Größe): Vielfaches
        von GRID ab einem Rasterpunkt, nie genau auf einem Checkpoint-Punkt, der letzte Rest in einem Stück."""
        if chunk <= 0 or total - done <= chunk:
            return total
        e = done + chunk
        while e in points:
            e += GRID
        return total if e >= total else e

    def _yield(self, sess: int, dt: float):
        if sess in self.prio_slots:              # TOB-80: judge gibt nichts ab
            return
        if CHUNK_URGENT > 0 and self._prio_other(sess):
            # judge läuft: ihr die Leitung lassen, solange sie decodiert oder auf die Leitung wartet (≤ YIELD_MAX_S)
            bt = self.batcher
            self.proc.yield_pipe(YIELD_MAX_S, busy=(lambda: bool(self.prio_slots & bt.decoding)) if bt is not None
                                 else (lambda: bool(self.prio_slots)))
            return
        if getattr(self, "enabled", 1) - self.free.qsize() > 1:
            # andere Slots aktiv: ihnen höchstens so lange wie dieses Stück die Leitung lassen (≤ YIELD_MAX_S)
            bt = self.batcher
            self.proc.yield_pipe(min(dt, YIELD_MAX_S),
                                 busy=(lambda: len(bt.decoding) > (sess in bt.decoding)) if bt is not None else None)

    def _prefill_vision(self, ids: list[int], use_cache: bool, sess: int, progress, vision: list,
                        marks: list[int] | None = None, session_id: str | None = None, cancel=None) -> int:
        """TOB-37 Phase 5: Prefix-Speicher auch hinter Bildern. Schlüssel mit Bild-Identitäten (PrefixStore.key);
        Gufo hält In-Pass-Checkpoints (SYNCCP) nur ohne Bild-Layout fest -> SYNC genau bis zum Punkt und SAVE. Treffer hinter einem Bild: erst das Layout (VPROMPT), dann LOAD
        (Gufo prüft die Bild-Identität des Snapshots gegen das Layout); Treffer davor: LOAD, dann VPROMPT (ein
        Text-Snapshot löst das Layout). Stückgrenzen an festen Stellen (Vielfache von CHUNK ab Prompt-Anfang, nie in
        einem Bild, dazu der Bildanfang und die Checkpoint-Punkte): kalt und mit Treffer rechnen hinter dem Treffer
        dieselben Stücke."""
        st = self.store
        cut = vision[0][1]
        with self.lock:
            g, snap = st.lookup(ids, vision) if (use_cache and self.use_store) else (0, None)
            img_hit = snap is not None and g > cut
            if img_hit:
                self._vprompt(sess, vision)
            if isinstance(snap, str):
                if not self._loadfile(snap, sess):
                    g, snap, img_hit = 0, None, False
            elif snap is not None:
                try:
                    self.proc.call(LOAD, snap, slot=sess)
                except FnxError as e:            # Bild-Snapshot passt nicht zum Layout: Eintrag weg, Text-Treffer davor
                    print(f"Prefix-Speicher: Bild-Snapshot bei {g} verworfen ({e}); Bilder "
                          f"{[(off, img.gh, img.gw) for img, off in vision]}", flush=True)
                    st.drop_point(ids, g, vision)
                    g, snap = st.lookup(ids[:cut + 1]) if (use_cache and self.use_store) else (0, None)
                    img_hit = False
                    if isinstance(snap, str):
                        if not self._loadfile(snap, sess):
                            g, snap = 0, None
                    elif snap is not None:
                        try:
                            self.proc.call(LOAD, snap, slot=sess)
                        except FnxError:
                            g, snap = 0, None
            self.tl.cache_src = "miss" if snap is None else "ssd" if isinstance(snap, str) else "ram"
            if snap is None:
                self.proc.call(RESET, slot=sess)
            elif img_hit:
                # die Engine setzt beim Wiederherstellen das Layout des Snapshots (nur Bilder vor dem Punkt) – spätere
                # Bilder dieser Anfrage fehlten dann (falsche Positionen); vollständiges Layout erneut anhängen
                self._vprompt(sess, vision)
            fu = self.first_user(ids)
            pts = st.plan(ids, g, [fu, *(marks or ()), len(ids) - 1], vision) if self.use_store else []
            cps = [st.new_slot() for _ in pts]
        total, done, t0 = len(ids), g, time.perf_counter()
        ends = self._vision_ends(g, total, vision, pts)
        if not img_hit:                          # Layout vor dem ersten Stück (nach einem Text-LOAD, der es löst)
            self._vprompt(sess, vision)
        for i, e in enumerate(ends):
            if cancel is not None and cancel():
                raise FnxError("cancelled")
            self.chunks[sess] = {"cached": g, "from": done, "to": e}
            if progress is not None:
                el = time.perf_counter() - t0
                progress(done, total, round((total - done) * el / (done - g), 1) if done > g and el > 0 else None)
            tc = time.perf_counter()
            self.proc.call(SYNC, *ids[:e], slot=sess)
            for p_, c_ in [(p, c) for p, c in zip(pts, cps) if p == e]:   # Zustand genau am Punkt sichern
                r = self.proc.call(SAVE, c_, slot=sess)
                b = (r[0] & 0x7fffffff) | (r[1] << 31)
                with self.lock:
                    st.add(ids, [p_], [c_], [(b + (1 << 20) - 1) >> 20], vision,
                           session_id=session_id, sys_n=fu)
            dt = time.perf_counter() - tc
            done = e
            if done < total:
                self._yield(sess, dt)
        if progress is not None:
            progress(total, total, 0.0)
        return g

    @staticmethod
    def _vision_ends(start: int, total: int, vision: list, points: list[int]) -> list[int]:
        """Feste Stückgrenzen für Prompts mit Bildern, alle (außer dem Prompt-Ende) auf Vielfachen von GRID: Gufos
        Stückgrenzen sind nur dort bitgleich zum Durchlauf in einem Stück – so rechnen kalt und mit Treffer gleich, auch
        wenn hinter dem Treffer ein neues Bild steht. Vielfache von CHUNK ab Prompt-Anfang; fällt eine Grenze in ein
        Bild, rückt sie auf den Rasterpunkt davor (oder, falls der nicht hinter start liegt, auf den danach)."""
        spans = [(off, off + img.tokens) for img, off in vision]
        cuts = set(points)
        if CHUNK > 0:
            for e in range((start // CHUNK + 1) * CHUNK, total, CHUNK):
                for a, b in spans:
                    if a < e < b:
                        lo = (a // GRID) * GRID
                        e = lo if lo > start else -(-b // GRID) * GRID
                cuts.add(e)
        return sorted(x for x in cuts if start < x < total) + [total]

    @staticmethod
    def _image_ends(start: int, total: int, vision: list) -> list[int]:
        """Stückgrenzen ab dem ersten Bild: nie mitten in einem Bild (Embeddings je Bild am Stück)."""
        spans = [(off, off + img.tokens) for img, off in vision]
        if CHUNK <= 0:
            return [total]
        ends, e = [], start + CHUNK
        while e < total:
            for a, b in spans:
                if a < e < b:
                    e = b
            if e >= total:
                break
            ends.append(e)
            e += CHUNK
        return ends + [total]

    @staticmethod
    def _chunk_ends(start: int, total: int, points: list[int]) -> list[int]:
        """Stückgrenzen (Vielfache von GRID ab einem Rasterpunkt) bis total; nie genau auf einem Checkpoint-Punkt
        (jeder Punkt liegt echt innerhalb eines Stücks)."""
        if CHUNK <= 0 or total - start <= CHUNK:
            return [total]
        ends, e = [], start + CHUNK
        while e < total:
            while e in points:
                e += GRID
            if e >= total:
                break
            ends.append(e)
            e += CHUNK
        return ends + [total]

    def persist_hot(self, budget_s: float = 20.0) -> int:
        """Stopp: heiße Prefix-Einträge auf die SSD (falls TOBU_FNX_DISK_DIR), insgesamt durch budget_s begrenzt."""
        deadline = time.monotonic() + max(0.0, float(budget_s))
        if not self.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            self.last_persist_hot = {
                "completed": 0, "accepted": 0, "declined": 0, "oversize": 0,
                "unfinished": 0, "failed": 0, "skipped_budget": 0, "lock_timeout": True,
            }
            return 0
        try:
            n = self.store.persist_hot(max(0.0, deadline - time.monotonic()))
            self.last_persist_hot = dict(getattr(self.store, "last_persist_hot", {}))
            return n
        finally:
            self.lock.release()

    def expert_usage(self, reset: bool = True) -> dict | None:
        """kaizen 2: Expertennutzung seit dem letzten Lesen (tobu-fnx USAGE, prozessweit über alle Slots) ->
        {"layers", "experts", "counts": uint32 [3 Phasen][layers][experts], "overlap": weitere belegte Slots} oder
        None, wenn tobu-fnx nicht zählt (TOBU_FNX_EXPERT_USAGE)."""
        r = self.proc.call(USAGE, 1 if reset else 0, raw=True)
        layers, experts = struct.unpack("<ii", r[:8])
        if not layers:
            return None
        c = np.frombuffer(r[8:], dtype="<u4").reshape(3, layers, experts).copy()
        busy = getattr(self, "enabled", 1) - self.free.qsize() if getattr(self, "free", None) is not None else 1
        return {"layers": layers, "experts": experts, "counts": c, "overlap": max(0, busy - 1)}

    def alive(self) -> bool:
        """Läuft tobu-fnx noch und ist die IPC-Leitung synchron? (OOM-Kill oder Protokoll-Desync -> False -> Exit 70)."""
        if getattr(self.proc, "_broken", False):
            return False
        sub = getattr(self.proc, "p", None)
        return sub is None or sub.poll() is None

    def request_cancel(self) -> None:
        ev = getattr(self, "_closing", None)
        if ev is not None:
            ev.set()

    def mem_bytes(self) -> int:
        return 0

    def close(self, timeout: float = 10.0) -> bool:
        # 1) Stopp signalisieren ohne unbegrenztes Warten auf _ccv (ein laufendes remember_output/clear_store_scope
        #    kann _ccv halten, während es auf IPC wartet -> erst den Kindprozess/Container beenden, das entsperrt IPC!).
        if getattr(self, "_closing", None) is not None:
            self._closing.set()
        self._cstop = True
        exited = bool(self.proc.close(timeout=timeout))
        # 2) Korpus-Worker begrenzt wecken (nie blockieren!)
        if getattr(self, "_cthread", None) is not None and getattr(self, "_clock", None) is not None:
            if self._clock.acquire(timeout=0.5):
                try:
                    self._cstop = True
                    self._ccv.notify_all()
                finally:
                    self._clock.release()
        # 3) .owner.lock erst freigeben, wenn Kind UND Engine-Container bestätigt beendet sind!
        if getattr(self, "store", None) is not None and getattr(self.store, "disk", None) is not None:
            if hasattr(self.store.disk, "close"):
                if exited:
                    self.store.disk.close()
                else:
                    print("Prefix-Speicher: Engine-Container nicht bestätigt beendet – .owner.lock bleibt gehalten",
                          flush=True)
        return exited


class _Call:
    """FnxProc mit festem Slot (alle Session-Befehle eines Verifiers gehen an seine Session)."""

    def __init__(self, proc: FnxProc, slot: int):
        self.proc, self.slot = proc, slot

    def call(self, cmd: int, *data: int, raw: bool = False):
        return self.proc.call(cmd, *data, raw=raw, slot=self.slot)


class _Verifier:
    def __init__(self, fe: FlashNextEngine, slot: int = 0):
        self.fe, self.slot = fe, slot
        self.p = _Call(fe.proc, slot)
        self.queue: list[int] = []        # festgeschriebene, noch nicht gemeldete Tokens (Strom)
        self.stopped = False              # die Engine hat am Stop-Token angehalten
        self.mode = "fresh"               # fresh (vor dem ersten Schritt) | stream | step
        self.forced = False               # force_step(): ganze Anfrage im Schritt-Modus
        self.pending: int | None = None   # Schritt: gewähltes, noch nicht eingespeistes Token
        self.reuse = 0
        self.config: dict | None = None   # Einstellungen je Anfrage (Server: _native_config), None = greedy ohne alles
        self.use_cache = True             # der Server setzt False für Kaltstarts je Anfrage (cache_prompt: false)
        self.use_mtp = True
        self.plain = False                # Sampling ohne Entwürfe: jede Engine-Runde liefert genau ein Token (kein MTP)
        self.progress = None              # Server: Prefill-Fortschritt (done, total, eta_s) für Kennzahlen/Strom
        self.cancel = None                # Server: Abbruchprüfung zwischen Prefill-Stücken
        self.vision: list | None = None   # TOB-37: [(media.Image, Offset)] der Anfrage
        self.cache_marks: list[int] | None = None   # cache_control-Rasterpunkte der Anfrage
        self.session_id: str | None = None          # Sitzungs-Token für Compaction-Pinning/Verdrängung
        self.stats = {"cycles": 0, "drafted": 0, "accepted": 0}
        # Restbudget je Engine-Runde wie Gufos Runner (verbleibende max_tokens der Anfrage): erst ein großes Budget
        # erlaubt die breite Copy-Prüfung der Engine (bis 64 Zeilen, Code/JSON); der Server setzt budget = max_tokens.
        self.budget = 4096
        self.given = 0                    # an den Decoder gelieferte Tokens

    def draft_diff(self) -> dict | None:
        """B: Entwurfszähler dieser Antwort je Quelle (Differenz seit start()). Angenommene Tokens: mtp = Kette des
        MTP-Kopfs, history = Kopie aus dem eigenen Verlauf, link = Kopie aus tobu-link-Dateien, store = Kopie aus dem
        Speicher früherer Antworten; cycles je Quelle für die Ersparnis-Schätzung."""
        d0 = getattr(self, "ds0", None)
        d1 = self.fe.draft_stats(self.slot) if d0 is not None else None
        if d1 is None:
            return None
        d = {k: d1[k] - d0[k] for k in d1}
        if any(x < 0 for x in d.values()):      # Session zwischendurch zurückgesetzt: keine verlässliche Differenz
            return None
        copy_c = d["lookup_cycles"] if d["lookup_accepted"] > 0 else 0
        link_c = d["corpus_cycles"] if d["corpus_accepted"] > 0 else 0
        store_c = d["store_cycles"] if d["store_accepted"] > 0 else 0
        ext_a, ext_c = d["corpus_accepted"] + d["store_accepted"], link_c + store_c
        hist_a = max(0, d["lookup_accepted"] - ext_a)
        hist_c = max(0, copy_c - ext_c) if hist_a > 0 else 0
        return {"cycles": d["cycles"], "accepted": d["accepted"],
                "mtp": d["accepted"] - d["lookup_accepted"], "history": hist_a,
                "link": d["corpus_accepted"], "store": d["store_accepted"],
                "copy_cycles": copy_c, "link_cycles": link_c, "store_cycles": store_c,
                "history_cycles": hist_c, "dflash_cycles": d["dflash_cycles"]}

    # Zustand: `pending` ist das zuletzt gelieferte Token, noch NICHT eingespeist; LOGITS ist die Zeile, aus der es
    # gewählt wurde (tobu-Bedeutung von logits()/resample(), wie engine_tobu). Im Strom liefert eine Engine-Runde das
    # gewählte Token selbst wieder als erstes – es muss pending gleichen (beide greedy aus derselben Zeile).

    def start(self, prompt_ids: list[int]) -> int:
        n_ctx = self.fe.slot_len[self.slot] if self.slot < len(getattr(self.fe, "slot_len", ())) else self.fe.max_len
        if len(prompt_ids) + 64 > n_ctx:
            raise ValueError(f"Prompt {len(prompt_ids)} Tokens > max_len {n_ctx} (Slot {self.slot})")
        self.p.call(CONFIG, *_words(json.dumps(self.config or {}, ensure_ascii=False)))
        self.fe.tl.cache_src = None
        self.reuse = self.fe.prefill(prompt_ids, self.use_cache, slot=self.slot, progress=self.progress,
                                     vision=self.vision, marks=self.cache_marks, session_id=self.session_id,
                                     cancel=self.cancel)
        self.cache_src = getattr(self.fe.tl, "cache_src", None)      # None (Bild-Weg): der Server leitet es ab
        # B: Entwurfszähler erst nach dem Prefill (RESET/LOAD/LOADFILE setzen die Zähler der Session zurück; der Prefill
        # selbst entwirft nichts)
        self.ds0 = self.fe.draft_stats(self.slot)
        self.queue, self.stopped = [], False
        if self.forced:                   # Schritt-Modus (Hüllen mit Logits): erstes Token = argmax der Zeile
            self.mode = "step"
            self.pending = self._argmax()
            self.given = 1
            return self.pending
        # Strom: das erste Token wählt die Engine selbst (Grammatik, Denk-Budget, Sampling gelten schon). PEEK zeigt es
        # sofort nach dem Prefill (kurze TTFT); die erste Runde liefert es dann als erstes Token wieder (geprüft).
        self.mode = "stream"
        self.pending = self.p.call(PEEK)[0]
        self.given = 1
        return self.pending

    def probe_config(self, config: dict) -> bool:
        """Nimmt die Engine diese Einstellungen an (z. B. ein JSON-Schema, das Gufos JsonConstraint nicht kompiliert)?
        Der Server fällt sonst für diese Anfrage auf die Python-Hülle zurück (Produktionsrechner 20.11.: Quarantäne-Schema -> 500)."""
        try:
            self.p.call(CONFIG, *_words(json.dumps(config or {}, ensure_ascii=False)))
            return True
        except FnxError:
            return False

    def _argmax(self) -> int:
        return int(np.argmax(np.frombuffer(self.p.call(LOGITS, raw=True), dtype=np.float32)))

    # ---- Strom (greedy, Engine-Runden mit MTP)
    def _round(self, max_tokens: int) -> int:
        r = self.fe.round(self.slot, max(1, max_tokens))
        stop, n = r[0], r[1]
        toks = r[2:2 + n]
        c, d, a = r[2 + n:5 + n]
        if self.pending is not None:       # erste Runde nach start: das per PEEK gelieferte Token kommt zuerst
            if not toks or toks[0] != self.pending:
                raise FnxError(f"Engine wählte {toks[:1]} statt {self.pending} (PEEK)")
            toks, self.pending = toks[1:], None
        self.stats["cycles"] += c
        self.stats["drafted"] += d
        self.stats["accepted"] += a
        self.queue += toks
        if stop:
            self.stopped = True
            if self.fe.batcher is not None:
                self.fe.batcher.part(self.slot)
        return n

    def finish(self):
        """Sofort aus dem Step-Batcher abmelden (auch bei max_tokens, cancel, StopFilter, repetition)."""
        if self.fe.batcher is not None:
            self.fe.batcher.part(self.slot)

    def _fill(self, want: int):
        while len(self.queue) < want and not self.stopped:
            left = max(1, self.budget - self.given - len(self.queue) + 1)   # +1: das offene Token zählt mit
            if self._round(1 if self.plain else left if self.use_mtp else want - len(self.queue) + 1) == 0:
                break

    def self_draft(self, field: str = "free", kind: str = "text") -> list[int]:
        if self.mode == "step":
            return []
        self._fill(2)
        return list(self.queue[:-1]) if len(self.queue) >= 2 else []

    def verify(self, draft: list[int]) -> tuple[int, int]:
        if self.mode == "step":
            return self._verify_step()
        self._fill(len(draft) + 1)
        n = 0
        while n < len(draft) and n < len(self.queue) and draft[n] == self.queue[n]:
            n += 1
        if n >= len(self.queue):           # Engine hat angehalten (Stop/Kontext)
            del self.queue[:n]
            return n, self.fe.eos
        nxt = self.queue[n]
        del self.queue[:n + 1]
        self.given += n + 1
        return n, nxt

    # ---- Schritt (Sampling, Formatgrammatik, Denk-Budget)
    def force_step(self):
        """Der Server setzt Hüllen um den Verifier (Denk-Budget, Formatgrammatik, Sampling), die Logits je Position
        brauchen oder Tokens ersetzen: dann von Anfang an im Schritt-Modus rechnen (ohne MTP, bis E4)."""
        self._to_step()
        self.forced = True

    def _to_step(self):
        if self.mode == "stream":
            raise FnxError("Logits nach Beginn des Token-Stroms (Engine-Anbindung)")
        self.mode = "step"

    def logits(self, row: int | None = None):
        self._to_step()
        return np.frombuffer(self.p.call(LOGITS, raw=True), dtype=np.float32).copy()

    def resample(self, tok: int):
        self._to_step()
        self.pending = tok

    def _verify_step(self) -> tuple[int, int]:
        self.p.call(EVAL, self.pending)
        self.pending = self._argmax()
        self.given += 1
        return 0, self.pending
