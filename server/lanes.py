"""Priority lanes: admit requests to engine slots with class-based priority ordering.

Ohne Vorrang wartet jede Anfrage FIFO im Thread-Pool (JOBS[0]). Sind alle Slots mit langen Agenten-Aufträgen belegt,
läuft der Richter des Guards in seine Zeitgrenze und der Guard macht daraus „ask“. Lanes ersetzt die FIFO-Warteschlange:

- normal: höchstens `normal` Anfragen gleichzeitig (wie --slots), Reihenfolge FIFO wie bisher.
- Vorrang: darf jeden freien Platz nehmen, auch die `reserved` zusätzlichen Slots (--priority-slots, eigene Sessions
  der Engine), die normale Anfragen nie bekommen. Ist kein Platz frei, steht die Anfrage vor allen normalen in der
  Warteschlange (Vorrang vor FIFO, untereinander FIFO).

Die Engine hat `normal + reserved` Slots; Lanes lässt nie mehr Anfragen gleichzeitig zu, also wartet keine Anfrage in
der Engine selbst auf einen Slot (flashnext: free-Queue, tobu/family: Sched). Der Pool hat genau so viele Threads.

PriorityAuth: Vorrang nur für berechtigte Aufrufer – Schlüssel (Header X-Tobu-Priority-Key, SHA-256 in einer Datei im
Format der Guard-Tokens „<name> <sha256>“, wird bei Änderung neu gelesen) oder Peer-Adresse (TCP, nie X-Forwarded-For).
Ein beliebiger Client kann sich so nicht vordrängeln; der Header allein wird ignoriert (und gezählt).

TOB-80 (Plan docs/PLAN-scheduling.md): Klassen statt Ja/Nein. `judge` > `customer` > `chat` > `batch`.
- judge: streng zuerst, darf die reservierten Slots nehmen (wie bisher „Vorrang“).
- customer/chat/batch: gewichtet fair (WFQ, virtuelle Zeit je Klasse, Standard 4 : 2 : 1), innerhalb einer Klasse
  reihum je Client (Round-Robin, ein Client mit 20 Aufträgen verdrängt den zweiten nicht).
- Altern: wartet der älteste Auftrag einer Klasse länger als `aging_s`, startet er vor der WFQ-Wahl (kein Verhungern).
- Deckel laufender Anfragen je Klasse (`max_running`), begrenzte Schlange je Klasse (`queue_max` -> QueueFull sofort)
  und höchste Wartezeit je Klasse (`queue_wait` -> on_drop("wait") statt Timeout beim Client).
- background (Korrektur 26.11.): unter batch, nur im Leerlauf – startet nur, wenn in keiner anderen Klasse etwas
  wartet; kein Altern, kein WFQ-Gewicht. Laufende background-Arbeit wird nicht abgebrochen (die Engine gibt ihr kleine
  Prefill-Stücke, sobald etwas anderes wartet: others_waiting).
- retry_after(): Retry-After für 429/529 aus der Schlange (Wartende vor der Anfrage in gleicher/höherer Klasse, je
  Wartendem der p50 der Bedienzeiten seiner Klasse, geteilt durch die Slots), 1..120 s. TOB-82: p50 je Klasse
  (Rückfall: p50 über alle Klassen, dann der Wert des Servers) – kurze judge-Anfragen bekommen kein Retry-After aus
  den langen Agenten-Aufträgen.
- cancel(tag): Client weg, solange der Auftrag noch wartet -> aus der Schlange, on_drop("gone").
Die Klasse kommt nur aus geprüfter Identität (PriorityAuth.identify, Server), nie aus Inhalt oder Header allein.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import itertools
import math
import os
import threading
import time


CLASSES = ("judge", "customer", "chat", "batch", "background")      # Rang = Index (0 = höchster)
WFQ = ("customer", "chat", "batch")                   # gewichtet fair; judge streng davor, background nur im Leerlauf
DEFAULT_WEIGHTS = {"customer": 4.0, "chat": 2.0, "batch": 1.0}
RETRY_MIN_S, RETRY_MAX_S = 1, 120


def parse_class_map(spec, cast=float, what: str = "") -> dict:
    """„customer=4,chat=2“ (auch mehrfach angegeben, Liste) -> {klasse: wert}; unbekannte Klasse = ValueError."""
    out = {}
    for part in (spec if isinstance(spec, (list, tuple)) else [spec or ""]):
        for kv in str(part or "").split(","):
            if not kv.strip():
                continue
            k, _, v = kv.partition("=")
            k = k.strip().lower()
            if k not in CLASSES or not v.strip():
                raise ValueError(f"{what or 'Klasse'}: {kv.strip()!r} (erwartet <klasse>=<wert>, Klassen {'/'.join(CLASSES)})")
            out[k] = cast(v)
    return out


class QueueFull(Exception):
    """Schlange der Klasse voll: Server antwortet sofort 429/529 mit Retry-After."""

    def __init__(self, cls: str, waiting: int):
        super().__init__(f"tobu queue full for class {cls}: {waiting} waiting")
        self.cls, self.waiting = cls, waiting


def _pcts(xs) -> tuple:
    w = sorted(xs)
    if not w:
        return None, None
    return w[len(w) // 2], w[min(len(w) - 1, round(0.95 * (len(w) - 1)))]


class Lanes:
    def __init__(self, pool, normal: int, reserved: int = 0, weights: dict | None = None,
                 queue_max: dict | None = None, queue_wait: dict | None = None, max_running: dict | None = None,
                 aging_s: float = 0.0, default_class: str = "chat", clock=time.monotonic):
        self.pool = pool                       # ThreadPoolExecutor mit normal + reserved Threads
        self.normal, self.reserved = max(1, int(normal)), max(0, int(reserved))
        self.total = self.normal + self.reserved
        self.lock = threading.Lock()
        # Korrektur 2: monotone Uhr (eine Zeitumstellung/NTP-Sprung lässt sonst alle Wartenden auf einmal ablaufen
        # oder nie). Test: falsche Uhr (Wartezeiten, Bedienzeiten, Retry-After)
        self.clock = clock
        self.weights = {c: max(1e-3, float((weights or {}).get(c, DEFAULT_WEIGHTS.get(c, 1.0)))) for c in WFQ}
        self.queue_max = {c: int(v) for c, v in (queue_max or {}).items() if int(v) > 0}
        self.queue_wait = {c: float(v) for c, v in (queue_wait or {}).items() if float(v) > 0}
        self.max_running = {c: int(v) for c, v in (max_running or {}).items() if int(v) > 0}
        # Korrektur 2 (Deckel judge): judge nimmt ohne Angabe höchstens die reservierten Slots + 1 normalen – ein
        # Schlüsselinhaber mit vielen judge-Anfragen belegt so nie alle normalen Slots. --class-max-running judge=N.
        self.max_running.setdefault("judge", self.reserved + 1)
        self.aging_s = float(aging_s or 0)
        self.default_class = default_class if default_class in CLASSES else "chat"
        # je Klasse: Client -> deque der Aufträge; Reihenfolge der Clients = Round-Robin
        self.q: dict[str, collections.OrderedDict] = {c: collections.OrderedDict() for c in CLASSES}
        self.n_wait = {c: 0 for c in CLASSES}
        self.run = {c: 0 for c in CLASSES}
        self.vt = {c: 0.0 for c in CLASSES}    # WFQ: virtuelle Zeit je Klasse
        self.vnow = 0.0
        self.seq = itertools.count()
        self.run_n = self.run_p = 0            # laufend: auf normalen Plätzen (nicht judge) / judge
        self.n_prio = self.n_jump = self.n_reserved = 0   # Zähler für /tobu/metrics (wie bisher)
        self.stats = {c: {"admitted": 0, "rejected_full": 0, "rejected_wait": 0, "aged": 0, "gone": 0,
                          "wait_ms": collections.deque(maxlen=200)} for c in CLASSES}
        self.wait_ms = self.stats["judge"]["wait_ms"]     # alte Kennzahl: Wartezeit der Vorrang-Anfragen
        self.service_s = collections.deque(maxlen=50)     # Bedienzeiten der letzten Aufträge (Retry-After)
        self.service_cls = {c: collections.deque(maxlen=50) for c in CLASSES}   # TOB-82: dieselben je Klasse
        self._reaper = None

    # ------------------------------------------------------------------------------------------ Zulassung
    def submit(self, fn, prio: bool = False, cls: str | None = None, client: str = "", on_drop=None,
               tag=None) -> None:
        """Auftrag einreihen. cls None: judge bei prio, sonst default_class. QueueFull, wenn die Schlange der Klasse
        voll ist (nichts eingereiht). on_drop(grund, wartezeit_s) wird aufgerufen, wenn der Auftrag nie startet
        (queue_wait überschritten); fn läuft dann nicht."""
        cls = cls if cls in CLASSES else ("judge" if prio else self.default_class)
        item = {"cls": cls, "client": str(client or ""), "seq": next(self.seq), "fn": fn, "t_in": self.clock(),
                "on_drop": on_drop, "tag": tag}
        with self.lock:
            lim = self.queue_max.get(cls)
            if lim is not None and self.n_wait[cls] >= lim:
                self.stats[cls]["rejected_full"] += 1
                raise QueueFull(cls, self.n_wait[cls])
            if cls in WFQ and self.n_wait[cls] == 0 and self.run[cls] == 0:
                # Klasse wird aktiv: kein angespartes Guthaben aus der Leerlaufzeit (WFQ)
                self.vt[cls] = max(self.vt[cls], self.vnow)
            self.q[cls].setdefault(item["client"], collections.deque()).append(item)
            self.n_wait[cls] += 1
            if cls == "judge":
                self.n_prio += 1
            gone = self._pump()
            if self.queue_wait and self._reaper is None:
                self._reaper = threading.Thread(target=self._reap, name="tobu-lanes-reaper", daemon=True)
                self._reaper.start()
        self._fire(gone, "wait")

    def _eligible(self, c: str) -> bool:
        if not self.n_wait[c] or self.run_n + self.run_p >= self.total:
            return False
        mr = self.max_running.get(c)
        if mr is not None and self.run[c] >= mr:
            return False
        if c == "judge":
            return True
        if self.run_n >= self.normal:
            return False
        if c == "background" and any(self.n_wait[k] for k in CLASSES if k != "background"):
            return False                       # nur im Leerlauf: wartet irgendetwas anderes, startet background nie
        return True

    @staticmethod
    def _head(od) -> dict:
        return next(iter(od.values()))[0]

    def _oldest(self, c: str) -> dict:
        return min((d[0] for d in self.q[c].values()), key=lambda x: x["seq"])

    def _choose(self, now: float, vt: dict | None = None):
        """Klasse des nächsten Starts (unter self.lock) oder None; -> (klasse, gealtert)."""
        if self._eligible("judge"):
            return "judge", False
        cand = [c for c in WFQ if self._eligible(c)]
        if not cand:
            return ("background", False) if self._eligible("background") else (None, False)
        if self.aging_s > 0:
            aged = [(self._oldest(c)["t_in"], c) for c in cand if now - self._oldest(c)["t_in"] >= self.aging_s]
            if aged:
                return min(aged)[1], True
        vt = self.vt if vt is None else vt
        return min(cand, key=lambda c: (vt[c], CLASSES.index(c))), False

    def _take(self, c: str) -> dict:
        od = self.q[c]
        client, dq = next(iter(od.items()))
        it = dq.popleft()
        if dq:
            od.move_to_end(client)             # Round-Robin: dieser Client stellt sich hinten an
        else:
            del od[client]
        self.n_wait[c] -= 1
        return it

    def _pump(self) -> list:
        """Startet, was Platz hat (unter self.lock). Vorher fliegt aus der Schlange, was queue_wait schon überschritten
        hat (Korrektur 2: der Wecker läuft nur alle 0,25 s, sonst startete ein abgelaufener Auftrag doch noch, obwohl
        der Client gleich danach 429/529 bekäme bzw. schon aufgegeben hat). -> abgelaufene Aufträge; der Aufrufer meldet
        sie NACH dem Lock über _fire."""
        gone = self._expired(self.clock())
        while True:
            now = self.clock()
            c, aged = self._choose(now)
            if c is None:
                return gone
            it = self._take(c)
            st = self.stats[c]
            st["admitted"] += 1
            st["aged"] += aged
            st["wait_ms"].append(round((now - it["t_in"]) * 1000))
            if c == "judge":
                # reservierter Slot: die normalen sind voll; vorgedrängelt: ältere andere Anfragen warten noch
                if self.run_n + self.run_p >= self.normal:
                    self.n_reserved += 1
                if any(d[0]["seq"] < it["seq"] for k in CLASSES[1:] for d in self.q[k].values()):
                    self.n_jump += 1
                self.run_p += 1
            else:
                if c in WFQ:
                    self.vnow = self.vt[c]
                    self.vt[c] += 1.0 / self.weights[c]
                self.run_n += 1
            self.run[c] += 1
            self.pool.submit(self._wrap, it["fn"], c)

    def _wrap(self, fn, c: str) -> None:
        t0 = self.clock()
        try:
            fn()
        finally:
            with self.lock:
                d = max(0.0, self.clock() - t0)
                self.service_s.append(d)
                self.service_cls[c].append(d)
                self.run[c] -= 1
                if c == "judge":
                    self.run_p -= 1
                else:
                    self.run_n -= 1
                gone = self._pump()
            self._fire(gone, "wait")

    def _reap(self) -> None:
        """Wecker: Aufträge über queue_wait ihrer Klasse aus der Schlange nehmen und melden (on_drop)."""
        while True:
            time.sleep(0.25)
            self.expire()

    def cancel(self, tag) -> bool:
        """Client weg, solange der Auftrag (tag) noch wartet: aus der Schlange nehmen, on_drop("gone", wartezeit).
        False, wenn er nicht (mehr) wartet – dann läuft er schon bzw. ist fertig (der Server bricht ihn über flag ab)."""
        if tag is None:
            return False
        hit = None
        with self.lock:
            for c in CLASSES:
                for client, dq in self.q[c].items():
                    for x in dq:
                        if x["tag"] == tag:
                            hit = x
                            break
                    if hit:
                        dq.remove(hit)
                        if not dq:
                            del self.q[c][client]
                        self.n_wait[c] -= 1
                        self.stats[c]["gone"] += 1
                        break
                if hit:
                    break
            gone = self._pump() if hit else []   # ein background-Auftrag kann jetzt dran sein
        self._fire(gone, "wait")
        if hit is None:
            return False
        self._fire([hit], "gone")
        return True

    def _fire(self, items, why: str) -> None:
        """on_drop(why, wartezeit) je Auftrag – außerhalb des Locks (der Server ruft darin retry_after)."""
        now = self.clock()
        for x in items:
            if x["on_drop"] is not None:
                try:
                    x["on_drop"](why, now - x["t_in"])
                except Exception as e:  # noqa: BLE001 – ein kaputter Rückruf hält Wecker/Zulassung nicht an
                    print(f"Lanes: on_drop fehlgeschlagen ({type(e).__name__}: {e})", flush=True)

    def retry_after(self, cls: str, fallback: float = 5.0) -> int:
        """Retry-After in Sekunden für eine abgewiesene Anfrage der Klasse cls: Wartende in gleicher oder höherer
        Klasse (background: alle) plus diese Anfrage, jede mit dem p50 der letzten Bedienzeiten ihrer Klasse (TOB-82;
        Klasse ohne Messwerte: p50 über alle Klassen), geteilt durch die Slots der Klasse. Ganz ohne Messwerte:
        fallback (Server: TOBU_QUEUE_RETRY_AFTER_S). Ganzzahlig, 1..120."""
        cls = cls if cls in CLASSES else self.default_class
        with self.lock:
            r = CLASSES.index(cls)
            g = _pcts(self.service_s)[0]
            if g is None:
                est = None
            else:
                p50 = {k: _pcts(self.service_cls[k])[0] for k in CLASSES[:r + 1]}
                work = sum(self.n_wait[k] * (p50[k] if p50[k] is not None else g) for k in CLASSES[:r + 1])
                work += p50[cls] if p50[cls] is not None else g
                # Parallelität der Klasse: judge bis zu allen Slots, sonst die normalen – jeweils höchstens ihr Deckel
                # (--class-max-running); Korrektur 3: vorher galt der Deckel nur für judge
                cap = self.total if cls == "judge" else self.normal
                slots = min(cap, self.max_running.get(cls, cap))
                est = work / max(1, slots)
        if est is None:
            est = float(fallback)
        return int(min(RETRY_MAX_S, max(RETRY_MIN_S, math.ceil(est))))

    def expire(self, now: float | None = None) -> int:
        now = self.clock() if now is None else now
        with self.lock:
            gone = self._expired(now)
            if gone:
                # Korrektur 3: ein abgelaufener Wartender kann der einzige Grund gewesen sein, warum etwas (z. B.
                # background) neben einem freien Slot nicht startete -> sofort nachziehen, nicht erst beim nächsten Ereignis
                gone += self._pump()
        self._fire(gone, "wait")
        return len(gone)                       # _pump liefert nur weitere abgelaufene Aufträge

    def _expired(self, now: float) -> list:
        """Aufträge über queue_wait ihrer Klasse aus der Schlange nehmen (unter self.lock) -> Liste."""
        gone = []
        for c, lim in self.queue_wait.items():
            for client in list(self.q[c]):
                dq = self.q[c][client]
                keep = collections.deque(x for x in dq if now - x["t_in"] < lim)
                for x in dq:
                    if now - x["t_in"] >= lim:
                        gone.append(x)
                        self.n_wait[c] -= 1
                        self.stats[c]["rejected_wait"] += 1
                if keep:
                    self.q[c][client] = keep
                else:
                    del self.q[c][client]
        return gone

    # ------------------------------------------------------------------------------------------ Kennzahlen
    def order(self) -> list[dict]:
        """Wartende Aufträge in voraussichtlicher Startreihenfolge (Simulation ohne Kapazitätsgrenzen):
        [{cls, client, tag}] – für queue_pos in /tobu/metrics."""
        with self.lock:
            qs = {c: collections.OrderedDict((k, collections.deque(v)) for k, v in self.q[c].items()) for c in CLASSES}
            vt, out = dict(self.vt), []
            while any(qs.values()):
                if qs["judge"]:
                    c = "judge"
                elif any(qs[k] for k in WFQ):
                    c = min((k for k in WFQ if qs[k]), key=lambda k: (vt[k], CLASSES.index(k)))
                    vt[c] += 1.0 / self.weights[c]
                else:
                    c = "background"
                client, dq = next(iter(qs[c].items()))
                it = dq.popleft()
                if dq:
                    qs[c].move_to_end(client)
                else:
                    del qs[c][client]
                out.append({"cls": c, "client": it["client"], "tag": it["tag"]})
            return out

    def queued(self) -> list[bool]:
        """Warteschlange in Startreihenfolge (True = Vorrang/judge) – wie bisher."""
        return [x["cls"] == "judge" for x in self.order()]

    def class_info(self) -> dict:
        now = self.clock()
        with self.lock:
            out = {}
            for c in CLASSES:
                st = self.stats[c]
                p50, p95 = _pcts(st["wait_ms"])
                svc50 = _pcts(self.service_cls[c])[0]
                old = min((d[0]["t_in"] for d in self.q[c].values()), default=None)
                out[c] = {"running": self.run[c], "waiting": self.n_wait[c], "clients_waiting": len(self.q[c]),
                          "oldest_wait_ms": round((now - old) * 1000) if old else 0,
                          "wait_ms_p50": p50, "wait_ms_p95": p95, "admitted": st["admitted"], "aged": st["aged"],
                          "rejected_full": st["rejected_full"], "rejected_wait": st["rejected_wait"],
                          "gone": st["gone"],
                          "service_s_p50": round(svc50, 3) if svc50 is not None else None,
                          **({"weight": self.weights[c]} if c in self.weights else {}),
                          **({"queue_max": self.queue_max[c]} if c in self.queue_max else {}),
                          **({"queue_wait_s": self.queue_wait[c]} if c in self.queue_wait else {}),
                          **({"max_running": self.max_running[c]} if c in self.max_running else {})}
            return out

    def info(self) -> dict:
        with self.lock:
            p50, p95 = _pcts(self.wait_ms)
            info = {"normal_slots": self.normal, "reserved_slots": self.reserved, "running": self.run_n,
                    "running_priority": self.run_p, "waiting": sum(self.n_wait[c] for c in CLASSES[1:]),
                    "waiting_priority": self.n_wait["judge"], "priority_total": self.n_prio,
                    "priority_reserved": self.n_reserved, "priority_jumped": self.n_jump,
                    "priority_wait_ms_p50": p50, "priority_wait_ms_p95": p95}
        info["classes"] = self.class_info()
        return info

    def judge_waiting(self) -> bool:
        """Wartet eine judge-Anfrage auf Zulassung? (Engine: Prefill-Stücke der anderen verkleinern)"""
        return self.n_wait["judge"] > 0

    def others_waiting(self) -> bool:
        """Wartet irgendeine Anfrage außer background? (Engine: laufende background-Arbeit in kleinen Stücken)"""
        return any(self.n_wait[k] for k in CLASSES if k != "background")


class PriorityAuth:
    """Wer darf Vorrang, welche Klasse? Schlüssel-Datei mit Zeilen „<name> <sha256 des Schlüssels> [<klasse>]“
    (TOB-80: dritte Spalte judge/customer/chat/batch/background; fehlt sie, gilt judge wie bei den alten Dateien im
    Format der Guard-Tokens). „#“ leitet einen Kommentar ein, auch am Zeilenende („guard <sha> # Richter“ bleibt judge).
    Unbekanntes Wort in Spalte 3: niedrigste feste Klasse batch, mit Warnung im Log. Dazu Adressen (--priority-allow-ip)."""

    def __init__(self, keys_file: str = "", ips=()):
        self.path = os.path.expanduser(keys_file) if keys_file else ""
        self.ips = {x.strip() for x in ips or () if x.strip()}
        self.keys: dict[str, str] = {}         # sha256 -> name
        self.classes: dict[str, str] = {}      # sha256 -> Klasse (dritte Spalte, fehlt = judge)
        self.mtime = None
        self.lock = threading.Lock()
        self.denied = 0
        if self.path:
            self._load()

    @property
    def on(self) -> bool:
        return bool(self.path or self.ips)

    def _load(self) -> None:
        try:
            m = os.stat(self.path).st_mtime
        except OSError:
            self.keys, self.mtime = {}, None
            return
        if m == self.mtime:
            return
        keys, classes = {}, {}
        try:
            with open(self.path, encoding="utf-8") as f:
                for ln in f:
                    p = ln.split("#", 1)[0].split()  # Korrektur 2: Kommentar auch am Zeilenende (alte Dateien)
                    if len(p) >= 2 and len(p[1]) == 64:
                        keys[p[1].lower()] = p[0][:40]
                        c = p[2].lower() if len(p) >= 3 else "judge"
                        if c not in CLASSES:     # Tippfehler: niedrigste feste Klasse, nie stillschweigend
                            print(f"Vorrang: {self.path}: Klasse {p[2][:20]!r} für {p[0][:40]} unbekannt -> batch",
                                  flush=True)
                            c = "batch"
                        classes[p[1].lower()] = c
        except (OSError, UnicodeDecodeError) as e:   # unlesbar: alte Schlüssel behalten, Anfrage läuft normal weiter
            print(f"Vorrang: {self.path} nicht lesbar ({type(e).__name__}), alte Schlüssel bleiben", flush=True)
            return
        self.keys, self.classes, self.mtime = keys, classes, m

    def _key(self, key: str) -> tuple[str, str]:
        """Schlüssel -> (Name, Klasse) oder ("", "")."""
        if not (key and self.path):
            return "", ""
        with self.lock:
            self._load()
            h = hashlib.sha256(key.strip().encode()).hexdigest()
            for k, name in self.keys.items():
                if hmac.compare_digest(k, h):
                    return name, self.classes.get(k, "judge")
        return "", ""

    def identify(self, label: str, key: str, peer: str, class_ips: dict | None = None,
                 default_class: str = "") -> tuple[str, str]:
        """TOB-80: geprüfte Identität -> (Name, Klasse); ("", "") = unbekannt (Server: --default-class).
        Klasse nur aus Schlüsseldatei (dritte Spalte), --priority-allow-ip (judge, nur mit Label wie bisher) oder
        --class-ip. judge verlangt das Label X-Tobu-Priority (ausdrücklicher Wunsch, wie bisher); ohne Label wird ein
        judge-Schlüssel zu customer. Ein Label, das eine Klasse nennt, darf die Klasse nur senken, nie heben.
        Korrektur 2 (Adresse + Label): ein mitgeschickter, aber falscher Schlüssel bleibt unbekannt (keine Rückfall-
        Stufe über die Adresse), und bei Adress-Identität ist der Name die Adresse, nie das Label – sonst bekäme ein
        Aufrufer mit wechselnden Labels je Label einen eigenen Platz im Reihum der Klasse.
        TOB-83: unbekannter Client ohne Schlüssel mit Label unterhalb von default_class (--default-class) -> ("", Label-
        Klasse): das Label senkt auch hier, hebt nie (z. B. batch -> background). Kein Name (Server: Client = TCP-Peer),
        nicht als abgelehnt gezählt. Label gleich/über default_class oder kein Klassenname: wie bisher ("", "")."""
        name, cls = self._key(key)
        if not name and not key and label and peer in self.ips:
            name, cls = peer, "judge"
        if not name and not key and class_ips and peer in class_ips:
            name, cls = peer, class_ips[peer]
        want = (label or "").strip().lower()
        if not name:
            dc = default_class if default_class in CLASSES else ""
            if not key and dc and want in CLASSES:
                if CLASSES.index(want) > CLASSES.index(dc):
                    return "", want            # TOB-83: senken von --default-class aus
                if want == dc:
                    return "", ""              # nichts zu senken, Label stimmt mit der Standardklasse
            if label or key:
                with self.lock:
                    self.denied += 1
            return "", ""
        if cls == "judge" and not label:
            cls = "customer"
        if want in CLASSES and CLASSES.index(want) > CLASSES.index(cls):
            cls = want
        return name, cls

    def check(self, label: str, key: str, peer: str) -> str:
        """-> Name des berechtigten Aufrufers oder "" (kein Vorrang). label = Wert von X-Tobu-Priority."""
        if not label:
            return ""
        name, cls = self._key(key)
        if name and cls == "judge":            # TOB-80: Schlüssel anderer Klassen geben keinen Vorrang
            return name
        if not key and peer in self.ips:       # Korrektur 2: falscher Schlüssel fällt nicht auf die Adresse zurück
            return label.strip()[:40] or "ip"
        with self.lock:
            self.denied += 1
        return ""
