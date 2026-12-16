"""TOB-65: Client-Abbruch bei nicht-streamenden Anfragen erkennen (23.11.2026).

Beim Streamen merkt der Server einen Abbruch am Schreibfehler. Ohne Stream schreibt er erst am Ende – trennte der Client
vorher, decodierte tobu bis max_tokens weiter und hielt den Slot belegt. wait_whole prüft deshalb beim Warten auf das
Ergebnis höchstens alle POLL_S Sekunden die Verbindung (auch wenn laufend Ereignisse kommen) und setzt bei geschlossener
Verbindung flag["cancel"]: die Erzeugung endet nach der laufenden Runde (wie beim Stream), der Slot wird frei.

Grenze: Ein Client, der nach dem Rumpf nur seine Senderichtung schließt (shutdown(SHUT_WR)), gilt ebenfalls als weg –
HTTP-Clients tun das praktisch nie.
"""

from __future__ import annotations

import queue
import select
import socket
import time

POLL_S = 1.0                                     # Prüfabstand der Verbindung während des Wartens


def peer_gone(sock) -> bool:
    """Hat der Client die Verbindung geschlossen (lesbar, aber 0 Bytes bzw. Fehler)? Liest nichts weg (MSG_PEEK)."""
    try:
        r, _, _ = select.select([sock], [], [], 0)
        return bool(r) and sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def wait_whole(q: queue.Queue, sock, flag: dict, on_event=None, poll: float = POLL_S):
    """Wartet auf ("done", x) oder ("error", x) und gibt das Paar zurück; Zwischenereignisse (außer start/progress)
    gehen an on_event. Ist der Client weg: flag["cancel"] = True, auf das Ende der Erzeugung warten, None zurück."""
    next_check = time.monotonic() + poll
    while True:
        try:
            kind, x = q.get(timeout=max(0.0, next_check - time.monotonic()))
        except queue.Empty:
            kind = None
        if kind in ("done", "error"):
            return kind, x
        if kind is not None and kind not in ("start", "progress") and on_event is not None:
            on_event(kind, x)
        if time.monotonic() >= next_check:
            if peer_gone(sock):
                flag["cancel"] = True
                gone = flag.get("on_gone")       # TOB-80: wartet noch in der Zulassung -> aus der Schlange
                if gone is not None and gone():
                    while kind not in ("done", "error"):
                        kind, x = q.get()
                    return None
                while kind not in ("done", "error"):     # Slot ist erst frei, wenn der Job zurückkehrt
                    kind, x = q.get()
                return None
            next_check = time.monotonic() + poll
