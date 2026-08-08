"""The HUD's data source. A tiny local server the desktop app reads.

The interface has to come from somewhere, and the somewhere is here. Nimbus is Python;
the HUD is a native window. They talk over localhost rather than sharing a process,
which costs a hop and buys three things worth more than the hop:

  the HUD can crash without taking the assistant with it
  the assistant runs headless on a server with no HUD at all
  a phone app later speaks the same protocol as the desktop one

WHAT IT EXPOSES, and nothing else:

  /state    what is happening right now — the live surface (design A + D)
  /weather  the ambient state, in the product's own metaphor (design B)
  /ledger   what it has cost, which is the whole argument (design C)
  /recent   the last N turns, from traces.db

BOUND TO 127.0.0.1, ALWAYS. Never 0.0.0.0. This serves what the user just said out
loud and which models saw it - Class L data by the design doc - so it must not be
reachable from the network. A voice assistant that answers questions about its owner
on a LAN port is a different product with a different threat model.

No auth, deliberately: anything that can reach 127.0.0.1 on this machine can already
read traces.db off the disk. A token here would be security theatre, and saying so is
better than implying a protection that is not there.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.hud")

DEFAULT_PORT = 8787

# The product's own metaphor, from config/personas.yaml: confident is clear, unsure is
# foggy, working is gathering. The HUD shows weather because Nimbus IS a cloud, and
# this is the one place that metaphor becomes a real value rather than a prompt line.
WEATHER = {
    "idle": "clear",
    "listening": "gathering",
    "thinking": "overcast",
    "acting": "overcast",
    "speaking": "clear",
    "offline": "fog",
    "error": "fog",
}


@dataclass
class State:
    """Everything the HUD needs to draw one frame."""

    status: str = "idle"          # idle | listening | thinking | acting | speaking | offline
    heard: str = ""
    said: str = ""
    provider: str = ""
    model: str = ""
    failover_depth: int | None = None
    latency_ms: float = 0.0
    budget_ms: float = 2000.0
    tools: list[str] = field(default_factory=list)
    awake: bool = False           # inside the wake-word follow-up window
    updated: float = field(default_factory=time.time)

    @property
    def weather(self) -> str:
        return WEATHER.get(self.status, "clear")


class Hud:
    """Live state, written by the voice loop and read by the window.

    Deliberately a plain object behind a lock rather than a queue: the HUD does not
    need every transition, it needs the CURRENT one. A dropped intermediate frame is
    invisible; a stale frame is a lie.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = State()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---------- writing, from the voice loop ----------

    def set(self, **fields: Any) -> None:
        with self._lock:
            for k, v in fields.items():
                if hasattr(self._state, k):
                    setattr(self._state, k, v)
            self._state.updated = time.time()

    def snapshot(self) -> dict:
        with self._lock:
            d = asdict(self._state)
        d["weather"] = WEATHER.get(d["status"], "clear")
        d["age_s"] = round(time.time() - d["updated"], 2)
        return d

    # ---------- reading, for the window ----------

    @staticmethod
    def ledger(days: int = 7) -> dict:
        """What it has cost. Always zero, and that is the point of showing it."""
        try:
            from .ledger import Ledger

            led = Ledger()
            rows = led.burn_table(days)
            calls = sum(r[2] or 0 for r in rows)
            ok = sum(r[3] or 0 for r in rows)
            providers = sorted({r[0] for r in rows})
            led.close()
        except Exception as e:  # noqa: BLE001
            log.warning("ledger unavailable: %s", e)
            calls = ok = 0
            providers = []
        return {"cost": 0.0, "currency": "USD", "calls": calls, "ok": ok,
                "providers": providers, "paid_calls": 0, "days": days}

    @staticmethod
    def recent(limit: int = 12) -> list[dict]:
        try:
            from .traces import Traces

            t = Traces()
            rows = t.db.execute(
                "SELECT id, ts, utterance, task, provider, model, failover_depth, "
                "       tools_called, outcome, first_token_ms "
                "FROM turns ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            t.close()
        except Exception as e:  # noqa: BLE001
            log.warning("traces unavailable: %s", e)
            return []
        return [{"id": r[0], "ts": r[1], "heard": r[2], "task": r[3],
                 "provider": r[4], "model": r[5], "depth": r[6],
                 "tools": [x for x in (r[7] or "").split(",") if x],
                 "outcome": r[8], "first_token_ms": r[9]} for r in rows]

    # ---------- serving ----------

    def start(self, port: int = DEFAULT_PORT) -> int:
        hud = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, payload: Any, code: int = 200) -> None:
                body = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                # The window is a local app, not a website; allow it to fetch.
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0].rstrip("/") or "/"
                if path == "/state":
                    self._send(hud.snapshot())
                elif path == "/weather":
                    s = hud.snapshot()
                    self._send({"weather": s["weather"], "status": s["status"],
                                "awake": s["awake"]})
                elif path == "/ledger":
                    self._send(hud.ledger())
                elif path == "/recent":
                    self._send({"turns": hud.recent()})
                elif path == "/":
                    self._send({"nimbus": "hud", "endpoints":
                                ["/state", "/weather", "/ledger", "/recent"]})
                else:
                    self._send({"error": "not found"}, 404)

            def log_message(self, *args: Any) -> None:
                pass          # a polling HUD would otherwise flood the console

        # Port 0 asks the OS for a free one, so a second Nimbus cannot fail to start
        # merely because the first took 8787.
        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        actual = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        # The window has no way to guess a fallback port, so write it where it can look.
        try:
            (ROOT / "data").mkdir(exist_ok=True)
            (ROOT / "data" / "hud_port").write_text(str(actual), encoding="utf-8")
        except OSError:
            pass
        log.info("HUD serving on 127.0.0.1:%s", actual)
        return actual

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# One per process, imported by the voice loop.
hud = Hud()
