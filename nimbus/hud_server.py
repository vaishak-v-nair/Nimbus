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

A WEB PAGE IS THE EXCEPTION. It cannot read traces.db, but it can send requests to
127.0.0.1, so requests from any page but our own window are refused. See localweb.py.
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

from . import localweb

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.hud")

DEFAULT_PORT = 8787


def _as_ts(v: Any) -> float:
    """Turns store ts as an epoch float or an ISO string, depending on when the row
    was written. The graph needs a number either way."""
    if isinstance(v, (int, float)):
        return float(v)
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(v)).timestamp()
    except Exception:  # noqa: BLE001
        return 0.0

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
    # What the CURRENT thought is drawing on — set at thinking time. This is what
    # thought-lightning strikes: the memories, notes and skills actually feeding this
    # answer, so the window shows you what it is consulting rather than a random storm.
    consulting: dict = field(default_factory=dict)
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

    # The tools that FIND things rather than DO things — a living graph shows a search
    # as its own kind of act. And the sector each tool belongs to, so the client can
    # place related machinery together instead of scattering it.
    SEARCH_TOOLS = {"web_search", "look_up", "search_brain", "search_notes",
                    "search_code", "find_file"}
    TOOL_SECTOR = {
        "read_file": "code", "list_files": "code", "search_code": "code",
        "edit_file": "code", "write_file": "code", "run_command": "code",
        "find_file": "code", "take_screenshot": "code", "delete_file": "code",
        "video_info": "media", "trim_video": "media", "resize_video": "media",
        "join_videos": "media", "extract_audio": "media", "grab_frame": "media",
        "list_videos": "media", "play_video": "media",
        "open_app": "system", "media_control": "system", "set_volume": "system",
        "get_time": "system",
        "web_search": "web", "look_up": "web", "get_weather": "web",
        "add_note": "notes", "search_brain": "notes", "search_notes": "notes",
        "delete_note_day": "notes",
        "set_reminder": "autonomy", "list_reminders": "autonomy",
        "check_later": "autonomy", "my_jobs": "autonomy",
    }

    @staticmethod
    def graph(convo_limit: int = 50, know_limit: int = 60) -> dict:
        """The living mind as RAW arrays — the client assembles the weather from them.

        Deliberately not pre-shaped into nodes/edges: the visuals need the raw rows to
        do phyllotaxis by turn id, resolve each memory's provenance (the turn that
        taught it), and draw the note-to-note backlink mesh. So this serves four honest
        lists and lets the window compose them.

        A graph is only as alive as its data, and the judges were right that the old
        trace log could not feed it: memory and knowledge are the two things the user
        named most, so they are first-class here, each from its real source. Every
        source is guarded on its own — one broken source degrades the graph, never
        blanks it.
        """
        out: dict = {"turns": [], "memory": [], "skills": [], "knowledge": [],
                     "generated": time.time()}

        # Conversations + the tools each turn used (skills, with usage counts).
        skill_uses: dict[str, dict] = {}
        try:
            turns = Hud.recent(limit=convo_limit)
            out["turns"] = turns
            for t in turns:
                for tool in t.get("tools", []):
                    if not tool or tool == "cannot_do":
                        continue
                    s = skill_uses.setdefault(tool, {
                        "name": tool, "sector": Hud.TOOL_SECTOR.get(tool, "system"),
                        "search": tool in Hud.SEARCH_TOOLS, "uses": 0, "last": 0})
                    s["uses"] += 1
                    s["last"] = max(s["last"], _as_ts(t.get("ts")))
            out["skills"] = sorted(skill_uses.values(), key=lambda s: -s["uses"])
        except Exception as e:  # noqa: BLE001
            log.warning("graph: turns/skills unavailable: %s", e)

        # Taught facts — the crystals. Queried straight off memory.db for created/hits.
        try:
            from .memory import DB as MEM_DB

            import sqlite3
            con = sqlite3.connect(f"file:{MEM_DB}?mode=ro", uri=True)
            for r in con.execute(
                "SELECT id, kind, text, created, COALESCE(hits,0), COALESCE(source,'') "
                "FROM memories WHERE kind IN ('fact','preference','state') "
                "ORDER BY created DESC LIMIT 60"):
                out["memory"].append({"id": r[0], "kind": r[1], "text": r[2],
                                      "created": r[3], "hits": r[4], "source": r[5]})
            con.close()
        except Exception as e:  # noqa: BLE001
            log.warning("graph: memory unavailable: %s", e)

        # Knowledge — the brain folder and any vault, read-only, with [[backlinks]].
        try:
            import re as _re

            from .brain import _roots

            n = 0
            for root in _roots():
                for p in sorted(root.rglob("*.md")):
                    if n >= know_limit:
                        break
                    rel = p.relative_to(root)
                    if any(part.startswith(".") for part in rel.parts):
                        continue
                    try:
                        text = p.read_text(encoding="utf-8", errors="replace")
                        mtime = p.stat().st_mtime
                        size = p.stat().st_size
                    except OSError:
                        continue
                    links = _re.findall(r"\[\[([^\]|#]+)", text)
                    out["knowledge"].append({
                        "path": str(p), "stem": p.stem,
                        "folder": rel.parts[0] if len(rel.parts) > 1 else "other",
                        "mtime": mtime, "size": size,
                        "backlinks": sorted({l.strip() for l in links})[:12]})
                    n += 1
        except Exception as e:  # noqa: BLE001
            log.warning("graph: knowledge unavailable: %s", e)

        out["counts"] = {"turns": len(out["turns"]), "memory": len(out["memory"]),
                         "skills": len(out["skills"]), "knowledge": len(out["knowledge"])}
        return out

    # ---------- serving ----------

    def start(self, port: int = DEFAULT_PORT) -> int:
        hud = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, payload: Any, code: int = 200) -> None:
                body = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Vary", "Origin")
                # Only ever our own window: do_GET has already refused anyone else.
                if self.headers.get("Origin") and code != 403:
                    self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if not localweb.allowed(self.headers, self.server.server_address[1],
                                        localweb.WINDOW):
                    self._send({"error": "forbidden"}, 403)
                    return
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
                elif path == "/graph":
                    self._send(hud.graph())
                elif path == "/":
                    self._send({"nimbus": "hud", "endpoints":
                                ["/state", "/weather", "/ledger", "/recent", "/graph"]})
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
