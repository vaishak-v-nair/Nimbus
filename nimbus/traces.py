"""One row per TURN — the instrument whose absence let me diagnose the wrong thing.

P8 Phase 1. This exists because of a specific failure, and the failure is worth stating
so nobody deletes this file as redundant with the ledger.

On 2026-08-02 I told Vaishak twice that Nimbus's action recall was failing on "short
idiomatic phrasings" and proposed widening the phrase list. It was wrong. Thirteen of
the fourteen "missed" utterances had all twenty tool schemas attached, and every one of
them called the correct tool when replayed. What had actually happened was that Groq
rate-limits after about two requests, so thirty-two of forty turns were served by a
failover leg that could not call tools at all.

Every number needed to see that was already being recorded - and recorded in two
different places that were never joined:

  ledger.db `burn`   one row per API CALL: provider, model, ok, latency
  audit.jsonl        one row per TOOL EXECUTION

Neither knows what the user said. Neither knows whether tools were even offered. So the
question "which model served the turn where the assistant refused to act, and had it
been given the tools?" could not be asked, and I answered it by intuition instead. Badly.

A turn is the unit a person experiences. It is therefore the unit that has to be
recorded, and this table records it: what was said, whether the gate opened and why,
how many schemas were attached, which provider actually served it after failover, what
was called, how long it took, and how it ended.

That makes `groq: 2 of 40` a GROUP BY instead of a three-hour investigation, and it is
the substrate the teacher in P8 Phase 2 reads. Ship it alone, learn nothing from it
automatically, and it still pays for itself the first time something regresses.

Class L note: `utterance` is the user's own speech and never leaves the machine. This
database is local, gitignored, and nothing in P8 uploads it - the teacher runs against
aggregates and turn ids, not raw transcripts.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "traces.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL,
    session         TEXT,
    utterance       TEXT    NOT NULL,
    task            TEXT,

    -- THE GATE. Split into its two mechanisms on purpose: "no tools were attached"
    -- and "tools were attached and unused" are completely different bugs, and
    -- collapsing them is exactly the mistake this table exists to prevent.
    gate_regex      INTEGER,        -- the hand-written fast path matched
    gate_model      INTEGER,        -- the local classifier said ACTION
    gate_failed     INTEGER,        -- the classifier could not run, so we failed OPEN
    schemas_n       INTEGER NOT NULL DEFAULT 0,

    -- WHO ACTUALLY SERVED IT, after failover. The primary being listed first in
    -- models.yaml says nothing about which model answered.
    provider        TEXT,
    model           TEXT,
    failover_depth  INTEGER,        -- 0 = the primary answered; >0 = it did not

    tools_called    TEXT,           -- comma-separated, in call order
    tools_ok        INTEGER NOT NULL DEFAULT 0,
    tools_failed    INTEGER NOT NULL DEFAULT 0,

    first_token_ms  REAL,
    total_ms        REAL,
    tokens_in       INTEGER,

    outcome         TEXT,           -- acted | spoke | confirm | no_provider | error
    error           TEXT
);
CREATE INDEX IF NOT EXISTS turns_ts    ON turns(ts);
CREATE INDEX IF NOT EXISTS turns_model ON turns(provider, model);
CREATE INDEX IF NOT EXISTS turns_out   ON turns(outcome);
"""


@dataclass
class Turn:
    """A turn under construction. Built during `Agent.turn`, written once at the end."""

    utterance: str
    task: str = ""
    session: str = ""
    gate_regex: bool | None = None
    gate_model: bool | None = None
    gate_failed: bool = False
    schemas_n: int = 0
    provider: str = ""
    model: str = ""
    failover_depth: int | None = None
    tools_called: list[str] = None  # type: ignore[assignment]
    tools_ok: int = 0
    tools_failed: int = 0
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    tokens_in: int = 0
    outcome: str = ""
    error: str = ""

    def __post_init__(self) -> None:
        if self.tools_called is None:
            self.tools_called = []


def failover_depth(models_cfg: dict, task: str, provider: str, model: str) -> int | None:
    """Where in the route chain the answering model sits. 0 means the primary answered.

    Computed here rather than threaded through the router, because it is a property of
    the CONFIG at write time, not of the call. It is the single most diagnostic number
    in the table: a healthy system runs at depth 0 and a starved one does not, and
    nothing else in the stack was reporting it.
    """
    chain = (models_cfg.get("routes") or {}).get(task) or []
    for i, entry in enumerate(chain):
        if entry.get("provider") == provider and entry.get("model") == model:
            return i
    return None


class Traces:
    def __init__(self, path: Path | str = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def write(self, t: Turn) -> int:
        cur = self.db.execute(
            "INSERT INTO turns (ts, session, utterance, task, gate_regex, gate_model, "
            " gate_failed, schemas_n, provider, model, failover_depth, tools_called, "
            " tools_ok, tools_failed, first_token_ms, total_ms, tokens_in, outcome, error) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), t.session, t.utterance, t.task,
             _b(t.gate_regex), _b(t.gate_model), int(t.gate_failed), t.schemas_n,
             t.provider, t.model, t.failover_depth, ",".join(t.tools_called),
             t.tools_ok, t.tools_failed, t.first_token_ms, t.total_ms, t.tokens_in,
             t.outcome, (t.error or "")[:300]),
        )
        self.db.commit()
        return int(cur.lastrowid or 0)

    # ---------- the questions I could not ask on 2026-08-02 ----------

    def by_model(self, days: int = 7) -> list[tuple]:
        """Which models serve turns, and do they act when handed tools?

        This is the query that would have ended the misdiagnosis in one look:
        a model with many turns, tools attached, and no_action high is a model that
        cannot call tools - not a user who phrased something unusually.
        """
        return self._q(
            "SELECT provider, model, COUNT(*) AS turns, "
            "       SUM(CASE WHEN schemas_n > 0 THEN 1 ELSE 0 END) AS offered_tools, "
            "       SUM(CASE WHEN schemas_n > 0 AND tools_ok = 0 THEN 1 ELSE 0 END) AS no_action, "
            "       ROUND(AVG(first_token_ms)) AS avg_first_ms "
            "FROM turns WHERE ts > ? GROUP BY provider, model ORDER BY turns DESC", days)

    def failover_health(self, days: int = 7) -> list[tuple]:
        """How often the primary actually answers. Depth 0 is the only healthy row."""
        return self._q(
            "SELECT task, failover_depth, COUNT(*) AS turns, "
            "       SUM(CASE WHEN tools_ok > 0 THEN 1 ELSE 0 END) AS acted "
            "FROM turns WHERE ts > ? GROUP BY task, failover_depth "
            "ORDER BY task, failover_depth", days)

    def gate_breakdown(self, days: int = 7) -> list[tuple]:
        """Separates 'no tools attached' from 'tools attached and unused'.

        Two different bugs. Reading them as one is what cost the days.
        """
        return self._q(
            "SELECT CASE WHEN schemas_n = 0 THEN 'withheld' "
            "            WHEN tools_ok > 0  THEN 'attached+used' "
            "            ELSE 'attached+UNUSED' END AS gate_state, "
            "       COUNT(*) AS turns "
            "FROM turns WHERE ts > ? GROUP BY gate_state ORDER BY turns DESC", days)

    def classifier_outages(self, days: int = 7) -> int:
        return self._q("SELECT COUNT(*) FROM turns WHERE ts > ? AND gate_failed = 1",
                       days)[0][0]

    def silent_turns(self, days: int = 7, limit: int = 25) -> list[tuple]:
        """Tools were attached and none were called. The teacher's raw material."""
        return self.db.execute(
            "SELECT id, utterance, task, provider, model, failover_depth "
            "FROM turns WHERE ts > ? AND schemas_n > 0 AND tools_ok = 0 "
            "ORDER BY ts DESC LIMIT ?",
            (time.time() - days * 86_400, limit)).fetchall()

    def totals(self, days: int = 7) -> tuple:
        row = self._q(
            "SELECT COUNT(*), "
            "       SUM(CASE WHEN tools_ok > 0 THEN 1 ELSE 0 END), "
            "       SUM(CASE WHEN schemas_n > 0 THEN 1 ELSE 0 END), "
            "       ROUND(AVG(first_token_ms)), SUM(tokens_in) "
            "FROM turns WHERE ts > ?", days)
        return row[0] if row else (0, 0, 0, 0, 0)

    def _q(self, sql: str, days: int) -> list[tuple]:
        return self.db.execute(sql, (time.time() - days * 86_400,)).fetchall()

    def close(self) -> None:
        self.db.close()


def _b(v: Any) -> int | None:
    return None if v is None else int(bool(v))
