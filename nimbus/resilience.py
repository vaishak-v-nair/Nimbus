"""Staying alive. M4's other half: single instance, crash backoff, reminders re-armed.

The M4 gate is "survives a forced kill and reboot with reminders intact". Everything
here exists because an assistant that has to be manually restarted is not an assistant,
it is an application - and the failure is silent in the worst way: you do not notice
Nimbus is gone until a reminder does not arrive.

Three specific ways an always-on process fails on Windows:

  TWO COPIES     Start it twice - from the tray and from a terminal - and two processes
                 fight over the microphone. On Windows the second one usually gets a
                 device error, sometimes it gets the mic and the first goes deaf. Both
                 write to the same SQLite files. A lock makes the second copy exit
                 politely instead of corrupting the first.

  CRASH LOOP     Something transient breaks (a driver, a network stack) and a naive
                 supervisor restarts instantly, forever, pinning a core. Exponential
                 backoff with a cap turns that into a slow retry that recovers on its
                 own when the cause clears.

  LOST REMINDERS The whole point. A reminder set for 6pm that is silently dropped
                 because the process restarted at 5:59 is worse than never having
                 accepted it - the person stopped keeping it in their own head.
"""

from __future__ import annotations

import atexit
import logging
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "data" / "nimbus.lock"

log = logging.getLogger("nimbus.resilience")


# Exit code of a Nimbus that found another one already running. The supervisor must not
# treat it as a crash: it would retry every five minutes for as long as the other lives.
def ahead_of_background_work() -> None:
    """Let Nimbus go first when the processor is full.

    It is idle nearly always and then needs one second, now. With a video rendering, the
    voice took over twice as long as with this (2026-12-24). Above normal, not high: that
    was no faster. Programs it starts do not inherit it.
    """
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000)


ALREADY_RUNNING = 3


class AlreadyRunning(RuntimeError):
    pass


class SingleInstance:
    """One Nimbus per machine, enforced by a lock file holding a live PID.

    A bare "does the file exist" check is wrong: a hard kill leaves the file behind and
    every future start refuses forever. So the PID is checked for life, and a stale lock
    is taken over rather than treated as fatal.
    """

    def __init__(self, path: Path = LOCK) -> None:
        self.path = path
        self.acquired = False

    @staticmethod
    def _alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            import subprocess
            try:
                out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                     capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10).stdout
            except Exception:  # noqa: BLE001
                return False          # cannot tell; assume dead rather than lock forever
            return str(pid) in out
        try:
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False
        except OSError:
            return False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                pid = int(self.path.read_text(encoding="utf-8").strip() or 0)
            except (ValueError, OSError):
                pid = 0
            if pid and pid != os.getpid() and self._alive(pid):
                raise AlreadyRunning(
                    f"Nimbus is already running (pid {pid}). Close that one first.")
            log.warning("taking over a stale lock from pid %s", pid or "?")
        self.path.write_text(str(os.getpid()), encoding="utf-8")
        self.acquired = True
        atexit.register(self.release)

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            if self.path.exists() and \
                    self.path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                self.path.unlink()
        except OSError:
            pass
        self.acquired = False

    def __enter__(self) -> "SingleInstance":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        self.release()


@dataclass
class Backoff:
    """Exponential with a cap, and a reset once a run has lasted a while.

    The reset matters as much as the growth. Without it, a process that crashes once a
    day drifts to the maximum delay over a week and then takes ten minutes to come back
    from a crash it recovers from instantly.
    """

    first_s: float = 2.0
    max_s: float = 300.0
    factor: float = 2.0
    healthy_after_s: float = 120.0

    def __post_init__(self) -> None:
        self.delay = self.first_s
        self.crashes = 0

    def ran_for(self, seconds: float) -> None:
        if seconds >= self.healthy_after_s:
            self.delay = self.first_s
            self.crashes = 0

    def next_delay(self) -> float:
        d = self.delay
        self.crashes += 1
        self.delay = min(self.delay * self.factor, self.max_s)
        return d


def due_reminders_on_boot(db_path: Path | str | None = None) -> list[tuple[int, str, float]]:
    """Reminders whose time passed while Nimbus was not running.

    THE M4 GATE. A reminder set for 6pm and silently dropped because the process
    restarted at 5:59 is worse than never accepting it: the person stopped keeping it
    in their own head on the strength of a promise.

    Late is not the same as missed. These are returned so the caller can say them out
    loud on startup - "you asked me to remind you to call the bank, an hour ago" -
    which is what a person who had stepped out would do.
    """
    path = Path(db_path or ROOT / "data" / "reminders.db")
    if not path.exists():
        return []
    try:
        db = sqlite3.connect(path)
        names = {r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        table = next((t for t in ("reminders", "jobs", "notes") if t in names), None)
        if not table:
            return []
        cols = {c[1] for c in db.execute(f"PRAGMA table_info({table})").fetchall()}
        when = next((c for c in ("due", "due_ts", "when_ts", "at", "when") if c in cols), None)
        text = next((c for c in ("text", "what", "body", "message") if c in cols), None)
        if not when or not text:
            return []
        done = " AND (done IS NULL OR done = 0)" if "done" in cols else ""
        rows = db.execute(
            f"SELECT id, {text}, {when} FROM {table} "
            f"WHERE {when} <= ?{done} ORDER BY {when}", (time.time(),)).fetchall()
        db.close()
        return [(int(r[0]), str(r[1]), float(r[2])) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.warning("could not read reminders on boot: %s", e)
        return []


def supervise(argv: list[str], *, backoff: Backoff | None = None,
              max_restarts: int = 0) -> int:
    """Run a command, restarting it when it dies. Ctrl-C stops for good.

    Deliberately a separate process rather than a thread: the point is to survive the
    child crashing in a way that would take a thread down with it.
    """
    import subprocess

    b = backoff or Backoff()
    restarts = 0
    while True:
        started = time.time()
        try:
            rc = subprocess.run([sys.executable, *argv]).returncode
        except KeyboardInterrupt:
            return 0
        ran = time.time() - started
        b.ran_for(ran)
        if rc in (0, ALREADY_RUNNING):
            return rc
        restarts += 1
        if max_restarts and restarts > max_restarts:
            log.warning("giving up after %d restarts", restarts)
            return rc
        delay = b.next_delay()
        log.warning("exited %s after %.0fs — restarting in %.0fs", rc, ran, delay)
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            return 0
