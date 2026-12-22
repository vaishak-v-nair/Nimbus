"""GATE-M4, the half that can be tested without a microphone.

The M4 gate is "hands-free wake + a remembered fact recalled a day later + survives a
forced kill and reboot with reminders intact". The wake half has its own test and the
day-later recall needs a day; this asserts the survival half, which is the part that
fails silently and is therefore the part most worth a test.

Run:  uv run scripts/gate_m4_resilience.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.resilience import (AlreadyRunning, Backoff, SingleInstance,  # noqa: E402
                               due_reminders_on_boot)

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)

        # ---- single instance ------------------------------------------------
        lock = tmp / "n.lock"
        a = SingleInstance(lock)
        a.acquire()
        check(lock.exists() and lock.read_text().strip() == str(os.getpid()),
              "lock is held with this process's pid")

        # The real case is two PROCESSES, not two objects in one. Testing it in-process
        # proves nothing: the lock deliberately allows the same pid to re-acquire, so a
        # single program cannot lock itself out. Spawn a live process and claim the lock
        # in its name, which is exactly the state after starting Nimbus from the tray
        # and then again from a terminal.
        import subprocess

        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            lock.write_text(str(sleeper.pid), encoding="utf-8")
            b = SingleInstance(lock)
            try:
                b.acquire()
                check(False, "a SECOND process started — two copies would fight over the mic")
            except AlreadyRunning:
                check(True, "a second process refuses to start while the first is alive")
        finally:
            sleeper.kill()
            sleeper.wait(timeout=10)

        lock.write_text(str(os.getpid()), encoding="utf-8")
        a.acquired = True
        a.release()
        check(not lock.exists(), "releasing removes the lock")

        # A hard kill leaves a lock behind pointing at a dead pid. If that were fatal,
        # one crash would prevent every future start - the exact failure a lock is
        # supposed to prevent, inverted.
        lock.write_text("999999", encoding="utf-8")
        c = SingleInstance(lock)
        try:
            c.acquire()
            check(True, "a STALE lock from a dead pid is taken over, not fatal")
        except AlreadyRunning:
            check(False, "a stale lock blocked startup forever")
        c.release()

        lock.write_text("not-a-number", encoding="utf-8")
        d = SingleInstance(lock)
        try:
            d.acquire()
            check(True, "a corrupt lock file does not block startup")
        except AlreadyRunning:
            check(False, "a corrupt lock file blocked startup")
        d.release()

        # ---- crash backoff --------------------------------------------------
        bo = Backoff(first_s=1.0, max_s=8.0, factor=2.0, healthy_after_s=60.0)
        delays = [bo.next_delay() for _ in range(5)]
        check(delays == [1.0, 2.0, 4.0, 8.0, 8.0],
              f"backoff grows then caps: {delays}")

        bo.ran_for(120.0)
        check(bo.next_delay() == 1.0,
              "a long healthy run resets the delay — a daily crash never drifts to the cap")

        bo2 = Backoff(first_s=1.0, healthy_after_s=60.0)
        bo2.next_delay()
        bo2.ran_for(5.0)
        check(bo2.next_delay() == 2.0, "a short run does NOT reset the delay")

        # ---- reminders survive a restart ------------------------------------
        rdb = tmp / "reminders.db"
        db = sqlite3.connect(rdb)
        db.execute("CREATE TABLE reminders (id INTEGER PRIMARY KEY, text TEXT, "
                   "due REAL, done INTEGER DEFAULT 0)")
        now = time.time()
        db.executemany("INSERT INTO reminders (text, due, done) VALUES (?,?,?)", [
            ("call the bank", now - 3600, 0),        # came due while Nimbus was down
            ("stretch", now - 60, 0),                # also missed
            ("already handled", now - 7200, 1),      # done: must not be repeated
            ("call mum", now + 3600, 0),             # future: not yet
        ])
        db.commit()
        db.close()

        due = due_reminders_on_boot(rdb)
        texts = [t for _id, t, _w in due]
        check("call the bank" in texts and "stretch" in texts,
              "reminders that came due while it was down are recovered")
        check("already handled" not in texts, "completed reminders are not repeated")
        check("call mum" not in texts, "future reminders are not fired early")
        check(texts == ["call the bank", "stretch"],
              f"recovered in due order: {texts}")

        check(due_reminders_on_boot(tmp / "nope.db") == [],
              "a missing reminders database returns nothing, does not raise")

        empty = tmp / "empty.db"
        sqlite3.connect(empty).close()
        check(due_reminders_on_boot(empty) == [],
              "a database with no reminders table returns nothing, does not raise")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} resilience checks hold")
    print("GATE-M4 (survival half): " + ("PASS" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
