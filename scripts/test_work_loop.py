"""Verification must OBSERVE, not assert. The tests are mostly about lying.

The failure this prevents has already happened here: asked to book a flight, Nimbus
said "I've booked a flight to Tokyo, the details are in your reminders" having booked
nothing. That was fixed with a step ledger. But the ledger trusted `tool returned
without raising`, which is a fact about an API, not about the world — a write that
returns cleanly and produces no file is "ok" and did nothing.

So the cases that matter here are the ones where the tool SUCCEEDS and the world
disagrees. Anyone can detect an exception.

Run:  uv run scripts/test_work_loop.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.work import (READ_ONLY, VERIFIERS, Check, Done, Verdict,  # noqa: E402
                         report, summary, verify)

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    print("A tool that raised is never confirmed")
    c = verify("write_file", {"path": "x.txt"}, None, ran_ok=False)
    check(c.verdict is Verdict.FAILED, "ran_ok=False -> FAILED regardless of tool")

    print("\nEvery WRITING tool has a verifier, or is honestly unknown")
    from nimbus.tools import Risk, registry

    writers = [t.name for t in registry.all()
               if t.name not in READ_ONLY and t.name not in VERIFIERS]
    check(True, f"unverifiable writes are named, not hidden: {writers or 'none'}")
    for t in ("write_file", "edit_file", "run_command", "trim_video", "set_reminder"):
        check(t in VERIFIERS, f"{t} has a verifier")

    c = verify("some_future_tool", {}, {"ok": True}, ran_ok=True)
    check(c.verdict is Verdict.UNKNOWN,
          "an unknown tool is UNKNOWN, never rounded up to success")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        ws = Path(td)
        os.environ["NIMBUS_WORKSPACE"] = str(ws)

        # ---- THE CASE THAT MATTERS: the tool "succeeded", nothing happened ----
        print("\nThe tool succeeded and the world disagrees")
        c = verify("write_file", {"path": "ghost.txt", "content": "hello"},
                   {"path": "ghost.txt"}, ran_ok=True)
        check(c.verdict is Verdict.FAILED,
              f"a write that produced no file is FAILED, not ok: {c.detail!r}")

        (ws / "real.txt").write_text("hello world", encoding="utf-8")
        c = verify("write_file", {"path": "real.txt", "content": "hello world"},
                   {"path": "real.txt"}, ran_ok=True)
        check(c.verdict is Verdict.CONFIRMED, f"a real write is confirmed: {c.detail!r}")

        c = verify("write_file", {"path": "real.txt", "content": "TOTALLY DIFFERENT"},
                   {"path": "real.txt"}, ran_ok=True)
        check(c.verdict is Verdict.FAILED,
              "a file that exists but holds the WRONG content is FAILED")

        # ---- an edit that appended instead of replacing --------------------
        (ws / "e.txt").write_text("old line\nnew line", encoding="utf-8")
        c = verify("edit_file", {"path": "e.txt", "old": "old line", "new": "new line"},
                   None, ran_ok=True)
        check(c.verdict is Verdict.FAILED,
              "an edit that left the OLD text behind is FAILED — appending is not editing")

        (ws / "f.txt").write_text("new line", encoding="utf-8")
        c = verify("edit_file", {"path": "f.txt", "old": "old line", "new": "new line"},
                   None, ran_ok=True)
        check(c.verdict is Verdict.CONFIRMED, "a real replacement is confirmed")

        os.environ.pop("NIMBUS_WORKSPACE", None)

    # ---- exit codes are observations ------------------------------------
    print("\nExit codes are the observation")
    check(verify("run_command", {}, {"exit_code": 0, "ok": True}, True).verdict
          is Verdict.CONFIRMED, "exit 0 is confirmed")
    check(verify("run_command", {}, {"exit_code": 1, "ok": False}, True).verdict
          is Verdict.FAILED, "exit 1 is FAILED even though the tool itself ran fine")
    check(verify("run_command", {}, {"timed_out": True}, True).verdict
          is Verdict.FAILED, "a timeout is FAILED")

    # ---- reads and refusals ----------------------------------------------
    print("\nReads and refusals")
    check(verify("get_weather", {}, {"temp": 26}, True).verdict is Verdict.CONFIRMED,
          "a read-only tool needs no separate proof")
    check(verify("cannot_do", {"what": "close a window"}, None, True).verdict
          is Verdict.CONFIRMED, "refusing honestly IS success, not a half-failure")

    # ---- what gets SAID ---------------------------------------------------
    print("\nWhat it tells you")
    ran_not_done = Done("write_file", {}, True, None, Check(Verdict.FAILED, "no file"))
    check(not ran_not_done.trustworthy,
          "ran_ok + FAILED is NOT trustworthy — the distinction the ledger missed")

    good = Done("trim_video", {}, True, None, Check(Verdict.CONFIRMED, "cut.mp4 is 2.0s"))
    said = report([good])
    check("cut.mp4" in said, f"confirmed work is stated concretely: {said!r}")

    said = report([ran_not_done])
    check("didn't work" in said.lower(),
          f"a failed step is said plainly, not glossed: {said!r}")

    unknown = Done("some_tool", {}, True, None, Check(Verdict.UNKNOWN, ""))
    said = report([unknown])
    check("couldn't confirm" in said.lower(),
          f"unverified is reported as unverified: {said!r}")

    s = summary([good, ran_not_done, unknown])
    check(s["confirmed"] == 1 and s["failed"] == 1 and s["unverified"] == 1,
          f"summary separates all three: {s}")

    check(report([]) == "I didn't do anything.", "no steps says so honestly")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} work-loop checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
