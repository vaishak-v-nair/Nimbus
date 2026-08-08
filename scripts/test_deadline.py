"""The tail. A timeout asks if the connection is stuck; a deadline asks if this is
still worth waiting for.

The bug these tests pin down is measured, not imagined. From traces.db:

    fast-tier turn, timeouts_s.fast = 8      first token     407 ms
                                             total        33 406 ms

So the interesting case here is NOT a hung connection - anyone catches that. It is a
stream that behaves perfectly, chunk after chunk, all day. Every read is inside the
window, nothing errors, and the person waits thirty-three seconds.

Run:  uv run scripts/test_deadline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus.deadline import (Deadline, budget, clip_to_sentence,  # noqa: E402
                             current)

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


# --------------------------------------------------------------------------
# A stream that never stalls, and never stops. The read timeout cannot see this.

class _Delta:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.delta = _Delta(content)


class _Chunk:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class DribblingStream:
    """Well-behaved and endless: a chunk every `gap` seconds, forever. This is what
    the 33-second turn actually looked like on the wire."""

    def __init__(self, gap: float = 0.02, closed_flag: list | None = None):
        self.gap = gap
        self.n = 0
        self.closed = closed_flag if closed_flag is not None else []

    def __iter__(self):
        return self

    def __next__(self):
        time.sleep(self.gap)
        self.n += 1
        return _Chunk("word. " if self.n % 4 == 0 else "word ")

    def close(self):
        self.closed.append(True)


def drain(stream, dl, *, cap: int = 100_000) -> tuple[str, bool, int]:
    """The consumption loop as router._call implements it."""
    parts, cut, seen = [], False, 0
    try:
        for chunk in stream:
            seen += 1
            parts.append(chunk.choices[0].delta.content or "")
            if seen >= cap:
                break
            if dl is not None and dl.expired() and parts:
                cut = True
                break
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    return "".join(parts).strip(), cut, seen


def main() -> int:
    print("A stream that dribbles forever is stopped by the deadline")
    closed: list = []
    dl = Deadline(0.4)
    t0 = time.perf_counter()
    text, cut, seen = drain(DribblingStream(0.01, closed), dl)
    took = time.perf_counter() - t0
    check(cut, "the deadline fired on a stream that never once stalled")
    check(took < 1.5, f"it stopped in {took:.2f}s instead of running forever")
    check(bool(text), "it still produced something to say — degraded, not failed")
    check(closed == [True], "the abandoned stream was closed, not left to drain")

    print("\nAn unbudgeted caller is never cut off")
    # Evals, spec search and batch jobs have nobody waiting. Cutting those off to save
    # a second no one is counting would corrupt results to fix a problem they don't have.
    _t, cut, seen = drain(DribblingStream(0.001), None, cap=50)
    check(not cut and seen == 50, "with no deadline it runs to completion")

    print("\nA fast stream finishes normally — the deadline is not a delay")
    dl = Deadline(5.0)
    t0 = time.perf_counter()
    _t, cut, seen = drain(DribblingStream(0.001), dl, cap=20)
    check(not cut, "a stream that beats the budget is untouched")
    check(time.perf_counter() - t0 < 1.0, "and costs nothing to check")

    print("\nThe budget reserves enough to speak")
    dl = Deadline(1.0, reserve_s=0.5)
    time.sleep(0.6)
    check(dl.expired(reserve=True), "the step loop is told to stop at 0.6s of 1.0s...")
    check(not dl.expired(), "...while 0.4s remains for the closing sentence")
    check(dl.remaining_s() > 0, "which is time it can actually spend")

    print("\nFailover stops when the budget cannot pay for it")
    dl = Deadline(10.0, reserve_s=1.0)
    check(dl.worth_another_provider(), "early on, trying another provider is fine")
    dl2 = Deadline(10.0, reserve_s=1.0)
    dl2.started = time.perf_counter() - 8.5
    check(not dl2.worth_another_provider(need_s=2.0),
          "8.5s in, a second provider would only make the person wait longer")

    print("\nA call never gets a bigger allowance than the turn has left")
    dl = Deadline(10.0)
    check(abs(dl.slice_for(8.0) - 8.0) < 0.2, "early, a call gets its full timeout")
    dl.started = time.perf_counter() - 9.0
    check(dl.slice_for(8.0) < 1.5, "late, the same call is given only what remains")
    dl.started = time.perf_counter() - 30.0
    check(dl.slice_for(8.0) >= 0.75,
          "over budget it is floored, not zeroed — timeout=0 means instant failure, "
          "and an error is not what a person standing there needs")

    print("\nNested budgets keep the tighter deadline")
    with budget(10.0) as outer:
        outer.started = time.perf_counter() - 9.0
        with budget(30.0) as inner:
            check(inner.limit_s <= 1.5,
                  "an inner scope may promise to be quicker, never slower")
        check(current() is outer, "and the outer budget is restored on exit")
    check(current() is None, "the budget does not leak into the next turn")

    print("\nTruncated speech is cut back to a whole sentence")
    check(clip_to_sentence("I checked the calendar. You have two meetings and th")
          == "I checked the calendar.",
          "half a sentence read aloud sounds like a crash; a short one sounds brief")
    check(clip_to_sentence("Yes. No.") == "Yes. No.", "complete text is left alone")
    check(clip_to_sentence("the quick brown fox jum") == "the quick brown fox jum",
          "with no sentence to fall back on, the fragment is kept — something "
          "imperfect beats nothing")
    check(clip_to_sentence("") == "", "empty stays empty")

    print("\nThe config carries both numbers, and they mean different things")
    import yaml
    cfg = yaml.safe_load((ROOT / "config/models.yaml").read_text(encoding="utf-8"))
    check("timeouts_s" in cfg and "deadlines_s" in cfg,
          "inactivity timeouts and wall-clock deadlines are both declared")
    check(all(cfg["deadlines_s"][t] <= cfg["timeouts_s"][t]
              for t in ("fast", "deep", "local")),
          "every deadline is tighter than its timeout — otherwise it can never fire")
    check(cfg["turn_budget_s"] >= cfg["deadlines_s"]["deep"],
          "the turn budget is at least one full answer wide")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} deadline checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
