"""Memory, tested against what Vaishak actually said to Nimbus on 2026-08-03.

Every case below is a real transcribed utterance from `recordings/`, or the correction
he had to speak aloud because Nimbus got it wrong. That is the point: these are not
invented test strings, they are the bugs.

Run:  uv run scripts/test_memory_states.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.memory import Memory  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    # ignore_cleanup_errors: Windows will not delete an open SQLite file, and the
    # connections are closed at the end anyway. A tempdir teardown error is not a
    # test failure and must not masquerade as one.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        m = Memory(Path(td) / "t.db")

        # --- REAL: 20260803-162724 -------------------------------------------
        said = "I'm not feeling relaxed, I'm having fever. My girlfriend broke up with me."
        got = m.observe(said)
        blob = " | ".join(got).lower()
        check(any("fever" in g.lower() for g in got),
              "remembers the fever he mentioned")
        check(any("broke up" in g.lower() for g in got),
              "remembers the breakup he mentioned")
        check("relaxed" not in blob,
              "does NOT store 'relaxed' — the clause was negated")

        # The correction he had to speak out loud, because it got this wrong.
        got2 = m.observe("Before I told you that I am not feeling well, "
                         "not that I am feeling relaxed.")
        check(not any("relaxed" in g.lower() for g in got2),
              "his spoken correction does not create a 'relaxed' memory either")

        # --- negation must not invert a fact ---------------------------------
        m2 = Memory(Path(td) / "t2.db")
        check(not m2.observe("I'm not vegetarian"),
              "'I'm not vegetarian' stores nothing")
        check(any("vegetarian" in g for g in m2.observe("I am vegetarian")),
              "'I am vegetarian' still stores")
        check(not m2.observe("I don't like coriander any more"),
              "'I don't like X' does not become a preference for X")

        # --- states expire; facts do not -------------------------------------
        check(len(m.recent_states()) >= 2, "recent states are returned")
        check(m.recent_states(days=0.0) == [], "states expire — none within 0 days")

        ctx = m.context_for("how are you")
        check("RECENTLY" in ctx, "states reach the prompt")
        check("do not bring it up unprompted" in ctx.lower(),
              "the prompt forbids raising it unprompted")
        check("medical advice" in ctx.lower() or "diagnosis" in ctx.lower(),
              "the prompt forbids medical advice")

        # --- the episode that was recalled 41 times ---------------------------
        m3 = Memory(Path(td) / "t3.db")
        for junk in ("asking about time is it", "asking about the weather in Bengaluru",
                     "asking \"what time is it\"", "what day is it", "the time"):
            check(not m3.add_episode(junk), f"drops trivial episode {junk!r}")
        real = "he asked how to make Nimbus as intelligent as Jarvis"
        check(m3.add_episode(real), "keeps an episode that is actually about something")

        # ---- nothing hallucinated may crystallise --------------------------
        # Every utterance below was decoded by Whisper FROM A LIVE MIC with nobody
        # speaking, and the old observe() stored three of them permanently:
        # "they love you" (preference), "their name is my", "their name is son".
        # A wrong fact outlives the conversation that produced it - so the phantom
        # gate now lives in memory itself, not only in the ear.
        print()
        from nimbus.memory import Memory as _M

        m4 = _M(Path(td) / "m4.db")
        for ghost in ("I love you. I love you. I love you too. I love you too. Thank you.",
                      "Thank you for watching!",
                      "Can you hear me? Can you hear me? Can you hear me? Can you hear me?"):
            check(m4.observe(ghost) == [], f"a phantom stores nothing: {ghost[:44]!r}")
        check(m4.observe("call me my") == [], "'their name is my' can never be stored")
        check(m4.observe("call me son") == [], "junk name captures are rejected")
        check(m4.observe("call me Vaishak") != [], "a real name still stores")
        check(m4.observe("I'm vegetarian and my bank is HDFC") != [],
              "real speech still creates memories - the gate is not a plug")
        m4.db.close()

        for db in (m, m2, m3):
            db.db.close()

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} memory checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
