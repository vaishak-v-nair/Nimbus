"""What reaches the speakers. Text rules that were only ever checked by ear.

Two things happen to a reply before it is spoken, and both were written in response
to something a person actually heard:

  for_speech()          strips markdown, reopens glued sentences, collapses the
                        degeneration loops a model sometimes falls into
  _split_first_clause() breaks a long opening sentence so the first audio arrives
                        sooner

Neither had a test. Both change what a person hears, which makes "it sounded fine
when I tried it" the weakest possible evidence.

Run:  uv run scripts/test_speech.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.smoke_test import (FIRST_CLAUSE_MAX, FIRST_CLAUSE_MIN,  # noqa: E402
                                _split_first_clause, for_speech)

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    print("Markdown never reaches the speakers")
    check(for_speech("**Buying** makes sense") == "Buying makes sense",
          "bold markers are stripped, not read as 'asterisk asterisk'")
    check("http" not in for_speech("see [the docs](https://example.com/x)"),
          "a link is spoken as its label, never as a URL")
    check(for_speech("- one\n- two") == "one two", "bullets become speech")

    print("\nSentences a model glued shut are reopened")
    check(for_speech("August 2026.Anything else?") == "August 2026. Anything else?",
          "'2026.Anything' would be read as one fused non-word")
    check(for_speech("Pi is 3.14, v2.5 shipped, the U.S.A won.")
          == "Pi is 3.14, v2.5 shipped, the U.S.A won.",
          "decimals, versions and abbreviations are left alone")

    print("\nDegeneration loops are collapsed, repetition by a person is not")
    # Heard live: the same pair of sentences spoken five times over.
    looped = for_speech("Got it, note saved.We need to respond.Got it, note "
                        "saved.We need to respond.Got it, note saved.We need to respond.")
    check(looped == "Got it, note saved. We need to respond.",
          f"a repeated PAIR collapses to one: {looped!r}")
    check(for_speech("No. Really. It works now.") == "No. Really. It works now.",
          "distinct short sentences survive untouched")
    check(for_speech("No. No. Really.") == "No. Really.",
          "an immediate exact repeat is dropped")

    print("\nThe first clause is spoken first — when that actually helps")
    long_one = ["I can't stick the calculator on screen, but I can open the "
                "Calculator app for you if that helps."]
    out = _split_first_clause(list(long_one))
    check(len(out) == 2 and out[0].endswith(","),
          f"a long opening sentence is cut at its comma: {out[0]!r}")
    check(out[0] + " " + out[1] == long_one[0],
          "the split loses nothing — the two halves rejoin exactly")
    check(len(out[0]) >= FIRST_CLAUSE_MIN,
          "the spoken chunk is long enough to carry prosody, not a stutter")

    conj = ["I have no camera or visual feed so I can't observe what you are doing."]
    out = _split_first_clause(list(conj))
    check(len(out) == 2 and out[1].startswith("so"),
          f"cuts BEFORE a conjunction, not after: {out!r}")

    print("\nShort replies are left whole — chopping them only costs naturalness")
    for short in (["Paused."], ["It's 10:48 PM."],
                  ["I'm doing well, thanks for asking."]):
        out = _split_first_clause(list(short))
        check(out == short, f"unchanged: {short[0]!r}")
    check(len("I'm doing well, thanks for asking.") <= FIRST_CLAUSE_MAX,
          "the threshold is above a normal conversational sentence")

    print("\nNo split leaves a fragment too small to be worth speaking")
    tail = ["This one is a reasonably long opening sentence indeed, ok."]
    out = _split_first_clause(list(tail))
    check(out == tail, "a cut leaving almost nothing behind is refused")
    check(_split_first_clause([]) == [], "empty input is safe")
    check(_split_first_clause(["No commas here at all in this long sentence okay"])
          == ["No commas here at all in this long sentence okay"],
          "nothing to cut on means no cut")

    print("\nInput health is judged in BOTH directions")
    import numpy as np

    from scripts.smoke_test import audio_health

    t = np.linspace(0, 1, 16000, dtype=np.float32)
    quiet = (np.sin(2 * np.pi * 200 * t) * 0.01).astype(np.float32)
    good = (np.sin(2 * np.pi * 200 * t) * 0.5).astype(np.float32)
    clipped = np.clip(np.sin(2 * np.pi * 200 * t) * 3.0, -1, 1).astype(np.float32)

    check(audio_health(quiet)["peak"] < 0.05, "a quiet take reads as quiet")
    check(audio_health(good)["clipped"] == 0.0, "a healthy take is not called clipped")
    # The case that produced unusable recordings and silent, confident nonsense.
    check(audio_health(clipped)["clipped"] > 0.005,
          "a saturated take IS called clipped — the warning that did not exist")
    check(audio_health(np.zeros(0, dtype=np.float32))["peak"] == 0.0,
          "an empty buffer does not crash the check")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} speech checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
