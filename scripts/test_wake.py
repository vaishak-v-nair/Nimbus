"""The wake word must fire on how Whisper actually hears it, and stay quiet otherwise.

Two failure modes, and they cost differently. A missed wake is an annoyance you can
repeat. A false wake means the assistant starts listening and acting in the middle of a
conversation it was not part of - so the negative cases below matter more than the
positive ones, and they include the words most likely to be mistaken for the name.

Run:  uv run scripts/test_wake.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.wake import detect  # noqa: E402

# (utterance, should_wake, expected remainder)
CASES: list[tuple[str, bool, str]] = [
    # --- clean ---
    ("Hey Nimbus", True, ""),
    ("hey nimbus", True, ""),
    ("Hey, Nimbus.", True, ""),
    ("Nimbus", True, ""),
    ("nimbus, what's the time", True, "what s the time"),
    # --- wake AND ask in one breath, which is how people actually speak ---
    ("Hey Nimbus, what's the weather in Bengaluru", True, "what s the weather in Bengaluru"),
    ("Hey Nimbus put on some music", True, "put on some music"),
    ("Okay Nimbus, remind me to call the bank at six", True,
     "remind me to call the bank at six"),
    # --- mishearings observed or one edit away ---
    ("hey nimbes", True, ""),
    ("Hey Nimbuz, open spotify", True, "open spotify"),
    ("hey limbus", True, ""),
    ("a nimbus what time is it", True, "what time is it"),
    ("Hey Nimbo", True, ""),
    # --- must NOT wake: the expensive failure ---
    ("what's the weather today", False, ""),
    ("", False, ""),
    ("the sky is full of nimbus clouds and it might rain", False, ""),   # mid-sentence
    ("give me the numbers for last quarter", False, ""),
    ("that costs minus five dollars", False, ""),
    ("nice one", False, ""),
    ("open notepad", False, ""),
    ("I said ai not a so like you are not good", False, ""),   # a real past take
    ("remind me to call the bank at six", False, ""),
]

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    for text, want, remainder in CASES:
        w = detect(text)
        ok = w.woke == want and (not want or w.remainder == remainder)
        label = "wakes" if want else "stays quiet"
        detail = f" -> {w.remainder!r}" if w.woke and w.remainder else ""
        check(ok, f"{label}: {text!r}{detail}"
                  + ("" if ok else f"   [got woke={w.woke} remainder={w.remainder!r}]"))

    print()
    # require_greeting is the noisy-room mode: the bare name stops being enough.
    check(not detect("nimbus", require_greeting=True).woke,
          "require_greeting: a bare name does not wake")
    check(detect("hey nimbus", require_greeting=True).woke,
          "require_greeting: 'hey nimbus' still wakes")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} wake checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
