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

    print("\nSpoken lifecycle - every case below was said to a live mic first")
    from nimbus.wake import command

    # Asked for by voice and refused with "I can't do that" before this existed.
    for t in ("go to sleep", "Nimbus, go to sleep", "turn off", "turn off yourself",
              "Nimbus, turn off yourself.", "bye nimbus", "Goodbye, Nimbus.",
              "good night nimbus", "shut down"):
        check(command(t) == "sleep", f"sleeps on {t!r}")
    # The mishearing that actually happened: Whisper rendered the vocative as a
    # common word. A false sleep costs one wake phrase; refusing to sleep over a
    # mangled name costs trust.
    check(command("Members, go to sleep.") == "sleep",
          "sleeps on the observed mishearing 'Members, go to sleep.'")

    for t in ("wake up", "Nimbus, wake up", "hey nimbus wake up"):
        check(command(t) == "wake", f"wakes on {t!r}")

    # The boundary: sleep phrases embedded in REQUESTS are not lifecycle.
    for t in ("turn off the music", "turn off the lights", "don't go to sleep",
              "I want to go to sleep", "bye", "goodbye",
              "should I go to sleep now", "my sleep schedule is a mess"):
        check(command(t) is None, f"routes normally: {t!r}")

    print("\nIndian scripts (NIMBUS_LANG with a multilingual ear)")
    for t, rest in (("हे निंबस, लाइट बंद करो", "लाइट बंद करो"),
                    ("ഹേ നിംബസ് സമയം എത്ര", "സമയം എത്ര"),
                    ("நிம்பஸ் நேரம் என்ன", "நேரம் என்ன")):
        w = detect(t)
        check(w.woke and w.remainder == rest, "wakes in its own script, keeps the command")
    for t in ("नमस्ते दोस्त, कैसे हो", "ഇന്ന് മഴ പെയ്യുമോ"):
        check(not detect(t).woke, "ordinary Hindi / Malayalam does not wake it")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} wake checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
