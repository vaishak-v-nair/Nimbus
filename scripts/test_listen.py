"""Endpointing and the hallucination filter, asserted offline.

Both fixes are for complaints that only show up with a live microphone, so the parts
that CAN be tested without one are tested without one: the endpoint decision on
synthetic frames, and the phantom filter on the exact strings Whisper invents.

Run:  uv run scripts/test_listen.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from nimbus.listen import FRAME, SILENCE_FRAMES, Endpointer, is_phantom  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def silence() -> bytes:
    return np.zeros(FRAME, dtype=np.int16).tobytes()


def speech() -> bytes:
    """A loud 300 Hz tone. webrtcvad is energy/spectrum based, so this reads as voiced."""
    t = np.arange(FRAME) / 16_000.0
    return (np.sin(2 * np.pi * 300 * t) * 12000).astype(np.int16).tobytes()


def main() -> int:
    # ---- silence alone never ends an utterance, because none ever started ----
    ep = Endpointer()
    ended = any(ep.feed(silence()) for _ in range(200))
    check(not ended, "silence alone never triggers an utterance")
    check(ep.audio() is None, "no speech means no audio returned")

    # ---- a short utterance ends shortly after the speaker stops -------------
    ep = Endpointer()
    fired_at = None
    for i in range(400):
        frame = speech() if i < 30 else silence()      # ~0.9s of speech, then quiet
        if ep.feed(frame):
            fired_at = i
            break
    check(fired_at is not None, "an utterance ends after the speaker stops")
    if fired_at is not None:
        # Allow a few frames of slack above SILENCE_FRAMES: webrtcvad has a hangover
        # and keeps reporting speech for ~3 frames after a tone stops, so the silence
        # run starts slightly late. Measured 28 for a 25-frame threshold - 90ms, which
        # is the VAD behaving normally rather than the endpointer being wrong. The
        # bound that matters is the UPPER one; a long tail is the actual defect.
        tail = fired_at - 30
        check(SILENCE_FRAMES <= tail <= SILENCE_FRAMES + 6,
              f"ends {tail} frames (~{tail * 30}ms) after speech stops, "
              f"threshold {SILENCE_FRAMES}")
        audio = ep.audio()
        check(audio is not None and audio.size > 0, "captured audio is returned")
        # The whole point: a 0.9s utterance must not become a 6s buffer.
        check(ep.seconds < 2.5,
              f"a 0.9s utterance stays short ({ep.seconds:.1f}s), not padded to 6s")

    # ---- preroll keeps the frames before the trigger ------------------------
    ep = Endpointer()
    for _ in range(20):
        ep.feed(silence())
    for i in range(60):
        if ep.feed(speech() if i < 30 else silence()):
            break
    check(ep.seconds > 0.9, "preroll keeps audio from before the trigger")

    # ---- the max-length ceiling still applies ------------------------------
    ep = Endpointer(max_seconds=1.0)
    ended = False
    for _ in range(200):
        if ep.feed(speech()):
            ended = True
            break
    check(ended, "continuous speech still stops at the ceiling")

    # ---- the phantom filter ------------------------------------------------
    print()
    for phantom in ("Thank you.", "thanks for watching!", "you", " ", "",
                    "Thanks for watching", "[BLANK_AUDIO]", "you you you you"):
        check(is_phantom(phantom), f"filters Whisper phantom {phantom!r}")

    # Every one of these was decoded from a LIVE microphone during a gate run, at
    # peaks between 0.008 and 0.26, with nobody speaking. The first failed an echo
    # trial: the gate scored a hallucination as Nimbus hearing its own voice.
    print()
    for observed in ("Thank you for watching!", "Thank you very much.",
                     "Ahhhhhhhhhhhhhhhhhhhhhhhhhh",
                     "I love you. I love you. I love you too. I love you too.",
                     "Can you hear me? Can you hear me? Can you hear me?",
                     "I want to see your face I want to see your face "
                     "I want to see your face"):
        check(is_phantom(observed), f"filters phantom observed live {observed[:38]!r}")

    for real in ("open spotify", "what's the weather today", "thank you for that",
                 "remind me to call the bank at six", "no", "yes",
                 # Repetition is not proof of a phantom - people repeat themselves,
                 # and over-filtering means ignoring someone who IS talking.
                 "no no no that's not what I meant",
                 "I don't know what to say, I don't know what to say",
                 "hello hello can you hear me now"):
        check(not is_phantom(real), f"keeps real speech {real!r}")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} listening checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
