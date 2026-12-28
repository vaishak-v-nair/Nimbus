"""Talking over Nimbus stops it. Its own voice, a cough or a "mm-hm" must not.

Offline: the real speaking loop with a pretend room, where its own voice comes back into
the microphone a third of a second late. With --real, real voices and real speech
recognition as well (needs the models).

Run:  uv run scripts/test_interrupt.py [--real]
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
os.environ["NIMBUS_FAKE_AUDIO"] = tempfile.mkdtemp()
os.environ["NIMBUS_FAKE_ECHO"] = "0.5"
sys.path[:0] = [str(ROOT / "scripts/fixtures/fake_audio"), str(ROOT)]

import numpy as np  # noqa: E402

import nimbus_live as live  # noqa: E402
from nimbus.agent import Agent  # noqa: E402
from nimbus.interrupt import EchoGuard, is_hush, meant  # noqa: E402
from nimbus.tools.safety import Executor  # noqa: E402

results: list[bool] = []
REPLY = ("The Lisbon trip is from 14 to 18 March. The hotel is Casa do Largo, near Alfama. "
         "Mia wants to see the tile museum.")


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}", flush=True)


def words() -> None:
    print("What counts as an interruption")
    for heard, want in (("Stop.", "Stop."), ("What about the hotel price?", "What about the hotel price?"),
                        ("Hey Nimbus, open Spotify.", "Hey Nimbus, open Spotify."), ("No.", "No."),
                        ("Is the hotel near Alfama?", "Is the hotel near Alfama?")):
        check(meant(heard, REPLY) == want, f"{heard!r} does")
    for heard in (None, "", "Mm-hm.", "Yeah, okay.", "Um", "near Alfama.", "to see the tile museum",
                  "The hotel is Casa do Largo", "18 to 18. MMHM.", "M.M.H.M."):
        check(meant(heard, REPLY) is None, f"{heard!r} does not")
    check(meant("near Alfama. What does it cost?", REPLY) == "What does it cost?",
          "our own words are cut off the front of theirs")
    check(meant("Lisbon. Stop.", REPLY) == "Stop.", "one stray word of ours does not hide a \"stop\"")
    ask = "That will close Spotify. Say confirm to go ahead."
    for heard in ("Confirm.", "confirm", "say confirm", "Say confirm to go ahead.", "Yes, confirm!"):
        check(meant(heard, ask) is None, f"{heard!r} heard over the question never approves it")
    check(all(map(is_hush, ("Stop.", "Hey Nimbus, stop.", "Never mind", "Okay, stop."))),
          '"stop" means be quiet')
    check(not any(map(is_hush, ("Stop the music.", "Wait for the build.", ""))), "a real request does not")

    ex = Executor.__new__(Executor)
    ex._pending, ex._asked_at, ex._audit = ("close_window", {}), time.monotonic(), lambda **k: None
    ex.drop_question()
    check(not ex.awaiting_confirmation, 'saying "stop" to a question answers it with a no')

    a = Agent.__new__(Agent)
    a.history = [{"role": "assistant", "content": REPLY}]
    a.cut_short(REPLY, "The Lisbon trip is from")
    check("from..." in a.history[0]["content"] and "Mia" not in a.history[0]["content"],
          "it remembers only what was said aloud")
    a.history = [{"role": "assistant", "content": "(Read them something private, on this PC.)"}]
    a.cut_short(REPLY, "The Lisbon trip is from")
    check("Lisbon" not in a.history[0]["content"], "and a private note still stays out of the history")

    ours, theirs = syllables(12, 16000, 1), syllables(12, 16000, 2, 1.0)
    late = np.concatenate([np.zeros(5000, np.float32), ours])[:len(ours)] * 0.5

    def runs(mic: np.ndarray) -> list[float]:
        g, hits = EchoGuard(), []
        for i in range(0, len(ours) - 480, 480):
            g.played(ours[i:i + 480], 16000)
            if g.heard(mic[i:i + 480], 16000, True):
                hits.append(i / 16000)
        return hits
    check(not runs(late), "its own echo, a third of a second late, never sets it off")
    over = late.copy()
    over[8 * 16000:] += theirs[8 * 16000:]
    hit = runs(over)
    check(bool(hit) and 8 <= hit[0] < 9, f"a voice over the echo does ({hit[:1]} s, began at 8)")


def syllables(seconds: float, sr: int, seed: int, loud: float = 0.3) -> np.ndarray:
    """Noise that swells and fades about four times a second, as speech does."""
    t = np.arange(int(seconds * sr)) / sr
    noise = np.random.default_rng(seed).standard_normal(len(t)).astype(np.float32)
    return noise * loud * (0.15 + np.abs(np.sin(2 * np.pi * 2.1 * t)) ** 2).astype(np.float32) * 0.5


def speak_over(what: np.ndarray | None, transcript, at: float = 2.5, guard=None):  # noqa: ANN001
    """Say the reply through the real loop with the pretend room. -> mouth, result, seconds"""
    ear = live.Ear()
    ear.vad = NS(is_speech=lambda f, sr: np.abs(np.frombuffer(f, np.int16)).mean() > 150)
    mouth = live.Mouth.__new__(live.Mouth)
    mouth.sr, mouth.ear, mouth.got_out = 24000, ear, ""
    mouth.guard = guard or EchoGuard()
    mouth.render = lambda s: syllables(len(s) * 0.045, 24000, len(s))
    mouth.hear = lambda audio: transcript
    ear.start()
    if what is not None:
        def talk() -> None:
            import wave
            part = Path(os.environ["NIMBUS_FAKE_AUDIO"]) / "say.part"
            with wave.open(str(part), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)  # noqa: E702
                w.writeframes((np.clip(what, -1, 1) * 32767).astype(np.int16).tobytes())
            part.replace(part.with_suffix(".wav"))
        threading.Timer(at, talk).start()
    t = time.perf_counter()
    got = mouth.say(REPLY)
    took = time.perf_counter() - t
    ear.stop()
    return mouth, got, took


def loop() -> None:
    print("\nThe speaking loop, in a room where it can hear itself")
    whole = len(REPLY) * 0.045
    mouth, got, took = speak_over(None, "The hotel is Casa do Largo")
    check(got is None and mouth.guard.false_alarms == 0 and took < whole + 2,
          f"left alone, it speaks to the end without a pause ({took:.1f} s)")
    guard = mouth.guard
    mouth, got, took = speak_over(syllables(1.0, 16000, 5, 1.0), "What does it cost?", guard=guard)
    check(got == "What does it cost?" and took < 6, f"a question over it stops it ({took:.1f} s)")
    check(REPLY.startswith(mouth.got_out) and 10 < len(mouth.got_out) < 90,
          f"and it knows how far it got: ...{mouth.got_out[-24:]!r}")
    mouth, got, took = speak_over(syllables(0.5, 16000, 6, 1.0), None, guard=guard)
    check(got is None and mouth.guard.false_alarms >= 1 and took > whole,
          f"a cough pauses it, then it finishes ({took:.1f} s, {mouth.guard.false_alarms} pause)")


def real() -> None:
    print("\nReal voices, real speech recognition")
    from nimbus import speech
    speech.QUIET = True
    speech.MODELS = Path(os.environ.get("NIMBUS_MODELS", speech.MODELS))
    george, sr = speech.load_voice("kokoro:bm_george")
    person, _ = speech.load_voice("kokoro:af_heart")
    speech.transcribe(np.zeros(16000, np.float32))
    to16 = lambda a: np.interp(np.arange(0, len(a), sr / 16000), np.arange(len(a)), a).astype(np.float32)  # noqa: E731
    george(REPLY.split(". ")[0] + ".")
    import sounddevice as sd
    long = ("The sky looks blue because air scatters short waves of light more than long ones. At sunset "
            "the light crosses far more air, so most of the blue is gone before it reaches you! What is "
            "left is orange and red. Dust makes it stronger; after a volcano, sunsets can glow for months.")
    for echo in map(float, os.environ.get("ECHOES", "0 0.3 0.8").split()):
        sd.ECHO = echo
        ear = live.Ear()
        ahead = live.Ahead(ear, speech.transcribe)
        mouth = live.Mouth(ear, "kokoro:bm_george", ahead.hear)
        ear.start()
        mouth.say("I'm here. Good evening.")
        t = time.perf_counter()
        got = mouth.say(long)
        check(got is None and mouth.guard.false_alarms == 0,
              f"echo {echo}: not stopped by itself ({mouth.guard.false_alarms} pauses, "
              f"{time.perf_counter() - t:.1f} s)")
        for line, want in (("Stop.", "stop"), ("Wait, how much is the hotel?", "hotel"), ("Mm-hm.", None)):
            audio, began = to16(person(line)), []

            def talk(audio=audio, began=began) -> None:
                import wave
                part = Path(os.environ["NIMBUS_FAKE_AUDIO"]) / "say.part"
                with wave.open(str(part), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)  # noqa: E702
                    w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
                began.append(time.perf_counter())
                part.replace(part.with_suffix(".wav"))
            real_abort, quiet_at = sd.OutputStream.abort, []
            sd.OutputStream.abort = lambda self: (quiet_at.append(time.perf_counter()), real_abort(self))[1]
            threading.Timer(3.0, talk).start()
            got = mouth.say(REPLY)
            sd.OutputStream.abort = real_abort
            fast = f"quiet after {quiet_at[0] - began[0]:.2f} s" if quiet_at and began else "never paused"
            check((want in (got or "").lower()) if want else got is None,
                  f"echo {echo}: {line!r} -> {got!r}, {fast}")
        ear.stop()


if __name__ == "__main__":
    words()
    loop()
    if "--real" in sys.argv:
        real()
    print(f"\n{sum(results)}/{len(results)} interruption checks hold")
    sys.stdout.flush()
    os._exit(0 if all(results) else 1)
