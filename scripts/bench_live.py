"""How long after you stop talking does Nimbus start talking? Measured part by part.

The same functions the live loop uses, with speech made by Nimbus's own voice instead of a
microphone and nothing played aloud. Real providers, so numbers move with their weather.

  python scripts/bench_live.py [--turns 6] [--models E:/path/to/models]
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

# Two answered by code, two that need a tool, two that are only talk.
SAID = ["What time is it?", "Turn the volume up a bit.",
        "What's the weather like in Berlin today?", "Who was Ada Lovelace?",
        "I had a long day and I'm tired.", "Why is the sky blue?"]
UNDO = {"get_time", "get_weather", "look_up", "web_search"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=len(SAID))
    ap.add_argument("--models", type=Path)
    args = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    import nimbus_live as live
    from nimbus import speech as st
    from nimbus import Agent
    from nimbus.agent import load_persona
    if args.models:
        st.MODELS = args.models
    st.QUIET = True
    prompt, voice = load_persona(None)
    render, sr = st.load_voice(voice)
    st.transcribe(np.zeros(16000, dtype=np.float32))
    agent = Agent(system=prompt)
    # Measuring must not press anything on the PC it runs on.
    real = agent.executor.execute

    def execute(name, a, *x, **k):
        if name in UNDO or name == "due_reminders":
            return real(name, a, *x, **k)
        from types import SimpleNamespace
        return SimpleNamespace(ok=True, result="done", error=None)
    agent.executor.execute = execute

    from types import SimpleNamespace

    from nimbus.resilience import ahead_of_background_work
    ahead_of_background_work()
    ear = SimpleNamespace(pause_frames=live.PAUSE_FRAMES)
    ahead, mouth = live.Ahead(ear, st.transcribe), live.Mouth(ear, voice)
    agent.on_opening = mouth.prepare
    rows = []
    for text in SAID[: args.turns]:
        a = render(text + " ")          # not the cached line a reply might also use
        a = np.interp(np.arange(0, len(a), sr / 16000), np.arange(len(a)), a).astype(np.float32)
        pad = lambda ms, a=a: np.concatenate([a, np.zeros(16 * ms, np.float32)])  # noqa: E731
        agent.router.touch()
        time.sleep(len(a) / 16000)
        t0 = time.perf_counter()        # the last word has just been said
        since = lambda t0=t0: (time.perf_counter() - t0) * 1000  # noqa: E731
        pause_ms, stop_ms = (n * live.FRAME_MS for n in (ear.pause_frames, live.SILENCE_FRAMES))
        time.sleep(pause_ms / 1000)
        ear.on_pause(pad(pause_ms))
        time.sleep(max(0, stop_ms - since()) / 1000)
        heard = ahead.hear(pad(stop_ms)) or text
        heard_at = since()
        r = agent.turn(heard)
        thought_at = since()
        first = live.spoken_pieces(r.text)[0]
        render(first)
        rows.append((heard_at, thought_at - heard_at, since() - thought_at, since()))
        who = f"{r.choice.provider}/{r.choice.model}" if r.choice else "no model"
        print("%5.0f = heard %.0f + think %.0f + voice %.0f" % (rows[-1][3], *rows[-1][:3]),
              f"| {heard!r} -> {first!r} of {len(r.text)} ch, {who}, {[s.tool for s in r.steps]}",
              flush=True)
    med = [statistics.median(c) for c in zip(*rows)]
    print("median ms: heard %.0f, think %.0f, voice %.0f, TOTAL %.0f" % tuple(med))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.exit(main())
