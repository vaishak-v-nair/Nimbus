"""The local voice DSP: it must shape audio without ever destroying it.

No API, no network, no model - just numpy/scipy over a local render. So the tests are
about the invariants that keep a voice from becoming a crash or a burst of clipping:
finite samples, nothing over full scale, empty in / empty out, and fast enough that it
does not blow the speaking budget.

Run:  uv run scripts/test_voice_fx.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus import voice_fx as fx  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    sr = 24000
    # A voiced-ish test signal: a couple of tones so pitch shift has something to move.
    t = np.arange(sr * 2) / sr
    sig = (0.3 * np.sin(2 * np.pi * 140 * t) +
           0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    print("Both presets exist and are conservative")
    check(set(fx.PRESETS) >= {"sovereign", "gravitas"}, "sovereign and gravitas defined")
    check(fx.SOVEREIGN.semitones < 0, "sovereign deepens (pitch goes down)")
    check(abs(fx.SOVEREIGN.semitones) <= 6,
          "the shift is restrained — heavy pitch shift reads as a toy robot, not menace")

    print("\nShaping never produces a broken or clipping signal")
    for preset in ("sovereign", "gravitas"):
        out = fx.apply(sig, sr, preset)
        check(np.all(np.isfinite(out)), f"{preset}: every sample is finite")
        check(float(np.abs(out).max()) <= 0.99 + 1e-6,
              f"{preset}: nothing exceeds full scale (peak {np.abs(out).max():.3f})")
        check(out.size > 0 and float(np.abs(out).max()) > 0.01,
              f"{preset}: output is audible, not silence")
        check(out.dtype == np.float32, f"{preset}: stays float32 for the player")

    print("\nDeepening actually lowers the pitch")
    # Resample-based deepen lengthens the signal; that is the intended trade.
    deep = fx._pitch_shift(sig, sr, -3.0)
    check(len(deep) > len(sig), "a lower pitch is a longer signal (resample deepen)")

    print("\nDegenerate inputs are safe")
    check(fx.apply(np.zeros(0, dtype=np.float32), sr).size == 0, "empty in -> empty out")
    check(np.all(np.isfinite(fx.apply(np.zeros(sr, dtype=np.float32), sr))),
          "pure silence does not divide by zero")

    print("\nFast enough for the speaking budget")
    fx.apply(sig, sr, "sovereign")            # warm
    t0 = time.perf_counter()
    fx.apply(sig, sr, "sovereign")
    ms = (time.perf_counter() - t0) * 1000
    # 2s of audio must shape in well under 2s or first-audio latency suffers. The
    # phase-vocoder version took ~5,000ms here; resample keeps it in the low hundreds.
    check(ms < 1500, f"2s clip shapes in {ms:.0f}ms (budget: under 1500)")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} voice-fx checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
