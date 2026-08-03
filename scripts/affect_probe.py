"""Measure the affect model, and prove the two rules hold. P9/S1.

  uv run scripts/affect_probe.py <file.wav> [more.wav ...]
  uv run scripts/affect_probe.py --record 5      record from the mic, then read
  uv run scripts/affect_probe.py --rules         no model needed; checks the guarantees

The --rules mode is the important one. It asserts that nothing Nimbus sends to a model
names an emotion, and that a disabled or missing model changes nothing. Those are the
properties that make this feature safe to ship, and they are cheap to break silently.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.affect import BEHAVIOUR, DIRECTION, MIN_CONFIDENCE, Affect  # noqa: E402

console = Console()

# Words that must never reach a model. If a direction contains one, Nimbus is one
# obedient model away from saying "I can tell you're angry".
FORBIDDEN_IN_DIRECTION = [
    "angry", "sad", "happy", "fearful", "afraid", "upset", "stressed", "emotion",
    "feeling", "mood", "disgusted", "surprised", "detected", "you seem", "you sound",
]


def check_rules() -> int:
    fails = 0
    console.print("[bold]Rule 1 — nothing sent to a model names an emotion[/bold]")
    for name, text in DIRECTION.items():
        hits = [w for w in FORBIDDEN_IN_DIRECTION if w in text.lower()]
        ok = not hits
        fails += 0 if ok else 1
        console.print(f"  {'[green]ok[/green]  ' if ok else '[red]FAIL[/red]'} "
                      f"{name:<8} {'clean' if ok else 'contains ' + ', '.join(hits)}")

    console.print("\n[bold]Rule 2 — neutral speech changes nothing[/bold]")
    for label in ("neutral", "other", "unknown"):
        ok = label not in BEHAVIOUR
        fails += 0 if ok else 1
        console.print(f"  {'[green]ok[/green]  ' if ok else '[red]FAIL[/red]'} "
                      f"{label:<8} maps to no behaviour")

    console.print("\n[bold]Rule 3 — off by default, and absent means harmless[/bold]")
    import os

    was = os.environ.pop("NIMBUS_AFFECT", None)
    a = Affect()
    ok = not a.enabled()
    fails += 0 if ok else 1
    console.print(f"  {'[green]ok[/green]  ' if ok else '[red]FAIL[/red]'} "
                  f"disabled without NIMBUS_AFFECT=1")

    a.start("k", "does-not-exist.wav")          # must not raise
    got = a.collect("k")
    ok = got is None
    fails += 0 if ok else 1
    console.print(f"  {'[green]ok[/green]  ' if ok else '[red]FAIL[/red]'} "
                  f"start/collect on a missing file returns None, does not raise")

    os.environ["NIMBUS_AFFECT"] = "1"
    b = Affect(model_id="definitely/not-a-real-model")
    b.start("k2", str(ROOT / ".last_recording.wav"))
    got = b.collect("k2", wait_ms=4000)
    ok = got is None
    fails += 0 if ok else 1
    console.print(f"  {'[green]ok[/green]  ' if ok else '[red]FAIL[/red]'} "
                  f"an unloadable model yields no reading, does not raise")
    if was is None:
        os.environ.pop("NIMBUS_AFFECT", None)
    else:
        os.environ["NIMBUS_AFFECT"] = was

    console.print(f"\n[bold]{'all rules hold' if not fails else str(fails) + ' RULE FAILURES'}[/bold]")
    return 1 if fails else 0


def record(seconds: int) -> str:
    import sounddevice as sd
    import numpy as np
    import wave

    sr = 16000
    console.print(f"[bold]Recording {seconds}s[/bold] — say something with feeling…")
    buf = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    out = ROOT / "data" / "affect_sample.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(buf.tobytes())
    console.print(f"[dim]wrote {out}[/dim]")
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="*")
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--rules", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")

    if args.rules:
        return check_rules()

    paths = list(args.wavs)
    if args.record:
        paths.append(record(args.record))
    if not paths:
        console.print("give me a wav, or --record 5, or --rules")
        return 1

    import os
    os.environ["NIMBUS_AFFECT"] = "1"
    a = Affect()

    t = Table(title=f"emotion2vec — confidence floor {MIN_CONFIDENCE}")
    for c in ("file", "label", "score", "behaviour", "ms", "what Nimbus does"):
        t.add_column(c, justify="right" if c in ("score", "ms") else "left", overflow="fold")

    for p in paths:
        t0 = time.perf_counter()
        r = a.read(p)
        ms = (time.perf_counter() - t0) * 1000
        if r is None:
            t.add_row(Path(p).name[:26], "[dim]—[/dim]", "-", "[dim]none[/dim]",
                      f"{ms:,.0f}", "[dim]behaves exactly as normal[/dim]")
        else:
            t.add_row(Path(p).name[:26], r.label, f"{r.score:.2f}", r.behaviour,
                      f"{r.ms:,.0f}", r.direction[:60] + "…")
    console.print(t)
    console.print("[dim]A blank row is the common case and the correct one: neutral "
                  "speech, or a reading below the floor, must change nothing.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
