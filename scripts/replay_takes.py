"""Replay the archived voice takes through OLD and NEW transcription settings.

Every take in recordings/ is a real utterance from Vaishak's microphone, saved for
exactly this purpose. When he reported "it cannot hear properly, it just hallucinates",
these were already on disk - which means the fix can be judged against his actual voice
instead of against a synthetic tone, and against every take at once rather than the one
that happened to be remembered.

  OLD  what shipped: beam 5, vad_filter, no decoder guards
  NEW  temperature 0, no_speech / log_prob / compression thresholds, phantom filter

Run:  uv run scripts/replay_takes.py
      uv run scripts/replay_takes.py --since 20260803
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.listen import is_phantom  # noqa: E402

console = Console()
CORPUS = ROOT / "recordings"
SR = 16_000


def load(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def speech_fraction(audio: np.ndarray) -> float:
    """Roughly how much of the take is not silence. The point of the whole exercise:
    a fixed 6s window on a 2s utterance is two thirds nothing, and Whisper fills it."""
    if audio.size == 0:
        return 0.0
    frame = SR // 50                                  # 20ms
    n = audio.size // frame
    if not n:
        return 0.0
    energy = np.abs(audio[: n * frame].reshape(n, frame)).max(axis=1)
    return float((energy > 0.02).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="", help="filename prefix, e.g. 20260803")
    args = ap.parse_args()

    takes = sorted(p for p in CORPUS.glob("*.wav") if p.name.startswith(args.since))
    if not takes:
        console.print(f"[yellow]No takes in {CORPUS}[/yellow]")
        return 1

    try:
        import cuda_dlls
        cuda_dlls.enable()
    except Exception:  # noqa: BLE001
        pass
    from faster_whisper import WhisperModel

    console.print(f"[bold]Replaying {len(takes)} real takes[/bold] through both settings\n")
    try:
        model = WhisperModel("medium.en", device="cuda", compute_type="int8")
        list(model.transcribe(np.zeros(SR, dtype=np.float32), language="en", beam_size=1)[0])
    except Exception:  # noqa: BLE001
        console.print("[yellow]CUDA unavailable — CPU[/yellow]")
        model = WhisperModel("medium.en", device="cpu", compute_type="int8")

    def old(audio: np.ndarray) -> str:
        segs, _ = model.transcribe(audio, language="en", beam_size=5,
                                   vad_filter=True, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()

    def new(audio: np.ndarray) -> tuple[str, int]:
        segs, _ = model.transcribe(
            audio, language="en", beam_size=5, vad_filter=True,
            condition_on_previous_text=False, temperature=0.0,
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4)
        kept, dropped = [], 0
        for s in segs:
            if getattr(s, "no_speech_prob", 0.0) > 0.6:
                dropped += 1
                continue
            kept.append(s.text.strip())
        text = " ".join(kept).strip()
        return ("" if is_phantom(text) else text), dropped

    t = Table(title="Real takes — old vs new")
    for c in ("take", "len", "speech", "OLD heard", "NEW heard"):
        t.add_column(c, overflow="fold",
                     justify="right" if c in ("len", "speech") else "left")

    changed = silenced = 0
    for p in takes:
        audio = load(p)
        secs = audio.size / SR
        frac = speech_fraction(audio)
        o = old(audio)
        n, _dropped = new(audio)
        same = o.strip().lower() == n.strip().lower()
        if not same:
            changed += 1
        if o.strip() and not n.strip():
            silenced += 1
        t.add_row(p.name.replace(".wav", ""), f"{secs:.1f}s", f"{frac*100:.0f}%",
                  o or "[dim](nothing)[/dim]",
                  (n or "[yellow](rejected as phantom)[/yellow]")
                  if not same else f"[dim]{n}[/dim]")
    console.print(t)
    console.print(f"\n{changed} of {len(takes)} takes transcribe differently; "
                  f"{silenced} previously-invented lines are now rejected.")
    console.print("[dim]'speech' is the fraction of the take that is not silence. "
                  "A low number is a fixed-window recording padding an utterance.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
