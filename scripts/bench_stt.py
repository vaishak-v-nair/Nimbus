"""Which Whisper is fast enough AND still hears you? Measured on real recordings.

STT is 922ms of a 3.05s median turn - the single largest stage after the model was
fixed. Making it faster is easy; making it faster without making Nimbus mishear is
the whole question, and this project has already been burned by a "faster" pipeline
that hallucinated.

So: run every candidate over the SAME real audio - the gate recordings, this
person's voice, this microphone, this room - and score two things at once.

  LATENCY   median and p95 per config
  AGREEMENT word error rate against the current shipping config, which is the best
            transcription we have. Not ground truth, but the right reference: the
            question is not "is medium.en perfect" but "does a faster model still
            hear what medium.en hears".

A config is only a candidate if it is BOTH meaningfully faster and close to the
reference. Fast and wrong is worse than slow and right, because a mishearing
becomes a wrong action.

  uv run scripts/bench_stt.py --n 25
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

console = Console()

# (model, beam). The reference is first and everything is scored against it.
CONFIGS = [
    ("medium.en", 5),      # what ships today
    ("medium.en", 1),
    ("small.en", 5),
    ("small.en", 1),
    ("base.en", 1),
    ("distil-small.en", 1),
]


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def wer(ref: str, hyp: str) -> float:
    """Word error rate. Levenshtein over words, normalised by reference length."""
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(r)


def pick(model, n: int, scan: int = 150) -> list[tuple[Path, str]]:
    """Clips containing ACTUAL SPEECH, chosen by transcribing them - not by loudness.

    The first version selected on peak amplitude > 0.05, which was correct until the
    microphone gain went up: the ambient floor is now 0.375, so that filter admitted
    pure room noise and the benchmark measured how differently each model
    HALLUCINATES on silence. Word error rates came back above 100% - the tell that a
    measurement is broken rather than a model being bad, since a hypothesis cannot be
    more wrong than a reference is long unless it is inventing words wholesale.

    So the reference model chooses the corpus: a clip counts only if the reference
    decodes real, non-phantom words out of it. Slower to set up, and it is the
    difference between measuring transcription and measuring noise.
    """
    from nimbus.listen import is_phantom

    files = sorted((ROOT / "recordings").glob("*.wav"),
                   key=lambda p: p.stat().st_mtime, reverse=True)[:scan]
    out: list[tuple[Path, str]] = []
    for p in files:
        if len(out) >= n:
            break
        try:
            a = load_wav(p)
        except Exception:  # noqa: BLE001
            continue
        if a.size < 16000:
            continue
        segs, _ = model.transcribe(a, language="en", beam_size=5, vad_filter=True,
                                   condition_on_previous_text=False, temperature=0.0)
        text = " ".join(s.text for s in segs).strip()
        if len(text.split()) >= 3 and not is_phantom(text):
            out.append((p, text))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="recordings to score")
    args = ap.parse_args()

    import cuda_dlls

    cuda_dlls.enable()
    from faster_whisper import WhisperModel

    warm = np.zeros(16000, dtype=np.float32)
    console.print("[dim]selecting clips that contain real speech "
                  "(reference model decides, not loudness)...[/dim]")
    ref_model = WhisperModel(CONFIGS[0][0], device="cuda", compute_type="int8")
    list(ref_model.transcribe(warm, language="en", beam_size=1)[0])
    picked = pick(ref_model, args.n)
    del ref_model
    if not picked:
        console.print("[red]no recordings with real speech found[/red]")
        return 1
    clips = [p for p, _t in picked]
    console.print(f"[bold]{len(clips)} recordings with real speech[/bold] "
                  f"(this mic, this room, this voice)")
    for _p, t in picked[:3]:
        console.print(f"  [dim]{t[:70]!r}[/dim]")
    console.print()

    reference: dict[str, str] = {}
    rows = []

    for name, beam in CONFIGS:
        try:
            t0 = time.perf_counter()
            model = WhisperModel(name, device="cuda", compute_type="int8")
            list(model.transcribe(warm, language="en", beam_size=1)[0])
            load_s = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]{name}: unavailable ({type(e).__name__})[/yellow]")
            continue

        times, texts = [], {}
        for p in clips:
            audio = load_wav(p)
            t0 = time.perf_counter()
            segs, _ = model.transcribe(audio, language="en", beam_size=beam,
                                       vad_filter=True, condition_on_previous_text=False,
                                       temperature=0.0)
            text = " ".join(s.text for s in segs).strip()
            times.append((time.perf_counter() - t0) * 1000)
            texts[p.name] = text

        label = f"{name} beam {beam}"
        if not reference:
            reference = texts
            errs = [0.0]
            label += "  (reference)"
        else:
            errs = [wer(reference.get(k, ""), v) for k, v in texts.items()]

        times.sort()
        rows.append({
            "label": label,
            "p50": statistics.median(times),
            "p95": times[max(0, int(len(times) * 0.95) - 1)],
            "wer": statistics.mean(errs) * 100,
            "load": load_s,
            "empty": sum(1 for v in texts.values() if not v),
        })
        del model

    ref_p50 = rows[0]["p50"]
    t = Table(title="STT candidates — speed AND agreement, on real audio")
    for c in ("config", "p50 ms", "p95 ms", "vs ref", "WER%", "empty", "load s", "verdict"):
        t.add_column(c, justify="left" if c == "config" else "right")
    for r in rows:
        speedup = ref_p50 / r["p50"] if r["p50"] else 0
        # A candidate must be BOTH clearly faster and clearly close. 10% WER against
        # the reference is roughly one wrong word in ten - already enough to turn
        # "pause the music" into something else.
        if r["label"].endswith("(reference)"):
            verdict = "[dim]current[/dim]"
        elif r["wer"] > 10:
            verdict = "[red]mishears[/red]"
        elif speedup < 1.25:
            verdict = "[yellow]not faster enough[/yellow]"
        else:
            verdict = "[green]CANDIDATE[/green]"
        t.add_row(r["label"], f"{r['p50']:.0f}", f"{r['p95']:.0f}",
                  f"{speedup:.2f}x", f"{r['wer']:.1f}", str(r["empty"]),
                  f"{r['load']:.1f}", verdict)
    console.print(t)
    console.print("\n[dim]WER is measured against the current config, not ground "
                  "truth: the question is whether a faster model still hears what "
                  "the shipping one hears.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
