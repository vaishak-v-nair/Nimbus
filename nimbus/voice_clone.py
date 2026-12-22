"""Voice cloning — the pipeline the Instagram reels use, wired for Nimbus. You drive it.

WHAT THIS IS. A local, $0, offline voice-conversion pipeline: give it a few seconds
of a REFERENCE voice and it makes Nimbus speak in that timbre. This is the same
capability behind the "real-life JARVIS" reels — they run Coqui XTTS or RVC on movie
clips. It is very doable, and here it is.

THE LINE, drawn once and honestly. This module never FETCHES a voice. It reads a
reference file that YOU placed in `voices/clones/<name>/reference.wav`, from audio you
have the right to use. I will not go and pull a specific real actor's performance out
of a copyrighted film to clone it — that is someone's actual voice and likeness. But
your machine, your reference, your call: the tool is here and it does not ask what the
reference is. What you do with a clone — especially publishing it — is a decision, and
a legal one, that stays with you.

WHY XTTS, and the catch you should know. The backend is Coqui XTTS-v2: zero-shot, no
training, clones from ~6-10s of reference, runs entirely local. Its model licence is
NON-COMMERCIAL (Coqui Public Model License). That is fine for a personal assistant and
it is why cloning is OPT-IN and separate from the $0-forever core — but it means a
cloned voice cannot ship in the eventual commercial release. For that, the MIT-licensed
RVC path is the future backend; the interface here is written to swap.

Nothing here runs until you install the backend: `uv run scripts/setup_voice_clone.py`.
Until then Nimbus uses its own local voices, which owe nothing to anyone.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.voice_clone")

CLONES = ROOT / "voices" / "clones"
XTTS_SR = 24000
_tts = None                       # the backend model, loaded once


class NeedsSetup(RuntimeError):
    """The clone backend is not installed. Points the caller at the fix."""


def available() -> bool:
    try:
        import TTS  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def clones_dir() -> Path:
    CLONES.mkdir(parents=True, exist_ok=True)
    return CLONES


def list_clones() -> list[str]:
    """The clones you have set up — each a folder with a reference.wav you placed."""
    if not CLONES.exists():
        return []
    return sorted(p.name for p in CLONES.iterdir()
                  if p.is_dir() and (p / "reference.wav").is_file())


def reference_for(name: str) -> Path:
    """The reference audio for a named clone. Must already exist — this never creates
    or downloads it; that is the boundary the whole module is built around."""
    ref = CLONES / name / "reference.wav"
    if not ref.is_file():
        raise FileNotFoundError(
            f"no reference for clone {name!r}. Put a few seconds of the voice you have "
            f"the right to use at {ref} (see voices/clones/README.md).")
    return ref


def _backend():
    global _tts
    if _tts is not None:
        return _tts
    if not available():
        raise NeedsSetup("voice cloning backend not installed — run "
                         "`uv run scripts/setup_voice_clone.py` once to enable it.")
    import torch
    from TTS.api import TTS

    # CPU is supported but slow; the GPU path is used when present.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("loading XTTS-v2 on %s (first load downloads the model, ~1.8GB)", device)
    _tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _tts


def synth(text: str, clone: str) -> np.ndarray:
    """Speak `text` in the cloned voice. Raises NeedsSetup if the backend is absent,
    FileNotFoundError if the reference was never placed — both actionable, neither a
    silent failure."""
    ref = reference_for(clone)          # fails loudly if you have not supplied it
    tts = _backend()
    wav = tts.tts(text=text, speaker_wav=str(ref), language="en")
    return np.asarray(wav, dtype=np.float32)


def render(clone: str):
    """A (render_fn, sample_rate) pair matching the TTS interface the voice loop uses,
    so a clone slots in anywhere a normal voice does — including under DSP as
    `fx:sovereign:clone:<name>`.

    Validates the reference AT LOAD, not at first synth — the same principle the
    Kokoro voice loader follows: a voice that is going to fail should fail while there
    is still a way to fall back, not go silent mid-sentence."""
    reference_for(clone)                 # raises now if the reference is not there
    if not available():
        raise NeedsSetup("voice cloning backend not installed — run "
                         "`uv run scripts/setup_voice_clone.py` once to enable it.")

    def _r(s: str) -> np.ndarray:
        return synth(s, clone)
    return _r, XTTS_SR
