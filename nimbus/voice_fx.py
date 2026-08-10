"""A cold, commanding machine-voice, built entirely from local DSP. $0, no API, ever.

WHAT THIS IS, AND WHAT IT DELIBERATELY IS NOT.

The ask was an "Ultron" voice. Ultron is a specific performance by a specific living
actor in a copyrighted film, and cloning a real person's voice from that audio is a
line this project does not cross - it is someone's actual voice and likeness, taken
without consent. So this does not clone anyone. It takes Nimbus's OWN synthetic voice
and shapes its CHARACTER into the thing the request was really reaching for: a deep,
calm, resonant, faintly-more-than-human AI that sounds like it is certain of
everything. An original villain register, not a stolen one - and because it is pure
local DSP over a local TTS voice, it runs forever with no key, no credit, no network.

THE CHAIN, and why each link earns its place:

  DEEPEN     pitch shifted down a few semitones. Authority lives in the low register;
             this is the single biggest contributor to "commanding".
  DOUBLE     a second copy, detuned a few cents and delayed a few milliseconds, mixed
             under the dry. The ear cannot quite resolve it as one speaker - that is
             the uncanny "not entirely human" quality, done with physics, not cliche.
  SPACE      a short plate-style reverb. Scale. The voice sounds like it occupies a
             room larger than your laptop.
  WEIGHT     a low shelf lift and a high shelf trim - darker, heavier timbre, less
             hiss. The difference between "deep voice" and "deep PRESENCE".

Ring modulation and heavy vocoding are deliberately left out: they read as a 1980s
robot, which is the opposite of menacing. Restraint is what makes it sound expensive.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("nimbus.voice_fx")


@dataclass(frozen=True)
class Preset:
    semitones: float          # how far down; negative is deeper
    detune_cents: float       # the doubled layer's pitch offset
    double_delay_ms: float    # and its delay
    double_gain: float        # how loud the double sits under the dry
    reverb: float             # wet mix, 0..1
    reverb_decay: float       # tail length feel, 0..1
    low_shelf_db: float       # weight
    high_shelf_db: float      # de-hiss / darken
    drive: float              # gentle saturation for density, 1.0 = none


# The commanding-AI register. Tuned by ear against the request, conservative on
# purpose: every value is the smallest that still reads.
SOVEREIGN = Preset(
    semitones=-3.0, detune_cents=-16.0, double_delay_ms=11.0, double_gain=0.42,
    reverb=0.22, reverb_decay=0.5, low_shelf_db=4.0, high_shelf_db=-4.0, drive=1.25,
)
# A lighter version - still clearly Nimbus, just deeper and calmer. For when the full
# preset is too much for everyday chat.
GRAVITAS = Preset(
    semitones=-1.5, detune_cents=-8.0, double_delay_ms=8.0, double_gain=0.22,
    reverb=0.12, reverb_decay=0.4, low_shelf_db=2.5, high_shelf_db=-2.0, drive=1.1,
)

# The butler register — a JARVIS-class British AI: calm, precise, quietly powerful.
# Almost no theatre. A whisper of depth, a small clean room, and clarity; the voice
# should sound like it is standing just behind your shoulder, not booming from a
# cathedral. Pair with a British male base (kokoro:bm_george / bm_daniel).
BUTLER = Preset(
    semitones=-1.0, detune_cents=0.0, double_delay_ms=0.0, double_gain=0.0,
    reverb=0.08, reverb_decay=0.3, low_shelf_db=2.0, high_shelf_db=1.0, drive=1.05,
)

PRESETS = {"sovereign": SOVEREIGN, "gravitas": GRAVITAS, "butler": BUTLER}

# Named voice personas: a base voice paired with a character preset, so the whole
# voice is one word in config. `fx:<preset>:<base>` still works for anything custom.
VOICES = {
    "jarvis":    "fx:butler:kokoro:bm_george",     # British AI butler
    "sovereign": "fx:sovereign:kokoro:am_michael",  # cold, commanding (the Ultron-feel)
    "gravitas":  "fx:gravitas:kokoro:am_michael",   # deep and calm, still Nimbus
}


def _pitch_shift(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Deepen by RESAMPLING, not phase-vocoding.

    librosa.effects.pitch_shift is the "correct" pitch-preserving-duration answer and
    it measured 8,045ms on a 3-second clip - called twice in this chain, it alone blew
    a two-minute test. Resampling is O(n) and runs in single-digit ms, at the cost of
    changing duration: lowering the pitch also slows the voice down. For a commanding
    machine register that is not a cost, it is the point - a shade slower and deeper
    reads as more deliberate, more certain. So the trade is taken on purpose.
    """
    if abs(semitones) < 0.01:
        return audio
    from fractions import Fraction

    from scipy.signal import resample_poly

    ratio = 2.0 ** (semitones / 12.0)          # <1 lowers pitch
    frac = Fraction(1.0 / ratio).limit_denominator(200)
    up, down = frac.numerator, frac.denominator
    if up == down:
        return audio
    return resample_poly(audio, up, down).astype(np.float32)


def _shelf(audio: np.ndarray, sr: int, freq: float, gain_db: float, low: bool) -> np.ndarray:
    """One-pole shelving EQ. Cheap, and enough to move timbre without a filter design."""
    if abs(gain_db) < 0.01:
        return audio
    from scipy.signal import lfilter

    gain = 10 ** (gain_db / 20.0)
    # A gentle first-order shelf built from a one-pole split into low/high bands.
    a = np.exp(-2.0 * np.pi * freq / sr)
    lowband = lfilter([1 - a], [1, -a], audio)
    highband = audio - lowband
    if low:
        return (lowband * gain + highband).astype(np.float32)
    return (lowband + highband * gain).astype(np.float32)


def _reverb(audio: np.ndarray, sr: int, wet: float, decay: float) -> np.ndarray:
    """Schroeder plate: four parallel feedback combs, two series allpasses.

    Every delay line is an IIR filter, so scipy.signal.lfilter runs the whole thing
    in C - the earlier per-sample Python loop was correct in shape and hopelessly slow
    on the hot path. A comb is  y[n] = x[n] + fb*y[n-d]  (a = [1, 0..., -fb]); an
    allpass is  y[n] = -g*x[n] + x[n-d] + g*y[n-d].
    """
    if wet < 0.001:
        return audio
    from scipy.signal import lfilter

    def comb(x: np.ndarray, delay_ms: float, fb: float) -> np.ndarray:
        d = max(1, int(sr * delay_ms / 1000.0))
        a = np.zeros(d + 1, dtype=np.float64)
        a[0], a[d] = 1.0, -fb
        return lfilter([1.0], a, x)

    def allpass(x: np.ndarray, delay_ms: float, g: float) -> np.ndarray:
        d = max(1, int(sr * delay_ms / 1000.0))
        b = np.zeros(d + 1, dtype=np.float64); b[0], b[d] = -g, 1.0
        a = np.zeros(d + 1, dtype=np.float64); a[0], a[d] = 1.0, -g
        return lfilter(b, a, x)

    fb = 0.75 + 0.2 * decay
    x = audio.astype(np.float64)
    wetsig = np.mean([comb(x, dm, fb) for dm in (29.7, 37.1, 41.1, 43.7)], axis=0)
    for dm, g in ((5.0, 0.7), (1.7, 0.7)):
        wetsig = allpass(wetsig, dm, g)
    peak = np.abs(wetsig).max() or 1.0
    wetsig = wetsig / peak * (np.abs(audio).max() or 1.0)
    return ((1 - wet) * audio + wet * wetsig).astype(np.float32)


def _double(audio: np.ndarray, sr: int, cents: float, delay_ms: float,
            gain: float) -> np.ndarray:
    """A detuned, delayed copy mixed under the dry - the 'more than one voice' effect."""
    if gain < 0.001:
        return audio
    shifted = _pitch_shift(audio, sr, cents / 100.0)
    d = int(sr * delay_ms / 1000.0)
    pad = np.zeros(d, dtype=np.float32)
    delayed = np.concatenate([pad, shifted])[: len(audio)]
    return (audio + gain * delayed).astype(np.float32)


def _saturate(audio: np.ndarray, drive: float) -> np.ndarray:
    if drive <= 1.001:
        return audio
    # tanh soft-clip for density, then level-match so it does not just get louder.
    out = np.tanh(audio * drive)
    peak = float(np.abs(out).max()) or 1.0
    return (out / peak * (float(np.abs(audio).max()) or 1.0)).astype(np.float32)


def apply(audio: np.ndarray, sr: int, preset: str | Preset = "sovereign") -> np.ndarray:
    """Shape a rendered utterance into the commanding-AI voice. Pure local DSP."""
    p = PRESETS[preset] if isinstance(preset, str) else preset
    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0:
        return x
    x = _pitch_shift(x, sr, p.semitones)
    x = _double(x, sr, p.detune_cents, p.double_delay_ms, p.double_gain)
    x = _shelf(x, sr, 220.0, p.low_shelf_db, low=True)
    x = _shelf(x, sr, 3800.0, p.high_shelf_db, low=False)
    x = _saturate(x, p.drive)
    x = _reverb(x, sr, p.reverb, p.reverb_decay)
    # Final safety: never clip the speakers, and leave real headroom. A sample at
    # 0.99 reads as clipping on many DACs even though it is technically in range;
    # normalising anything above 0.95 keeps the loud presets (sovereign, with its
    # double + reverb summing near full scale) clean rather than harsh.
    peak = float(np.abs(x).max())
    if peak > 0.95:
        x = x / peak * 0.95
    return x.astype(np.float32)
