"""How Nimbus hears and how it sounds: speech to text, and text to a voice. All on this PC.

Every way of running Nimbus (the live loop, LiveKit, the setup page, the demo) uses these,
so a fix to its hearing or its voice is made once.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from rich.console import Console

from . import assets

assets.use_local_cache()     # before faster_whisper, which reads the location once
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLE_RATE = 16_000
# medium.en, chosen by A/B on real recordings of THIS voice (2026-08-01). On the same
# three takes distil-small.en produced "what the airiness" where medium.en produced
# "what the heck". It costs ~440ms more (273 -> 710ms) and the budget has it: measured
# exchanges ran 0.58-0.81s against a 2.0s gate, so this lands ~1.0-1.25s.
# NIMBUS_LANG (hi, ml, ta, te, kn, bn, mr, or "auto") switches the ear to a
# multilingual Whisper: the .en models cannot hear Indian languages at all.
# large-v3-turbo is the multilingual model with real Indic accuracy at int8 (~1.6GB).
STT_LANG = os.environ.get("NIMBUS_LANG", "en").lower()
# Without a usable NVIDIA card, medium.en takes many seconds a sentence on a processor,
# so assets.ears_model() picks a smaller one there. SMOKE_STT_MODEL overrides.
STT_MODEL = assets.ears_model()
STT_BEAM = int(os.environ.get("SMOKE_STT_BEAM", "5"))
# Live mode calls transcribe() on every VAD trigger, including false ones. Printing
# the model banner and an empty "Heard:" for each buried the actual conversation.
QUIET = False
_stt_model = None      # loaded once per process, not once per utterance
console = Console()


def for_speech(text: str) -> str:
    """Strip markdown before it reaches TTS.

    Chat models answer in markdown. Piper reads it literally, so "**Buying**
    makes sense" is spoken as "asterisk asterisk Buying asterisk asterisk". The
    fix belongs here, not in the prompt: no instruction reliably stops every
    model from ever emitting a bullet.
    """
    t = re.sub(r"```.*?```", " ", text, flags=re.S)          # code fences
    t = re.sub(r"`([^`]*)`", r"\1", t)                        # inline code
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)                  # bold
    t = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", t)    # italic
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)       # headings
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.M)            # bullets
    t = re.sub(r"^\s*\d+\.\s+", "", t, flags=re.M)            # numbered lists
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)            # links -> label
    # Reopen sentences a model glued shut ("2026.Anything else"). Without the space
    # the splitter treats both as one sentence and TTS reads a fused non-word.
    # A capital letter AFTER the mark is the tell: decimals (3.14) and versions
    # (v2.5) are followed by digits, and abbreviations (U.S.A) are preceded by
    # capitals, so neither can match.
    t = re.sub(r"(?<=[a-z0-9])([.!?])(?=[A-Z])", r"\1 ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Collapse degeneration loops. A gate run spoke "Got it, note saved. We need to
    # respond." FIVE times over - the repeating unit was a PAIR of sentences, so a
    # last-sentence check sails right past it. This drops any tail of up to three
    # sentences that exactly repeats the tail before it, repeatedly, which reduces
    # A B A B A to A B A. A person who heard themselves looping would stop; this is
    # that reflex, installed where the loop actually happens.
    out: list[str] = []
    for s in re.split(r"(?<=[.!?])\s+", t):
        out.append(s)
        collapsed = True
        while collapsed:
            collapsed = False
            for k in (1, 2, 3):
                if len(out) >= 2 * k and [x.casefold() for x in out[-k:]] == \
                        [x.casefold() for x in out[-2 * k:-k]]:
                    del out[-k:]
                    collapsed = True
                    break
    return " ".join(out)


# Fraction of samples at digital full scale before the take is called clipped. A few
# stray samples are normal on a plosive; a percent of them is a destroyed signal.
CLIP_CEILING = 0.98
CLIP_FRACTION = 0.005


def audio_health(mono: np.ndarray) -> dict:
    """peak, clipped fraction, and the quiet floor - the three numbers that decide
    whether a transcript can be believed."""
    a = np.abs(mono)
    if a.size == 0:
        return {"peak": 0.0, "clipped": 0.0, "floor": 0.0}
    quiet = np.sort(a)[: max(1, a.size // 5)]      # quietest fifth ~ the room
    return {"peak": float(a.max()),
            "clipped": float((a >= CLIP_CEILING).mean()),
            "floor": float(quiet.mean())}


def transcribe(audio: np.ndarray) -> str | None:
    try:
        from . import cuda_dlls  # must run before faster_whisper imports ctranslate2

        cuda_dlls.enable()
        from faster_whisper import WhisperModel
    except Exception as e:
        console.print(f"[red]STT skipped: faster-whisper not importable ({e})[/red]")
        return None

    # LOAD ONCE. This used to construct WhisperModel on EVERY call - invisible in a
    # one-shot smoke test, catastrophic in a continuous loop: medium.en takes seconds
    # to load, and it was being paid per utterance. Measured live at 10.66s for a turn
    # that should be under one.
    global _stt_model
    warm = np.zeros(SAMPLE_RATE, dtype=np.float32)
    if _stt_model is None:
        try:
            _stt_model = WhisperModel(STT_MODEL, device="cuda", compute_type="int8")
            # ctranslate2 fails LAZILY: the constructor succeeds without the CUDA
            # DLLs and only dies on the first encode, so warm up inside the try or
            # the fallback never fires and the crash lands mid-conversation.
            list(_stt_model.transcribe(warm, language=(None if STT_LANG == "auto" else STT_LANG), beam_size=1)[0])
            if not QUIET:
                console.print(f"[dim]STT {STT_MODEL} on CUDA (beam {STT_BEAM})[/dim]")
        except Exception as e:
            console.print(
                f"[yellow]CUDA unavailable ({type(e).__name__}: "
                f"{str(e).splitlines()[0][:70]}) — STT on CPU[/yellow]"
            )
            _stt_model = WhisperModel(STT_MODEL, device="cpu", compute_type="int8")
            list(_stt_model.transcribe(warm, language=(None if STT_LANG == "auto" else STT_LANG), beam_size=1)[0])
    model = _stt_model

    if audio.size == 0:
        return None

    # HALLUCINATION GUARDS. Whisper does not fail by returning nothing; it fails by
    # returning something confident and invented. Four settings and one filter:
    #
    #   temperature=0        no sampling fallback. The default ladder retries with
    #                        rising temperature when a decode looks bad, and a hot
    #                        retry on unclear audio is exactly when it makes things up.
    #   no_speech_threshold  drop a segment the model itself thinks is silence.
    #   log_prob_threshold   drop a segment it is not confident about.
    #   compression_ratio    catches the repetition shape ("you you you you"), where
    #                        the text compresses far better than real speech.
    #
    # These are cheap and they only ever REMOVE output, so the failure mode is
    # hearing nothing rather than hearing something that was never said. For a
    # thing that takes actions on your behalf, that is the right direction to fail.
    segments, info = model.transcribe(
        audio,
        language=(None if STT_LANG == "auto" else STT_LANG),
        beam_size=STT_BEAM,
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )
    kept, dropped = [], []
    for s in segments:
        if getattr(s, "no_speech_prob", 0.0) > 0.6:
            dropped.append(s.text.strip())
            continue
        kept.append(s.text.strip())
    text = " ".join(kept).strip()

    from .listen import is_phantom

    if is_phantom(text):
        # The subtitle boilerplate Whisper emits on silence - "Thank you.",
        # "Thanks for watching!" - is not something a person says to an assistant.
        if not QUIET:
            console.print(f"[yellow]Ignoring {text!r} — that's what Whisper says when "
                          f"it hears nothing.[/yellow]")
        return None
    if dropped and not QUIET:
        console.print(f"[dim]dropped {len(dropped)} low-confidence segment(s)[/dim]")
    if not QUIET:
        console.print(f"[bold]Heard:[/bold] {text!r}")
    return text or None


_tts_cache: dict[str, tuple] = {}
SPEECH_CACHE_LINES = 128


def _remember(render):
    """Reuse audio for lines already spoken. Memory only: replies are personal, so the
    audio is never written to disk. Rendering is serialised because the phonemizer
    (espeak) keeps global state and is not safe to call from two threads at once.
    """
    import threading
    from functools import lru_cache

    lock = threading.Lock()
    cached = lru_cache(maxsize=SPEECH_CACHE_LINES)(render)

    def speak_line(s: str) -> np.ndarray:
        with lock:
            return cached(s).copy()

    return speak_line


def load_voice(name: str) -> tuple:
    """Return (render_fn, sample_rate) for a voice name, loaded once per process.

    Two engines, chosen by the name rather than by a flag:

      kokoro:<voice>   the natural one. ~1,255ms a line, 2.8x realtime.
      <piper-voice>    the fast one. ~171ms a line, 21x realtime.

    Kokoro was REJECTED here on 2026-07-30 at 2,369-7,680ms on CPU, and that was
    true. Installing CUDA for Whisper gave onnxruntime a working GPU provider and
    the same model now runs at ~1,255ms. A measurement is true about a
    CONFIGURATION, not about a model — this is the second time in this project a
    settled decision was overturned by a change somewhere else entirely.

    The model is cached per process because loading it costs far more than using it,
    and a voice assistant that reloads its voice every sentence is the same bug the
    Whisper path had (36,539ms first call against 582ms cached).
    """
    if name in _tts_cache:
        return _tts_cache[name]

    # fx:<preset>:<base voice> - wrap ANY base voice in a local DSP character.
    # "fx:sovereign:kokoro:am_michael" is the deep, commanding AI register, entirely
    # offline. The preset shapes character; the base voice is still whatever follows.
    if name.startswith("fx:"):
        from . import voice_fx

        _, preset, base = name.split(":", 2)
        base_render, sr = load_voice(base)

        def render(s: str) -> np.ndarray:
            return voice_fx.apply(base_render(s), sr, preset)

        _tts_cache[name] = (render, sr)
        return _tts_cache[name]

    # clone:<name> — a voice cloned from a reference YOU placed. Composes under DSP as
    # fx:sovereign:clone:<name>. Raises with an actionable message if the backend is
    # not set up, rather than failing silent mid-sentence.
    if name.startswith("clone:"):
        from . import voice_clone

        return voice_clone.render(name.split(":", 1)[1])

    if name.startswith("kokoro:"):
        from kokoro_onnx import Kokoro

        # kokoro:<voice>                       one stock voice
        # kokoro:bm_george*0.6+am_michael*0.4  a BLEND - Kokoro voices are style
        #                                      vectors, so a weighted mix is a new,
        #                                      original timbre: Apache-2.0, offline, $0
        # kokoro:hf_alpha@hi                   any of the above in another language
        #                                      (Kokoro ships Hindi, among others)
        spec = name.split(":", 1)[1] or "bm_george"
        spec, _, lang = spec.partition("@")
        lang = lang or "en-us"
        parts = []
        for term in spec.split("+"):
            vid, _, w = term.strip().partition("*")
            parts.append((vid.strip(), float(w) if w else 1.0))
        k = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
        # Validate the voice HERE, not at synthesis time. Kokoro loads happily with a
        # bad voice id and only raises when you ask it to speak - which means the
        # fallback never fires and the assistant goes mute mid-sentence instead of
        # quietly using Piper. Fail at load, where there is still a way out.
        available = list(k.get_voices()) if hasattr(k, "get_voices") else []
        for vid, _w in parts:
            if available and vid not in available:
                raise ValueError(f"kokoro voice {vid!r} not available "
                                 f"(have: {', '.join(sorted(available)[:6])}…)")
        if len(parts) == 1:
            voice = parts[0][0]
        else:
            total = sum(w for _v, w in parts)
            voice = sum(k.get_voice_style(v) * (w / total) for v, w in parts)

        def render(s: str) -> np.ndarray:
            samples, _sr = k.create(s, voice=voice, speed=1.0, lang=lang)
            return np.asarray(samples, dtype=np.float32)

        _tts_cache[name] = (_remember(render), 24000)
        return _tts_cache[name]

    from piper import PiperVoice

    path = MODELS / (name if name.endswith(".onnx") else f"{name}.onnx")
    voice = PiperVoice.load(str(path))

    def render(s: str) -> np.ndarray:
        pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(s))
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    _tts_cache[name] = (render, voice.config.sample_rate)
    return _tts_cache[name]


# Where a clause may be cut. Commas and semicolons first, then the conjunctions a
# person naturally pauses before anyway - cutting where a speaker would breathe is
# what keeps this from sounding chopped.
_CLAUSE = re.compile(r",|;|:| and | but | so | though | because | while | which ")
# Cut only if the opening sentence is long enough that the wait is audible, keep the
# spoken chunk long enough to carry natural prosody, and leave a real remainder.
# A two-word opening fragment reads as a stutter, which is a worse defect than the
# delay it saves.
FIRST_CLAUSE_MIN = 24
FIRST_CLAUSE_MAX = 60
FIRST_CLAUSE_REMAINDER_MIN = 16
# A comma is a real pause, so a shorter piece can end there without sounding chopped.
# Every character spared is about 25ms less silence before the voice starts.
FIRST_COMMA_MIN = 10
FIRST_COMMA_MAX = 34


def split_first_clause(sentences: list[str]) -> list[str]:
    """Break the opening sentence at its first clause boundary, if that helps.

    Returns the sentence list unchanged when splitting would not pay - short
    openings already synthesize fast, and chopping them only costs naturalness.
    """
    if not sentences:
        return sentences
    head = sentences[0]
    if len(head) <= FIRST_COMMA_MAX:
        return sentences
    best = None
    for m in _CLAUSE.finditer(head):
        # Cut AFTER a comma, BEFORE a conjunction: "well, and I hope" reads wrong
        # spoken as two units; "well," then "and I hope" reads right.
        mark = m.group().strip() in (",", ";", ":")
        cut = m.end() if mark else m.start()
        if cut < (FIRST_COMMA_MIN if mark else FIRST_CLAUSE_MIN):
            continue
        if not mark and len(head) <= FIRST_CLAUSE_MAX:
            continue
        if len(head) - cut < FIRST_CLAUSE_REMAINDER_MIN:
            break
        best = cut
        break
    if best is None:
        return sentences
    return [head[:best].strip(), head[best:].strip()] + sentences[1:]


def spoken_pieces(text: str) -> list[str]:
    """The pieces a reply is spoken in, the first one short so it starts soon."""
    text = for_speech(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    return split_first_clause(sentences)
