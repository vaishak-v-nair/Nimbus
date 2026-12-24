"""M0 smoke test: measure every stage of the voice loop on this laptop.

The number that decides the project: end-of-speech -> first audio.
M1 gate is p50 <= 2.0s; final target 1.5s (fast tier).

Run:  uv run scripts/smoke_test.py
Requires GROQ_API_KEY in .env for the LLM stage (others skip gracefully).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `from nimbus import ...` works when run as a script
from nimbus import assets  # noqa: E402

assets.use_local_cache()     # before faster_whisper, which reads the location once
MODELS = ROOT / "models"
SAMPLE_RATE = 16_000
RECORD_SECONDS = float(os.environ.get("SMOKE_RECORD_SECONDS", "6"))
LAST_TAKE = ROOT / ".last_recording.wav"
CORPUS = ROOT / "recordings"
PRIME_SECONDS = float(os.environ.get("SMOKE_PRIME_SECONDS", "0.4"))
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
timings: dict[str, float | None] = {}
# Which tier served the last utterance, and the budget that tier is judged against.
last_route: dict[str, object] = {"tier": "fast", "target_s": 2.0}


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


def stage(name: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self

        def __exit__(self, *exc):
            timings[name] = (time.perf_counter() - self.t0) * 1000

    return _Timer()


_devices_shown = False


def record_utterance(hands_free: bool = False) -> np.ndarray:
    # Once per process, not once per exchange. Printing 24 device lines before all 50
    # gate exchanges buries the only lines that matter.
    global _devices_shown
    if not _devices_shown and not hands_free:
        console.print("\n[bold]Audio devices:[/bold]")
        console.print(sd.query_devices())
        _devices_shown = True

    # hands_free skips the Enter prompt and simply waits for speech. Two reasons it
    # exists, and the second is the one that mattered: pressing Enter before every
    # utterance is not how anyone uses an assistant, so the gate was measuring a
    # ritual nobody performs — AND console.input() needs a terminal, which meant the
    # gate could not run detached at all. Removing the prompt removes both.
    if hands_free:
        console.print("\n[bold green]listening — just talk[/bold green]")
    else:
        console.input("\n[bold green]Press Enter to arm the mic...[/bold green]")

    # SPEAK FOR AS LONG AS YOU LIKE. This used to record a fixed six seconds, which is
    # wrong in both directions at once: finish in two seconds and four seconds of
    # silence are recorded anyway, need eight and you are cut off mid-sentence.
    #
    # The padding was also causing the OTHER complaint. Whisper hallucinates confident
    # text on silence - it emits subtitle boilerplate because that is what padded the
    # end of much of its training audio - so a buffer that is two thirds silence is
    # close to the worst possible input. The endpointer is therefore the fix for the
    # mishearing as much as for the timing.
    #
    # PRIME_SECONDS is still discarded: WASAPI needs a moment to spin up and the first
    # frames are unreliable, which cost the leading phoneme on earlier takes.
    from nimbus.listen import FRAME, Endpointer

    # THE MICROPHONE IS ALLOWED TO CHANGE. Switching the Windows default input while
    # a stream is open kills it with PortAudioError -9999 ("no driver installed"),
    # and that is not an exotic failure: it happened the first time someone followed
    # the advice to fix their input gain in Sound settings while the gate listened.
    # Headsets connect and disconnect all day. An assistant that dies when the mic
    # moves is measuring an assumption, not the world - so on a device error we
    # re-ask PortAudio for the CURRENT default and start over, a few times, telling
    # the person what happened. Only after that do we give up.
    ep = Endpointer()
    for attempt in range(4):
        if attempt:
            # Re-enumerate ONLY when recovering: PortAudio reads the default device
            # at init, so this is how a new default becomes visible. Doing it on the
            # happy path would pay init cost per utterance for nothing.
            try:
                sd._terminate(); sd._initialize()
            except Exception:  # noqa: BLE001
                pass
        try:
            stream = sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=FRAME,
                                       dtype="int16", channels=1)
            stream.start()
        except sd.PortAudioError as e:
            console.print(f"[yellow]microphone unavailable ({e}) — "
                          f"waiting for a device...[/yellow]")
            time.sleep(2.0)
            continue
        try:
            for _ in range(int(PRIME_SECONDS * SAMPLE_RATE / FRAME)):
                stream.read(FRAME)                   # discarded
            console.print("[bold cyan]>>> SPEAK — I'll stop when you do <<<[/bold cyan]")
            while True:
                buf, _overflow = stream.read(FRAME)
                if ep.feed(bytes(buf)):
                    break
            break                                    # got an utterance
        except sd.PortAudioError:
            # The device vanished mid-listen. Anything captured so far is from a
            # dying stream - drop it and listen fresh on whatever is default now.
            console.print("[yellow]the microphone changed — reconnecting[/yellow]")
            ep = Endpointer()
            time.sleep(1.0)
        finally:
            try:
                stream.stop(); stream.close()
            except Exception:  # noqa: BLE001
                pass
    else:
        console.print("[red]no working microphone after several attempts — "
                      "check that an input device exists in Sound settings[/red]")
        return np.zeros(0, dtype=np.float32)

    mono = ep.audio()
    if mono is None:
        console.print("[yellow]No speech detected.[/yellow]")
        return np.zeros(0, dtype=np.float32)
    console.print(f"[dim]Heard {ep.seconds:.1f}s of speech. "
                  f"The latency clock starts NOW.[/dim]")

    # Keep every take. Two purposes: A/B STT settings against a real voice without
    # re-recording, and accumulate the corpus the M1 gate needs (50 real exchanges)
    # so any future config change can be re-scored against all of it at once.
    pcm16 = (np.clip(mono, -1, 1) * 32767).astype(np.int16).tobytes()

    def _write(path: Path) -> None:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm16)

    _write(LAST_TAKE)
    CORPUS.mkdir(exist_ok=True)
    archived = CORPUS / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
    _write(archived)
    console.print(f"[dim]saved {archived.relative_to(ROOT)}[/dim]")

    report_level(mono)
    return mono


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


def report_level(mono: np.ndarray) -> dict:
    """Say something useful about the INPUT, in both directions.

    This only ever warned about audio being too quiet, so when the gain went the
    other way it said nothing at all - and clipped audio does not fail, it
    HALLUCINATES. Measured on this machine's own recordings at peak 0.99: three
    Whisper configs produced three unrelated sentences from the same clip
    ("I don't know what to do" / "I am the only one who is in the air" /
    "How do you make it to India"), while the one clip that peaked at 0.60
    decoded identically on all three. No STT model can recover a saturated signal,
    so the only useful thing to do is say so plainly instead of transcribing
    confident nonsense.
    """
    h = audio_health(mono)
    if h["clipped"] > CLIP_FRACTION:
        console.print(f"[red]Mic is CLIPPING ({h['clipped']*100:.1f}% of samples at "
                      f"full scale). Whisper will invent words from this. "
                      f"Lower the input level in Sound settings.[/red]")
    elif h["peak"] < 0.05:
        console.print(f"[yellow]Mic level very low (peak {h['peak']:.3f}) — "
                      f"check input gain[/yellow]")
    elif h["floor"] > 0.05:
        console.print(f"[yellow]Noisy input (room floor {h['floor']:.3f}) — "
                      f"the gain is high enough that silence looks like speech[/yellow]")
    return h


def transcribe(audio: np.ndarray) -> str | None:
    try:
        import cuda_dlls  # must run before faster_whisper imports ctranslate2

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
        with stage("stt_model_load (excluded from budget)"):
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

    with stage("stt_transcribe"):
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

    from nimbus.listen import is_phantom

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


# Two failures this replaces: one-sentence replies could not answer a two-part
# question, and with no tools yet it confidently invented a weather forecast.
# Until the M3 skill layer lands, "I can't know that yet" is the honest answer
# and the one that keeps trust.
SYSTEM_PROMPT = (
    "You are Nimbus, a voice assistant on Windows. Reply in natural spoken language, "
    "brief but complete: if the user asks two things, answer both.\n"
    "You HAVE tools. Use them instead of guessing or apologising:\n"
    "- weather -> get_weather; news, prices, anything current -> web_search\n"
    "- facts about a person, place or thing -> look_up\n"
    "- time or date -> get_time; apps, media, volume, files, screenshots -> the pc tools\n"
    "- reminders and notes -> set_reminder, add_note, search_notes\n"
    "Never say you cannot look something up when a tool can. Never invent a fact a tool "
    "could have given you. Speak plainly, no markdown."
)


# Tools whose OUTPUT is Class L data (design doc, component 6): note bodies, memory,
# file contents. The tool result is composed into speech LOCALLY and never sent to a
# hosted model, so the diary stays on the machine even when a hosted model routed
# the request.
LOCAL_ONLY_RESULTS = {"search_notes", "list_reminders", "find_file"}


def _speak_result(name: str, args: dict, result) -> str:
    """Template a tool result into speech without a model. Used for Class L data."""
    if name == "search_notes":
        rows = result or []
        if not rows:
            return "I couldn't find any notes about that."
        head = "; ".join(r["line"] for r in rows[:3])
        return f"I found {len(rows)} note{'s' if len(rows) != 1 else ''}: {head}"
    if name == "list_reminders":
        rows = result or []
        if not rows:
            return "You have no reminders set."
        return "You have " + ", and ".join(f"{r['text']} at {r['due']}" for r in rows[:3])
    if name == "find_file":
        rows = result or []
        if not rows:
            return "I couldn't find a file matching that."
        from pathlib import Path as _P
        return f"I found {len(rows)}. The first is {_P(rows[0]).name}"
    return str(result)


def ask_llm(text: str) -> str | None:
    """Hear, decide, ACT, then speak the result.

    Until now this only ever produced conversation: the 16 tools existed and the voice
    loop never attached them, so Nimbus could not check the time it already knew how to
    read. This is the loop that gives it hands.
    """
    router = get_router()
    if router is None:
        return None

    import json as _json

    from nimbus import NoProviderAvailable, classify
    from nimbus.tools import ConfirmationRequired, Executor, registry

    global _executor
    if _executor is None:
        _executor = Executor()

    # A pending confirmation owns the next utterance entirely - "confirm" must not be
    # routed to a model and answered conversationally.
    if _executor.awaiting_confirmation:
        out = _executor.resolve_confirmation(text)
        return str(out.result) if out.ok else (out.error or "Cancelled.")

    task = classify(text)
    try:
        with stage("llm_full_reply"):
            calls, said, choice = router.ask_with_tools(
                text, registry.openai_schemas(), system=SYSTEM_PROMPT, task=task,
            )
            timings["llm_first_token"] = timings.get("llm_full_reply")

            if calls:
                call = calls[0]
                name = call.function.name
                try:
                    args = _json.loads(call.function.arguments or "{}")
                except _json.JSONDecodeError:
                    args = {}
                # Models send "null" (not "{}") for no-argument tools, and json.loads
                # turns that into None, which then explodes inside the handler.
                if not isinstance(args, dict):
                    args = {}
                console.print(f"[dim]tool: {name}({args})[/dim]")
                try:
                    out = _executor.execute(name, args)
                except ConfirmationRequired as c:
                    last_route["tier"] = router.tier_of(choice.provider)
                    last_route["target_s"] = float(
                        router.models.get("latency_targets_s", {}).get(last_route["tier"], 2.0))
                    console.print(f"[yellow]awaiting confirmation[/yellow]")
                    return c.prompt
                if not out.ok:
                    said = f"I couldn't do that. {out.error}"
                elif name in LOCAL_ONLY_RESULTS:
                    said = _speak_result(name, args, out.result)   # never leaves the machine
                else:
                    # Compose a spoken answer from the tool result. Fast tier: turning a
                    # result into one sentence needs speed, not a 550B model.
                    from nimbus import Task
                    said = router.ask(
                        f"The user asked: {text}\nTool {name} returned: {out.result}\n"
                        f"Answer them in one or two natural spoken sentences using that result.",
                        system=SYSTEM_PROMPT, task=Task.CHAT, max_tokens=150,
                    ).text
            answer_text = said

    except NoProviderAvailable as e:
        console.print(f"[red]No brain available: {e}[/red]")
        return None

    class _A:  # keep the reporting below unchanged
        text = answer_text
        first_token_ms = timings.get("llm_first_token") or 0.0
        attempts: list = []

    answer = _A()
    answer.choice = choice

    timings["llm_first_token"] = answer.first_token_ms
    last_route["tier"] = router.tier_of(answer.choice.provider)
    last_route["target_s"] = float(
        router.models.get("latency_targets_s", {}).get(last_route["tier"], 2.0)
    )
    # Show the routing decision - the whole point of the router is that this
    # line changes with the question, not with the config.
    console.print(
        f"[dim]routed {task.value} -> {answer.choice.provider}/{answer.choice.model}[/dim]"
    )
    if len(answer.attempts) > 1:
        console.print(f"[yellow]failover: {' | '.join(answer.attempts)}[/yellow]")
    console.print(f"[bold]Nimbus:[/bold] {answer.text}")
    return answer.text or None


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


def _load_voice(name: str) -> tuple:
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
        from nimbus import voice_fx

        _, preset, base = name.split(":", 2)
        base_render, sr = _load_voice(base)

        def render(s: str) -> np.ndarray:
            return voice_fx.apply(base_render(s), sr, preset)

        _tts_cache[name] = (render, sr)
        return _tts_cache[name]

    # clone:<name> — a voice cloned from a reference YOU placed. Composes under DSP as
    # fx:sovereign:clone:<name>. Raises with an actionable message if the backend is
    # not set up, rather than failing silent mid-sentence.
    if name.startswith("clone:"):
        from nimbus import voice_clone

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
        with stage("tts_model_load (excluded from budget)"):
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
    with stage("tts_model_load (excluded from budget)"):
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


def _split_first_clause(sentences: list[str]) -> list[str]:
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


def speak(text: str) -> None:
    name = os.environ.get("SMOKE_TTS_VOICE", "kokoro:bm_george")
    try:
        render, sr = _load_voice(name)
    except Exception as e:  # noqa: BLE001
        # Never go mute. A voice that fails to load should cost naturalness, not speech.
        console.print(f"[yellow]{name} unavailable ({type(e).__name__}) — "
                      f"falling back to Piper[/yellow]")
        try:
            render, sr = _load_voice("en_US-lessac-medium")
        except Exception:  # noqa: BLE001
            console.print("[yellow]TTS skipped: run `nimbus setup` to download a voice[/yellow]")
            return

    # Sentence-level streaming: synthesize the FIRST sentence, start playing it, then
    # synthesize the rest while it plays. Time-to-first-audio must not grow with the
    # length of the answer - synthesizing the whole reply first made a fuller answer
    # cost 1,872ms before a single sample was heard. This is the M1 requirement,
    # previewed here so the measurement reflects what M1 will feel like.
    text = for_speech(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    # Speak the first CLAUSE, not the first sentence. Measured on Kokoro, synthesis
    # is roughly linear in characters (~19ms each on top of ~250ms fixed), so a long
    # opening sentence is paid for in silence before a single sample is heard:
    #     34 chars -> 809ms      73 chars -> 1,600ms      145 chars -> 2,804ms
    # Cutting the first sentence at its first clause boundary halves that, and the
    # rest is synthesized while the clause plays.
    sentences = _split_first_clause(sentences)

    with stage("tts_first_sentence"):
        first = render(sentences[0])
    t_all = time.perf_counter()
    sd.play(first, sr)
    for s in sentences[1:]:
        chunk = render(s)  # synthesized while the previous sentence is still playing
        sd.wait()
        sd.play(chunk, sr)
    sd.wait()
    timings["tts_all_sentences"] = (time.perf_counter() - t_all) * 1000
    if len(sentences) > 1:
        console.print(f"[dim]streamed {len(sentences)} sentences[/dim]")


_router = None
_executor = None


def get_router():
    """The router owns provider clients, task classification and failover.

    smoke_test used to hold one hardcoded Groq client. Now the same voice loop
    reaches whichever brain the utterance deserves - "remind me at 6" to a proven
    tool-caller, "compare these GPUs" to a 550B model - without this script
    knowing anything about providers.
    """
    global _router
    if _router is None:
        try:
            from nimbus import Router

            _router = Router()
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]router unavailable ({type(e).__name__}: {e})[/red]")
            return None
    return _router


def warm_connection() -> None:
    """Pay the DNS + TLS + HTTP/2 setup cost before the user speaks.

    Measured: turn 1 of a session costs ~1.7-2.1s extra to first token,
    reproducibly, while every later turn is 160-290ms. Without this the very
    first thing a user ever says to Nimbus is also the slowest.

    Warms the FAST tier only: it serves chat and command, which is most traffic,
    and warming every provider would spend scarce deep-tier requests on "hi".
    """
    router = get_router()
    if router is None:
        return
    for provider in router.models.get("tiers", {}).get("fast", []):
        if not router.available(provider):
            continue
        try:
            t = time.perf_counter()
            router._client(provider).chat.completions.create(
                model=router.caps["providers"][provider]["pinned_model"],
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
            console.print(
                f"[dim]{provider} connection warmed "
                f"({(time.perf_counter()-t)*1000:,.0f}ms, off the clock)[/dim]"
            )
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]Warm-up failed for {provider} ({type(e).__name__}) — "
                          f"first turn will be slow[/yellow]")


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file", metavar="WAV", default=None,
                    help=f"re-run on a saved take instead of the mic (default {LAST_TAKE.name})")
    ap.add_argument("--replay", action="store_true", help=f"shorthand for --from-file {LAST_TAKE.name}")
    args = ap.parse_args()

    # override=True: .env wins over any stale OS-level key (see bench_pipeline.py)
    load_dotenv(ROOT / ".env", override=True)

    src = args.from_file or (str(LAST_TAKE) if args.replay else None)
    if src:
        p = Path(src)
        if not p.exists():
            console.print(f"[red]No such recording: {p}[/red]")
            return
        console.print(f"[dim]Replaying {p.name} (no mic, latency not comparable)[/dim]")
        audio = load_wav(p)
        warm_connection()  # replay must warm too, or it reports a false OVER
    else:
        warm_connection()
        audio = record_utterance()

    text = transcribe(audio)
    reply = ask_llm(text) if text else None
    if reply:
        speak(reply)

    table = Table(title="Smoke test timings (ms)")
    table.add_column("Stage")
    table.add_column("ms", justify="right")
    for k, v in timings.items():
        table.add_row(k, "-" if v is None else f"{v:,.0f}")
    console.print(table)

    # THE number: end-of-speech -> first audio. With sentence-level streaming this is
    # stt + llm-first-token + first-sentence synth, and it must NOT grow with the
    # length of the answer.
    st = timings.get("stt_transcribe")
    ft = timings.get("llm_first_token")
    ts = timings.get("tts_first_sentence")
    if st is not None and ft is not None and ts is not None:
        total = (st + ft + ts) / 1000
        # Judged against the tier that actually served it. A 550B reasoning answer
        # is allowed 2.5s; holding it to the chat budget would fail a system doing
        # exactly what it was designed to do.
        tier = last_route["tier"]
        target = float(last_route["target_s"])
        verdict = "PASS" if total <= target else "OVER"
        colour = "green" if total <= target else "red"
        console.print(
            f"\n[bold {colour}]End-of-speech -> first audio: {total:.2f}s  "
            f"[{verdict} vs {target:.1f}s {tier}-tier gate][/bold {colour}]"
        )
        console.print(
            f"[dim]  stt {st:,.0f} + first-token {ft:,.0f} + first-sentence tts {ts:,.0f} ms[/dim]"
        )
        full = timings.get("llm_full_reply")
        allt = timings.get("tts_all_sentences")
        if full is not None and allt is not None:
            console.print(
                f"[dim]  (whole reply: llm {full:,.0f} ms, all speech rendered+played {allt:,.0f} ms — "
                f"these grow with answer length; the number above must not)[/dim]"
            )
    else:
        console.print("\n[yellow]Total not computable: one or more stages skipped (see above).[/yellow]")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
