"""Nimbus, resident. The always-on assistant rather than a test script.

Everything intelligent already existed - routing, tools, memory, personality,
proactivity - but it lived in scripts you ran once. That is a demo, not an assistant.
JARVIS is not smarter than what we built; it is PRESENT. It listens without being
launched, answers without a key press, and is still there an hour later.

This is that: one process, running until you stop it.

  - listens continuously and decides for itself when you started and stopped talking
  - never listens while it is speaking, so it cannot interrupt itself
  - remembers across restarts, and opens by telling you where you left off
  - volunteers reminders when they come due
  - notices repeated actions and offers to learn them

Run:  uv run nimbus_live.py
      uv run nimbus_live.py --persona apprentice
      uv run nimbus_live.py --push-to-talk        (if the room is noisy)
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sounddevice as sd
from rich.console import Console

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

console = Console()

from nimbus.tasks import classify  # noqa: E402
from nimbus.traces import failover_depth  # noqa: E402
from nimbus.wake import command as wake_command  # noqa: E402
from nimbus.wake import detect as wake_detect  # noqa: E402

SR = 16_000
FRAME_MS = 30                      # webrtcvad accepts 10, 20 or 30ms frames
FRAME = SR * FRAME_MS // 1000
START_FRAMES = 3                   # ~90ms of speech before we believe you started
PAUSE_FRAMES = 7                   # ~210ms of quiet: start transcribing, just in case
SILENCE_FRAMES = 25                # ~750ms of quiet before we believe you stopped
MAX_UTTERANCE_S = 15
PREROLL_FRAMES = 10                # keep 300ms BEFORE detection, or the first word is lost


class Ear:
    """Continuous listening with voice activity detection.

    The preroll buffer matters more than it looks: VAD only fires once speech is already
    underway, so without keeping the frames from just before the trigger you clip the
    leading phoneme - which is exactly the "what's the" -> "watch the" failure measured
    earlier in this project.
    """

    def __init__(self, aggressiveness: int = 2) -> None:
        import webrtcvad

        self.vad = webrtcvad.Vad(aggressiveness)
        self.q: queue.Queue[bytes] = queue.Queue()
        self.muted = threading.Event()
        # Called while listening: speech began, a pause (with the audio so far), and
        # speech again after a pause. They must return at once.
        self.on_start = self.on_resume = lambda: None
        self.on_pause = lambda audio: None
        self.pause_frames = PAUSE_FRAMES
        self.stream = sd.RawInputStream(
            samplerate=SR, blocksize=FRAME, dtype="int16", channels=1,
            callback=self._cb,
        )

    def _cb(self, indata, frames, t, status) -> None:  # noqa: ANN001
        if not self.muted.is_set():
            self.q.put(bytes(indata))

    def start(self) -> None:
        self.stream.start()

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()

    def mute(self, on: bool) -> None:
        """Deaf while speaking. Half-duplex is a deliberate choice: measured AEC gives
        22-33 dB, enough below ~50% volume but not above it, and an assistant that
        interrupts itself is worse than one you cannot interrupt."""
        if on:
            self.muted.set()
            with self.q.mutex:
                self.q.queue.clear()
        else:
            self.muted.clear()

    def listen(self, interrupt=lambda: False) -> np.ndarray | None:
        """Block until a complete utterance has been spoken, then return it.

        Returns None early if `interrupt()` turns true while nobody is talking. Without
        that, anything finished in the background waited in silence until you happened
        to speak - which is exactly when you no longer needed telling.
        """
        preroll: list[bytes] = []
        voiced: list[bytes] = []
        speaking = False
        run_start = run_silence = 0
        t0 = time.time()

        while True:
            try:
                frame = self.q.get(timeout=0.5)
            except queue.Empty:
                if speaking:
                    break
                if interrupt():
                    return None
                continue

            is_speech = self.vad.is_speech(frame, SR)

            if not speaking:
                if run_start == 0 and interrupt():
                    return None
                preroll.append(frame)
                if len(preroll) > PREROLL_FRAMES:
                    preroll.pop(0)
                run_start = run_start + 1 if is_speech else 0
                if run_start >= START_FRAMES:
                    speaking = True
                    voiced = preroll[:] + [frame]
                    t0 = time.time()
                    self.on_start()
                    console.print("[bold cyan]  listening...[/bold cyan]", end="\r")
                continue

            voiced.append(frame)
            if is_speech and run_silence >= self.pause_frames:
                self.on_resume()
            run_silence = 0 if is_speech else run_silence + 1
            if run_silence == self.pause_frames:
                self.on_pause(self._audio(voiced))
            if run_silence >= SILENCE_FRAMES or (time.time() - t0) > MAX_UTTERANCE_S:
                break

        if not voiced:
            return None
        return self._audio(voiced)

    @staticmethod
    def _audio(frames: list[bytes]) -> np.ndarray:
        return np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0


class Ahead:
    """Transcribes during the silence instead of after it.

    Nimbus waits 750ms of quiet before believing you have finished. Hearing you takes
    about 500ms, and it used to start only then. Now it starts at the first short pause,
    and the result is used only if you said nothing more; if you go on, it is thrown away
    and everything is heard again whole. So this can cost a little work, never a word.

    One worker, always: two transcriptions at once would only slow each other down.
    """

    SLOW_S = 1.2        # an ear slower than this cannot afford to guess at every pause

    def __init__(self, ear: Ear, transcribe) -> None:  # noqa: ANN001
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="ear")
        self.ear, self._transcribe = ear, transcribe
        self.guess: Future | None = None
        ear.on_pause, ear.on_resume = self.pause, self.drop

    def _timed(self, audio: np.ndarray) -> str | None:
        t = time.perf_counter()
        try:
            return self._transcribe(audio)
        finally:
            slow = time.perf_counter() - t > self.SLOW_S
            self.ear.pause_frames = PAUSE_FRAMES * 2 if slow else PAUSE_FRAMES

    def pause(self, audio: np.ndarray) -> None:
        self.drop()
        self.guess = self.pool.submit(self._timed, audio)

    def drop(self) -> None:
        if self.guess:
            self.guess.cancel()         # does nothing if it is already running
        self.guess = None

    def hear(self, audio: np.ndarray) -> str | None:
        guess, self.guess = self.guess, None
        return (guess or self.pool.submit(self._timed, audio)).result()


def spoken_pieces(text: str) -> list[str]:
    """The pieces a reply is spoken in, the first one short so it starts soon."""
    import re

    import smoke_test as st

    text = st.for_speech(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    return st._split_first_clause(sentences)


class Mouth:
    """The voice, streamed sentence by sentence, with the mic deaf throughout.

    Loading is delegated to smoke_test._load_voice rather than duplicated here. This
    class used to construct PiperVoice directly, which meant switching the persona to
    a Kokoro voice would have had it look for "models/kokoro:af_heart.onnx" and fail —
    the same shape as the endpointing bug, where two copies of one job drifted apart
    and only one of them got fixed.
    """

    # Exactly the units say() renders: one entry per sentence.
    STOCK = ("Yes?", "I'm here.", "Going quiet.", "Say hey Nimbus when you need me.",
             "Goodbye.")

    def __init__(self, ear: Ear, voice: str = "kokoro:bm_george") -> None:
        import smoke_test as st

        self.render, self.sr = st._load_voice(voice)
        self.name = voice
        self.ear = ear

    def prepare(self, text: str) -> None:
        """Voice the opening of a reply that is still being written. say() then finds it
        ready; if the reply turns out different, nobody ever hears this."""
        def run() -> None:
            try:
                self.render(spoken_pieces(text)[0])
            except Exception:  # noqa: BLE001 - say() will meet the same error and report it
                pass

        threading.Thread(target=run, daemon=True, name="voice-ahead").start()

    def warm(self) -> None:
        """Render the stock phrases in the background, so "Yes?" is instant."""
        import threading

        def run() -> None:
            for s in self.STOCK:
                try:
                    self.render(s)
                except Exception:  # noqa: BLE001 - warming is never worth a crash
                    return

        threading.Thread(target=run, daemon=True, name="voice-warm").start()

    def say(self, text: str) -> None:
        sentences = spoken_pieces(text)
        self.ear.mute(True)
        try:
            # Synthesise the FIRST sentence, start it playing, then synthesise the rest
            # while it plays. Time-to-first-audio must not grow with the length of the
            # answer — which matters far more with Kokoro at ~1.5s a sentence than it
            # did with Piper at 160ms.
            first = self.render(sentences[0])
            sd.play(first, self.sr)
            for s in sentences[1:]:
                chunk = self.render(s)      # rendered while the previous one plays
                sd.wait()
                sd.play(chunk, self.sr)
            sd.wait()
        finally:
            time.sleep(0.25)          # let the room settle before trusting the mic again
            self.ear.mute(False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default=None)
    ap.add_argument("--push-to-talk", action="store_true",
                    help="press Enter before each turn instead of listening continuously")
    ap.add_argument("--aggressiveness", type=int, default=2,
                    help="VAD strictness 0-3; raise it in a noisy room")
    ap.add_argument("--always-on", action="store_true",
                    help="answer everything, no wake word (the old behaviour)")
    ap.add_argument("--follow-up-s", type=float, default=25.0,
                    help="seconds after a reply during which no wake word is needed")
    ap.add_argument("--hud", action="store_true",
                    help="serve live state on 127.0.0.1 for the HUD window")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    # ONE Nimbus per machine. Started from the tray and again from a terminal, two
    # processes fight over the microphone and write to the same SQLite files; on
    # Windows the loser usually just goes deaf, silently.
    from nimbus.lifecycle import StopRequest
    from nimbus.resilience import (ALREADY_RUNNING, AlreadyRunning, SingleInstance,
                                   due_reminders_on_boot)

    lock = SingleInstance()
    try:
        lock.acquire()
    except AlreadyRunning as e:
        console.print(f"[yellow]{e}[/yellow]")
        return ALREADY_RUNNING

    from nimbus.private import protect
    if left := protect():
        console.print(f"[yellow]Other accounts on this PC may be able to read: "
                      f"{', '.join(left)}[/yellow]")

    from nimbus.resilience import ahead_of_background_work
    ahead_of_background_work()

    import smoke_test as st
    st.QUIET = True          # silence per-utterance STT logging
    from nimbus import Agent
    from nimbus.agent import load_persona

    console.print("[dim]waking up...[/dim]")
    prompt, voice = load_persona(args.persona)
    # External MCP skills from config/skills.yaml - confirm-class unless marked safe.
    from nimbus import skills_bridge
    skills = skills_bridge.load()
    if skills:
        console.print(f"[dim]skills: {len(skills)} bridged tools[/dim]")
    agent = Agent(system=prompt)

    # Background work: the difference between a command line and an assistant. Runs on
    # its own clock, queues what should be said, and the voice loop plays it between
    # turns so it can never talk over the person.
    from nimbus import noca
    from nimbus.background import Announcement, Scheduler
    from nimbus.hands.task import DesktopRunner
    from nimbus.tools import autonomy, hands
    scheduler = Scheduler(agent.executor)
    autonomy.attach(scheduler)
    scheduler.start()
    hands.attach_tasks(DesktopRunner(
        agent.router, agent.executor,
        announce=lambda t: scheduler.out.put(Announcement(t, 0, "task"))))
    if noca.register():
        noca.attach(noca.Sandbox(
            announce=lambda t: scheduler.out.put(Announcement(t, 0, "sandbox"))))
        console.print("[dim]sandbox: NOCA is installed[/dim]")

    ear = Ear(args.aggressiveness)
    mouth = Mouth(ear, voice)
    st.transcribe(np.zeros(SR, dtype=np.float32))     # load STT before the first word
    ahead = Ahead(ear, st.transcribe)
    ear.on_start = agent.router.touch          # connect while they are still talking
    agent.on_opening = mouth.prepare
    ear.start()

    console.print(f"\n[bold]Nimbus[/bold] is listening. "
                  f"[dim]persona={args.persona or 'default'} · Ctrl-C to stop[/dim]\n")

    # The HUD reads this over localhost rather than sharing the process, so the window
    # can crash without taking the assistant down and the assistant can run headless.
    from nimbus.hud_server import hud

    if args.hud:
        port = hud.start()
        console.print(f"[dim]HUD serving on 127.0.0.1:{port}[/dim]")

    hello = agent.greeting() or "I'm here."

    # Reminders that came due while Nimbus was not running. Late is not the same as
    # missed: a reminder silently dropped because the process restarted at 5:59 is
    # worse than never accepting it, because the person stopped keeping it in their
    # own head on the strength of a promise.
    missed = due_reminders_on_boot()
    if missed:
        ago = lambda w: max(1, int((time.time() - w) // 60))  # noqa: E731
        overdue = "; ".join(f"{t}, {ago(w)} minutes ago" for _i, t, w in missed[:3])
        hello = f"{hello} While I was away: {overdue}."

    console.print(f"[bold green]nimbus:[/bold green] {hello}")
    mouth.say(hello)
    mouth.warm()
    # The greeting counts as having just spoken, so the first reply needs no wake word.
    last_spoke_at = time.time()
    # Spoken lifecycle: "go to sleep" parks it, "wake up" / "hey Nimbus" revives it.
    # Distinct from the follow-up window - sleep is chosen, not timed out.
    asleep = False
    stop = StopRequest()             # `nimbus stop`, which has no Ctrl-C to press
    if not args.always_on:
        console.print(f"[dim]Say \"Hey Nimbus\" to get its attention, \"go to sleep\" "
                      f"to park it. It stays awake for {args.follow_up_s:.0f}s "
                      f"after replying.[/dim]")

    try:
        while True:
            if stop:
                raise KeyboardInterrupt
            if args.push_to_talk:
                ear.mute(True)
                console.input("[dim]press Enter to speak...[/dim]")
                ear.mute(False)

            # Speak anything the background worker finished while you were quiet.
            for ann in scheduler.drain():
                console.print(f"[bold green]nimbus:[/bold green] {ann.text}  [dim](background)[/dim]")
                mouth.say(ann.text)
                # It just spoke to you, so your answer needs no "hey Nimbus" - above
                # all the word "confirm", which a waiting task is listening for.
                last_spoke_at = time.time()

            hud.set(status="idle", awake=(time.time() - last_spoke_at) < args.follow_up_s)
            audio = ear.listen(interrupt=lambda: not scheduler.out.empty() or bool(stop))
            if audio is None or len(audio) < SR // 3:
                continue

            hud.set(status="listening")
            t0 = time.perf_counter()
            heard = ahead.hear(audio)
            if not heard:
                continue

            # SPOKEN LIFECYCLE, before anything else - including the wake logic and
            # the always-on flag. "Go to sleep" is an instruction about attention
            # itself, and it must work by CODE, on the day everything else is broken.
            # Asked live, the model answered "I can't do that" - true, and absurd:
            # the process holding the microphone had no verb for its own attention.
            cmd = wake_command(heard)
            if cmd == "sleep":
                if not asleep:
                    asleep = True
                    last_spoke_at = 0.0
                    console.print("[bold]you:[/bold]    (sleep)")
                    hud.set(status="idle", awake=False)
                    mouth.say("Going quiet. Say hey Nimbus when you need me.")
                continue
            if cmd == "wake":
                asleep = False
                console.print("[bold]you:[/bold]    (wake)")
                mouth.say("I'm here.")
                last_spoke_at = time.time()
                continue
            if asleep:
                w = wake_detect(heard)
                if not w.woke:
                    console.print(f"[dim]  (asleep: {heard[:48]})[/dim]")
                    continue
                asleep = False
                heard = w.remainder
                if not heard:
                    mouth.say("Yes?")
                    last_spoke_at = time.time()
                    continue

            # THE WAKE WORD. Until now Nimbus answered every sentence spoken near it,
            # which is not an assistant, it is an eavesdropper - and the product is
            # named for a phrase that did nothing.
            #
            # Once awake it STAYS awake for a while, because "Hey Nimbus" before every
            # sentence is not how anyone talks. The follow-up window is the difference
            # between addressing someone and operating a device.
            if not args.always_on:
                awake = (time.time() - last_spoke_at) < args.follow_up_s
                w = wake_detect(heard)
                if w.woke:
                    heard = w.remainder
                    if not heard:
                        # Name alone: acknowledge and listen, do not route it anywhere.
                        console.print("[bold]you:[/bold]    (wake)")
                        mouth.say("Yes?")
                        last_spoke_at = time.time()
                        continue
                elif not awake:
                    console.print(f"[dim]  (not addressed: {heard[:48]})[/dim]")
                    continue

            if len(heard.split()) < 2 and heard.lower() not in ("yes", "no", "stop",
                                                               "confirm", "cancel"):
                continue
            console.print(f"[bold]you:[/bold]    {heard}")

            # What this thought will draw on, so the window's thought-lightning strikes
            # the memories and notes actually feeding the answer rather than a random
            # storm. A cheap FTS recall preview — the agent recalls the same rows a
            # moment later — and it degrades to the UI's token-match fallback if empty.
            consulting: dict = {}
            try:
                if agent.memory:
                    consulting["memory"] = [m.id for m in agent.memory.recall(heard, limit=4)]
            except Exception:  # noqa: BLE001
                pass
            hud.set(status="thinking", heard=heard, said="", tools=[],
                    latency_ms=0.0, awake=True, consulting=consulting)
            result = agent.turn(heard)
            last_spoke_at = time.time()
            hud.set(status="speaking", said=result.text or "",
                    tools=[s.tool for s in result.steps],
                    latency_ms=result.first_token_ms,
                    provider=result.choice.provider if result.choice else "",
                    model=result.choice.model if result.choice else "",
                    failover_depth=(failover_depth(agent.router.models,
                                                   classify(heard).value,
                                                   result.choice.provider,
                                                   result.choice.model)
                                    if result.choice else None))
            took = time.perf_counter() - t0
            console.print(f"[bold green]nimbus:[/bold green] {result.text}"
                          f"   [dim]{took:.2f}s"
                          + (f" · {', '.join(s.tool for s in result.steps)}" if result.steps else "")
                          + "[/dim]")
            mouth.say(result.text)

    except KeyboardInterrupt:
        console.print("\n[dim]saving...[/dim]")
        agent.close()
        mouth.say("Goodbye.")
    finally:
        scheduler.stop()
        ear.stop()
        lock.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
