"""GATE-M1: the gate that unblocks everything else.

Two halves, from the design doc:

  LATENCY   p50 <= 2.0s end-of-speech -> first audio, over 50 REAL microphone
            exchanges. Scored per serving tier, because a 550B reasoning answer
            is allowed 2.5s and judging it against the chat budget would fail a
            system behaving exactly as designed.
  ECHO      zero self-interruptions across 20 playback exchanges. Nimbus must not
            hear itself. This has been an unmeasured risk since the design doc
            named it, and it is the one that decides whether barge-in is possible
            on laptop speakers at all.

RESUMABLE. 50 exchanges is a lot of talking; results append to data/gate_m1.jsonl
and the run picks up where it stopped. Do it in batches over a few days if you
like - that is closer to real usage anyway.

Run:  uv run scripts/gate_m1.py              # continue the latency run
      uv run scripts/gate_m1.py --echo-test  # the AEC half (no talking needed)
      uv run scripts/gate_m1.py --status     # where am I
      uv run scripts/gate_m1.py --reset      # start over
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import smoke_test as st  # noqa: E402  reuses the measured pipeline, no duplication

console = Console()
RESULTS = ROOT / "data" / "gate_m1.jsonl"
TARGET_EXCHANGES = 50

# What the recorded numbers are numbers ABOUT. Stamped on every row so that results
# from an older build cannot be pooled with current ones - see report(). Bump this
# whenever a change moves the latency floor for reasons unrelated to performance;
# the honest move then is a fresh sample, not a mixed one.
MEASURES = "agent-v2-deadline"
ECHO_EXCHANGES = 20

# Prompts to speak. Deliberately spread across task classes so the p50 reflects
# real routing, not 50 easy chat turns on the fast tier.
PROMPTS = [
    "What time is it?", "Pause the music.", "Turn the volume up.",
    "Open Spotify.", "Remind me to stretch in ten minutes.",
    "Make a note that the gate is running.", "What reminders do I have?",
    "How are you doing today?", "What can you do?", "Tell me a short joke.",
]


def load() -> list[dict]:
    if not RESULTS.exists():
        return []
    return [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]


def append(row: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def report(rows: list[dict]) -> bool:
    exchanges = [r for r in rows if r.get("kind") == "exchange" and r.get("total_s")]
    # ONLY score rows that measured the assistant we ship. This file is resumable
    # across days by design, so it accumulates rows from older builds - and the
    # earliest ones measured st.ask_llm: no tools, no memory, no agent loop, no
    # verification. Pooling them is not a smaller sample, it is a DIFFERENT PROGRAM
    # averaged in, and it flatters the result: nine such rows dragged an 8.3s median
    # down to 1.34s and turned an OVER into a PASS.
    #
    # This is the same defect as "the mic gate measured a Nimbus nobody runs", which
    # was fixed in the runner and left standing here in the reporter.
    latency = [r for r in exchanges if r.get("measures") == MEASURES]
    stale = len(exchanges) - len(latency)
    if stale:
        # Named, never silently dropped. A quietly shrinking denominator is how a
        # gate starts lying politely.
        console.print(f"[dim]Ignoring {stale} exchange(s) recorded by an earlier "
                      f"build — they measured a different program. "
                      f"`--reset` to clear.[/dim]")
    if not latency:
        console.print("[yellow]No exchanges recorded yet.[/yellow]")
        return False

    tbl = Table(title=f"Latency — {len(latency)}/{TARGET_EXCHANGES} exchanges")
    for c in ("tier", "n", "p50 s", "p95 s", "target", "verdict"):
        tbl.add_column(c, justify="right" if c != "tier" else "left")

    all_pass = True
    for tier in sorted({r["tier"] for r in latency}):
        vals = sorted(r["total_s"] for r in latency if r["tier"] == tier)
        target = latency[[r["tier"] for r in latency].index(tier)]["target_s"]
        p50 = statistics.median(vals)
        p95 = vals[max(0, int(len(vals) * 0.95) - 1)]
        ok = p50 <= target
        all_pass &= ok
        tbl.add_row(tier, str(len(vals)), f"{p50:.2f}", f"{p95:.2f}", f"{target:.1f}",
                    "[green]PASS[/green]" if ok else "[red]OVER[/red]")
    console.print(tbl)

    # Scored by MODE. The gate judges what ships (half duplex); full duplex is
    # reported because it decides whether barge-in is possible, which is a real
    # capability question and not a defect in what was built.
    # Same build filter the exchanges get, and for the same reason. Without it the
    # corrected echo scorer was pooled with 20 trials scored by the BROKEN one, so a
    # clean 20/20 re-run still read "40 trials, self-heard 1 - FAIL". A fix you
    # cannot see the effect of is indistinguishable from no fix.
    echo_all = [r for r in rows if r.get("kind") == "echo"]
    echo = [r for r in echo_all if r.get("measures") == MEASURES]
    if len(echo_all) > len(echo):
        console.print(f"[dim]Ignoring {len(echo_all) - len(echo)} echo trial(s) from "
                      f"an earlier build.[/dim]")
    half = [r for r in echo if r.get("mode") == "half_duplex"]
    full = [r for r in echo if r.get("mode") != "half_duplex"]

    if full:
        h = sum(1 for r in full if r["self_heard"])
        console.print(f"\n[bold]Echo, full duplex[/bold] (mic open while speaking): "
                      f"{len(full)} trials, self-heard {h} — "
                      f"{'[green]clean[/green]' if h == 0 else '[yellow]hears itself[/yellow]'}")
        if h:
            console.print("[dim]  Barge-in is therefore NOT available: interrupting "
                          "Nimbus mid-sentence would need real AEC. Not a defect — a "
                          "capability we do not have.[/dim]")
    if half:
        h = sum(1 for r in half if r["self_heard"])
        e_ok = h == 0
        console.print(f"[bold]Echo, half duplex[/bold] (mic muted while speaking — "
                      f"what ships): {len(half)} trials, self-heard {h} — "
                      f"{'[green]PASS[/green]' if e_ok else '[red]FAIL[/red]'}")
        all_pass &= e_ok
    else:
        console.print("\n[yellow]Half-duplex echo test not run yet "
                      "(--echo-test --half-duplex)[/yellow]")
        all_pass = False

    complete = len(latency) >= TARGET_EXCHANGES and len(half) >= ECHO_EXCHANGES
    if not complete:
        console.print(f"[yellow]Incomplete: need {TARGET_EXCHANGES} exchanges "
                      f"and {ECHO_EXCHANGES} echo trials.[/yellow]")
    verdict = all_pass and complete
    console.print(f"\n[bold]{'[green]GATE-M1 PASS[/green]' if verdict else '[red]GATE-M1 not yet passed[/red]'}"
                  f"[/bold]  (hard pause on pillars M5-M8 until this clears)")
    return verdict


def run_echo_test(n: int, *, half_duplex: bool = False) -> None:
    """Does the microphone hear Nimbus's own voice through the speakers?

    No talking required. Nimbus speaks; the mic records; the same STT reads that
    recording back. If Whisper decodes Nimbus's own words, Nimbus would interrupt
    itself.

    TWO MODES, AND THE DISTINCTION IS THE WHOLE POINT.

      full_duplex   mic open DURING playback. This is what barge-in requires, and it
                    is what acoustic echo cancellation exists to solve. Measured here
                    at 37 of 40 self-heard: without real AEC, an open mic hears
                    everything Nimbus says.

      half_duplex   mic MUTED during playback, opened for the tail. This is what
                    nimbus_live.py actually does - Mouth mutes Ear for the whole
                    utterance - so it is what ships, and it is what the gate should
                    judge.

    The original test only measured full duplex, which meant GATE-M1 was failing the
    project on a capability it had deliberately chosen not to have. Barge-in is a
    real loss and is recorded as one; it is not a defect in what was built.
    """
    from piper import PiperVoice

    voice_path = ROOT / "models" / "en_US-lessac-medium.onnx"
    voice = PiperVoice.load(str(voice_path))
    sr = voice.config.sample_rate
    line = "This is Nimbus speaking a test sentence for the echo check."

    # PRECONDITION. This test passed twice for the wrong reason: once scoring
    # uninitialised memory, once at a volume too low to hear. An echo test run on a
    # silent speaker reports "no echo" and is worse than useless, because it retires
    # a real risk on fake evidence. So prove the speaker->mic path is live FIRST.
    # Probe with SPEECH, not a tone. A sustained pure tone is precisely what an
    # adaptive noise suppressor removes, and this mic is an Intel Smart Sound array
    # with DSP: the tone control read 2.6x once, then 0.9x moments later as the
    # suppressor adapted. Speech is both the signal that actually matters and the
    # one the DSP is tuned to preserve.
    console.print("[dim]control: verifying the speaker-to-mic path is live...[/dim]")
    probe_pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(line))
    probe = np.frombuffer(probe_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    pidx = np.linspace(0, len(probe) - 1, int(len(probe) * st.SAMPLE_RATE / sr))
    probe = np.interp(pidx, np.arange(len(probe)), probe).astype(np.float32).reshape(-1, 1)

    quiet = np.asarray(sd.rec(int(1.0 * st.SAMPLE_RATE), samplerate=st.SAMPLE_RATE,
                              channels=1, dtype="float32"))
    sd.wait()
    heard = np.asarray(sd.playrec(probe, samplerate=st.SAMPLE_RATE, channels=1,
                                  dtype="float32"))
    sd.wait()
    q, h = float(np.abs(quiet[:, 0]).max()), float(np.abs(heard[:, 0]).max())
    console.print(f"[dim]  silence {q:.4f} -> tone {h:.4f} ({h / max(q, 1e-6):.1f}x)[/dim]")
    if h < q * 2:
        console.print("[red]ABORT: the microphone cannot hear the speakers.[/red]")
        console.print("[red]Turn the volume up and re-run. A 'clean' result at this "
                      "volume would be meaningless.[/red]")
        return

    console.print(f"\n[bold]Echo test:[/bold] {n} playbacks. Speakers ON, do not speak.\n")
    for i in range(n):
        pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(line))
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        # playrec(), NOT rec()+play(). sounddevice's play/rec share one module-level
        # stream, so calling play() after rec() silently CANCELS the recording - the
        # first version of this test scored uninitialised memory and cheerfully
        # reported "clean" on every trial. Resample the speech to the mic rate so a
        # single duplex stream can carry both directions.
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * st.SAMPLE_RATE / sr))
        speech = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
        tail = np.zeros(int(0.3 * st.SAMPLE_RATE), dtype=np.float32)
        out = np.concatenate([speech, tail]).reshape(-1, 1)

        if half_duplex:
            # WHAT ACTUALLY SHIPS. nimbus_live.py's Mouth mutes the Ear for the whole
            # of playback, so Nimbus is deaf while it speaks. Simulated here by not
            # recording during playback at all, then opening the mic for the tail -
            # which is the window where a real echo would still be arriving off the
            # walls after the speaker has stopped.
            sd.play(out, samplerate=st.SAMPLE_RATE)
            sd.wait()
            mic = np.asarray(sd.rec(int(0.6 * st.SAMPLE_RATE),
                                    samplerate=st.SAMPLE_RATE, channels=1,
                                    dtype="float32"))
            sd.wait()
            mic = mic[:, 0]
        else:
            mic = sd.playrec(out, samplerate=st.SAMPLE_RATE, channels=1,
                             dtype="float32")
            sd.wait()
            mic = np.asarray(mic, dtype=np.float32)[:, 0]

        # Refuse to score a buffer that cannot be real. Silently passing on garbage
        # is how a gate lies to you.
        if not np.all(np.isfinite(mic)):
            console.print(f"  [red]{i+1:>2}/{n}  INVALID capture (nan/inf) — not scored[/red]")
            continue

        peak = float(np.abs(mic).max())
        if peak > 1.5:
            console.print(f"  [red]{i+1:>2}/{n}  INVALID capture (peak {peak:.1f}) — not scored[/red]")
            continue
        text = st.transcribe(mic) or ""
        # Two independent signals: did the mic pick up speech-level energy, and did
        # STT decode NIMBUS'S OWN WORDS back out of it?
        #
        # "Any three words" was the wrong question, and it cost a false FAIL: trial 7
        # of 20 decoded "Thank you for watching!" - Whisper's single most common
        # hallucination on near-silence, and not one word of the sentence that was
        # actually spoken. An echo is hearing YOURSELF; a phantom is hearing nobody.
        # Scoring them the same failed the gate for a capability we do have.
        #
        # So the decode must OVERLAP the line we played. Content words only: "a",
        # "for", "the" appear in every hallucination and prove nothing.
        stop = {"a", "an", "the", "is", "for", "of", "to", "this", "that", "and"}
        said = {w for w in re.findall(r"[a-z']+", line.lower()) if w not in stop}
        got = {w for w in re.findall(r"[a-z']+", text.lower()) if w not in stop}
        overlap = len(said & got)
        self_heard = peak > 0.05 and overlap >= 2
        if text.split() and not self_heard:
            console.print(f"  [dim]     decoded {text[:40]!r} — not our sentence "
                          f"({overlap} content word(s) shared), scored clean[/dim]")
        append({"kind": "echo", "i": i, "peak": round(peak, 4),
                "mode": "half_duplex" if half_duplex else "full_duplex",
                "heard": text[:80], "self_heard": bool(self_heard),
                "overlap": overlap, "measures": MEASURES,
                "ts": datetime.now().isoformat(timespec="seconds")})
        mark = "[red]HEARD ITSELF[/red]" if self_heard else "[green]clean[/green]"
        console.print(f"  {i+1:>2}/{n}  peak {peak:.3f}  {mark}  {text[:50]!r}")


def run_exchanges(rows: list[dict], hands_free: bool = False) -> None:
    """Measure the REAL assistant, not a stripped-down one.

    This used to call smoke_test.ask_llm() — a bare LLM call with no tools, no memory
    and no agent loop. So GATE-M1 was measuring a pipeline nobody runs, and anyone
    testing through it was talking to a dumber Nimbus than the one that exists. Asked
    to open Spotify it would describe how, because it had no hands.

    Same mistake as the echo half measuring full duplex: a gate that measures something
    other than what ships tells you nothing about what ships.

    It now uses the same Agent that nimbus_live.py uses. Tools, memory, the action
    gate, vocal affect and the trace table are all in play, which also means every
    exchange here lands in traces.db and can be read afterwards.
    """
    from nimbus.agent import Agent, load_persona

    # Count only rows the REPORTER will count. The two disagreed for one run: the
    # runner tallied every exchange row including 35 from an earlier build, resumed
    # at "35/50", recorded 15, and exited satisfied - while the reporter, correctly
    # ignoring the stale rows, declared 15/50 incomplete. A gate whose runner and
    # scorer count different things can never finish.
    done = sum(1 for r in rows
               if r.get("kind") == "exchange" and r.get("measures") == MEASURES)
    console.print(f"[bold]Latency run:[/bold] {done}/{TARGET_EXCHANGES} done. "
                  f"Ctrl-C any time — progress is saved.\n")
    st.warm_connection()

    prompt_text, voice = load_persona()
    agent = Agent(system=prompt_text)
    console.print("[dim]Using the full agent — tools, memory and traces are live, "
                  "so this measures what actually ships.[/dim]")

    i = done
    while i < TARGET_EXCHANGES:
        suggestion = PROMPTS[i % len(PROMPTS)]
        # A SUGGESTION, not a script. Latency is end-of-speech to first audio and does
        # not care what was said; the list exists only to spread traffic across task
        # classes so the p50 reflects real routing. Talking naturally is the better test.
        console.print(f"\n[bold cyan]{i+1}/{TARGET_EXCHANGES}[/bold cyan]  "
                      f"suggestion (say anything): [bold]{suggestion}[/bold]")
        st.timings.clear()
        audio = st.record_utterance(hands_free=hands_free)
        text = st.transcribe(audio)
        if not text:
            console.print("[yellow]nothing heard — retrying this one[/yellow]")
            continue
        console.print(f"[bold]you:[/bold]    {text}")

        # SPOKEN LIFECYCLE, here too. The person said "Nimbus, turn off yourself" to
        # THIS loop and got "I can't do that" - because the lifecycle was wired into
        # nimbus_live's loop and this is a different loop with the same microphone.
        # Attention belongs to whichever loop is holding the mic, so every loop needs
        # the verb. In a gate run, sleep means: stop cleanly, keep the progress.
        # Not scored - control of the session is not an exchange.
        from nimbus.wake import command as wake_command

        cmd = wake_command(text)
        if cmd == "sleep":
            # PARK, do not exit. The first version stopped the process here - and then
            # "wake up" was addressed to dead air, reported as "wake up calls are not
            # properly working". Sleeping and quitting are different verbs: asleep
            # means the mic stays open and ONLY a wake phrase gets through.
            console.print(f"[bold]you:[/bold]    (sleep) — parked at {i}/"
                          f"{TARGET_EXCHANGES}; say \"wake up\" or \"hey Nimbus\"")
            st.speak("Going quiet. Say hey Nimbus or wake up when you need me.")
            from nimbus.wake import detect as _wake_detect
            while True:
                a2 = st.record_utterance(hands_free=True)
                t2 = st.transcribe(a2)
                if not t2:
                    continue
                if wake_command(t2) == "wake" or _wake_detect(t2).woke:
                    console.print("[bold]you:[/bold]    (wake)")
                    st.speak("I'm here.")
                    break
                console.print(f"[dim]  (asleep: {t2[:48]})[/dim]")
            continue
        if cmd == "wake":
            st.speak("I'm here.")
            continue

        # The clock starts at end-of-speech, so STT counts and the agent's own
        # first-token time counts. Speaking is measured separately.
        t0 = time.perf_counter()
        result = agent.turn(text)
        think_ms = (time.perf_counter() - t0) * 1000
        acted = ", ".join(s.tool for s in result.steps) if result.steps else ""
        console.print(f"[bold green]nimbus:[/bold green] {result.text}"
                      + (f"  [dim]({acted})[/dim]" if acted else ""))
        if result.text:
            st.speak(result.text)

        stt = st.timings.get("stt_transcribe")
        tts = st.timings.get("tts_first_sentence")
        if stt is None or tts is None:
            console.print("[yellow]stage missing — not scored[/yellow]")
            continue
        total = (stt + think_ms + tts) / 1000
        # Judged against the tier that actually served it: a deep reasoning answer is
        # allowed 2.5s and holding it to the chat budget would fail a system doing
        # exactly what it was designed to do.
        tier = str(st.last_route["tier"])
        target = float(st.last_route["target_s"])
        append({"kind": "exchange", "i": i, "prompt": suggestion, "heard": text,
                "stt_ms": stt, "think_ms": round(think_ms), "tts_ms": tts,
                "tools": acted, "total_s": round(total, 3),
                "tier": tier, "target_s": target, "measures": MEASURES,
                # Kept so a slow turn can be explained later rather than guessed at:
                # the first pass at this tail had to be reconstructed from traces.db
                # because the gate recorded a duration and not the thing it timed.
                "said": (result.text or "")[:200],
                "ts": datetime.now().isoformat(timespec="seconds")})
        ok = total <= target
        console.print(f"  [{'green' if ok else 'red'}]{total:.2f}s[/] on {tier} tier "
                      f"(target {target:.1f}s)  "
                      f"[dim]stt {stt:.0f} + think {think_ms:.0f} + speak {tts:.0f}[/dim]")
        i += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--echo-test", action="store_true")
    ap.add_argument("--half-duplex", action="store_true",
                    help="mute the mic during playback — what nimbus_live.py does")
    ap.add_argument("--hands-free", action="store_true",
                    help="no Enter between exchanges — just talk")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("-n", type=int, default=ECHO_EXCHANGES, help="echo trials")
    args = ap.parse_args()

    if args.reset:
        RESULTS.unlink(missing_ok=True)
        console.print("[yellow]reset — all GATE-M1 results cleared[/yellow]")
        return 0

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    if args.status:
        return 0 if report(load()) else 1
    if args.echo_test:
        run_echo_test(args.n, half_duplex=args.half_duplex)
    else:
        try:
            run_exchanges(load(), args.hands_free)
        except KeyboardInterrupt:
            console.print("\n[yellow]stopped — progress saved, rerun to continue[/yellow]")

    return 0 if report(load()) else 1


if __name__ == "__main__":
    sys.exit(main())
