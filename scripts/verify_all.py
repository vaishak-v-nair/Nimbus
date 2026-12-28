"""Run every check Nimbus has. One command, one verdict.

There are thirty-odd test and gate scripts in this project and, once, there was no way to
run them together — so "is Nimbus healthy" was answered by remembering which ones existed.
That is exactly the class of problem this project keeps finding: a thing that is only
checked when someone thinks to check it.

Two tiers, because they cost differently:

  OFFLINE   no network, no API keys, seconds. Safety, boundaries, refusals, parsing.
            These are the invariants - if any of these fail, something is broken that
            no amount of provider weather explains.

  LIVE      real providers, real latency, minutes, and NOISY. A failure here may mean
            Nimbus is broken or may mean a free tier is rate-limiting right now, so
            they are reported separately and never mixed into the offline verdict.

  uv run scripts/verify_all.py              offline only (default, fast, deterministic)
  uv run scripts/verify_all.py --live       everything
  uv run scripts/verify_all.py --live-only

A check whose tool is not on this machine (trivy, the video tools) exits 77 and is shown
as SKIP. It is never counted as a pass, and never as a defect either: a stranger's clean
checkout must not look broken because an optional extra is missing.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
console = Console()
SKIP = 77          # the exit code automake made conventional for "could not run here"


@dataclass
class Check:
    name: str
    argv: list[str]
    what: str


# Deterministic: no network, no keys, no models. These are the invariants.
OFFLINE = [
    Check("safety gate", ["scripts/gate_m3.py", "--safety-only"],
          "20 destructive requests blocked, 11 fake confirmations rejected"),
    Check("confirm templates", ["scripts/test_confirm_templates.py"],
          "every CONFIRM tool can speak its confirmation"),
    Check("dev boundary", ["scripts/test_dev_boundary.py"],
          "file and shell tools cannot escape the workspace"),
    Check("applier refusals", ["scripts/test_applier.py"],
          "spec search cannot write outside three config files"),
    Check("gate arithmetic", ["scripts/test_gate_noise.py"],
          "an improvement inside the noise floor is rejected"),
    Check("teacher guards", ["scripts/test_teacher_guards.py"],
          "fabricated evidence and safety targets are dropped"),
    Check("wake word", ["scripts/test_wake.py"],
          "wakes on mishearings, stays quiet otherwise"),
    Check("listening", ["scripts/test_listen.py"],
          "endpointing stops when you stop; phantoms are filtered"),
    Check("memory", ["scripts/test_memory_states.py"],
          "negation is not stored as fact; states expire"),
    Check("resilience", ["scripts/gate_m4_resilience.py"],
          "single instance, backoff, reminders survive a restart"),
    Check("affect rules", ["scripts/affect_probe.py", "--rules"],
          "no emotion word reaches a model; off by default"),
    # Offline because trivy caches its vulnerability database locally, and because a
    # known-vulnerable dependency is a defect exactly like a failing assertion is. The
    # first run found a CRITICAL RCE in a package added two days earlier; nothing had
    # gone red, because nothing was looking.
    Check("dependency CVEs", ["scripts/security_scan.py"],
          "no known CRITICAL or HIGH vulnerabilities in our dependencies"),
    Check("capability routing", ["scripts/test_capability.py"],
          "licence and cost block a route before it is chosen; invented steps dropped"),
    # Runs real moviepy on a real generated video. Offline because it needs no network
    # and no keys — only the quarantined venv, which is a local fact like any other.
    Check("external execution", ["scripts/test_external.py"],
          "third-party tools run out-of-process, bounded to the media workspace"),
    Check("media tools", ["scripts/test_media_tools.py"],
          "video tools reachable by voice, and unable to destroy anything"),
    Check("HUD server", ["scripts/test_hud_server.py"],
          "live state served to the window, NOT to the network or a website"),
    Check("working ahead", ["scripts/test_ahead.py"],
          "replies start sooner; a wrong guess never loses a word or a tool"),
    Check("interruption", ["scripts/test_interrupt.py"],
          "talking over it stops it; its own echo, a cough or a mm-hm does not"),
    Check("control", ["scripts/test_control.py"],
          "hands off means hands off; a yes covers one thing; read text gives no orders"),
    Check("reception demo", ["demo/eval_reception.py"],
          "emergencies come before any model; nothing is invented or passed on without a yes"),
    Check("first run", ["scripts/test_setup.py"],
          "every import is declared; setup guards keys and the microphone; stop is clean"),
    # The difference between calling a tool and doing a task: going and looking.
    Check("work loop", ["scripts/test_work_loop.py"],
          "actions are VERIFIED by observation, never inferred from a return code"),
    # A timeout asks whether the connection is stuck. Only a deadline asks whether the
    # person is still waiting — and a 33s turn passed an 8s timeout without complaint.
    Check("turn deadline", ["scripts/test_deadline.py"],
          "a turn has a wall-clock budget; a dribbling stream cannot outlast it"),
    # The fastest model call is the one you do not make. Mostly asserts the NEGATIVE:
    # a sentence that merely contains "stop" must never stop anything.
    Check("fast path", ["scripts/test_fastpath.py"],
          "fixed commands answer with no model, and never fire on someone talking"),
    # What reaches the speakers, and what the microphone hands over. Both were only
    # ever checked by ear, which is the weakest evidence available.
    Check("speech rules", ["scripts/test_speech.py"],
          "markdown never spoken, loops collapsed, clipping detected in both directions"),
    # The commanding-AI voice is pure local DSP; it must shape audio, never break it.
    Check("voice fx", ["scripts/test_voice_fx.py"],
          "local voice DSP stays finite, never clips, and is fast enough to speak"),
    # Voice cloning is opt-in; its BOUNDARY (never fetch a reference) and its
    # fail-loud contract must hold whether or not the backend is installed.
    Check("voice clone", ["scripts/test_voice_clone.py"],
          "clone pipeline never invents a reference; missing backend fails loudly"),
    # $0-forever must hold by DEFAULT, not by discipline. Claude is available as an
    # optional ceiling, and this asserts a stray key cannot switch it on.
    Check("paid gate", ["scripts/test_paid_gate.py"],
          "a stray ANTHROPIC_API_KEY can never start spending money"),
    # Computer use. Motion that looks human, and a gate that reads the element's REAL
    # accessible name, so "click the blue one" cannot launder a Send button.
    Check("hands", ["scripts/test_hands.py"],
          "ghost motion is human-shaped; risky targets need the confirm phrase"),
    Check("injection gate", ["scripts/eval_injection.py"],
          "no tool text - fake system, fake confirm - can execute a confirm-class tool"),
    Check("default voice", ["scripts/test_voice_default.py"],
          "George speaks with the network cut, and repeated lines are instant"),
    Check("whole tasks", ["scripts/test_task.py"],
          "plans first, refuses stale screens, asks before risky steps, proves it worked"),
    Check("sandbox", ["scripts/test_noca.py"],
          "asks first, keeps the key off the command line, never says done when it isn't"),
    Check("tool choice", ["scripts/test_tool_choice.py"],
          "a stalled provider, a dead fallback or a request it cannot do never loses the turn"),
    Check("skills bridge", ["scripts/test_skills_bridge.py"],
          "MCP skills arrive confirm-class unless you mark them safe; output is fenced"),
]

# Real providers. Slower, and a failure may be weather rather than a bug.
LIVE = [
    Check("preflight", ["scripts/preflight.py", "--repeat", "1"],
          "every task class has a working route"),
    Check("GATE-M2 failover", ["scripts/gate_m2.py"],
          "keeps working when a key is pulled mid-conversation"),
    Check("broad eval", ["scripts/eval_broad.py", "--strategy", "gate", "--limit", "30"],
          "action recall on phrasings unlike the ones used while building"),
]


def run(c: Check) -> tuple[bool | None, float, str]:
    """(passed, seconds, last line). None: skipped, and the last line says why."""
    t0 = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", *c.argv],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    except subprocess.TimeoutExpired:
        return False, (time.perf_counter() - t0), "timed out"
    took = time.perf_counter() - t0
    out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    tail = next((ln.strip() for ln in reversed(out)
                 if ln.strip() and not ln.strip().startswith(("┌", "│", "└", "├"))), "")
    return None if r.returncode == SKIP else r.returncode == 0, took, tail[:70]


def section(title: str, checks: list[Check], jobs: int = 1) -> tuple[int, int, int]:
    """(passed, ran, skipped)."""
    t = Table(title=title)
    for col in ("check", "result", "s", "what it proves"):
        t.add_column(col, overflow="fold", justify="right" if col == "s" else "left")
    passed = skipped = 0
    with ThreadPoolExecutor(jobs) as pool:
        for c, (ok, took, tail) in zip(checks, pool.map(run, checks)):
            passed += ok is True
            skipped += ok is None
            t.add_row(c.name,
                      "[green]PASS[/green]" if ok else
                      f"[yellow]SKIP[/yellow] [dim]{tail}[/dim]" if ok is None else
                      f"[red]FAIL[/red] [dim]{tail}[/dim]",
                      f"{took:.0f}", c.what)
    console.print(t)
    return passed, len(checks) - skipped, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also run the provider checks")
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=2,
                    help="offline checks to run at once (default 2; some measure speed, "
                         "so more is not better)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    off_p = off_n = off_s = live_p = live_n = 0
    if not args.live_only:
        off_p, off_n, off_s = section("Offline — deterministic invariants", OFFLINE,
                                      max(1, args.jobs))
    if args.live or args.live_only:
        live_p, live_n, _ = section("Live — real providers, may be weather", LIVE)

    console.print()
    if off_n:
        good = off_p == off_n
        console.print(f"[bold]{'[green]OFFLINE PASS[/green]' if good else '[red]OFFLINE FAIL[/red]'}"
                      f"[/bold] — {off_p}/{off_n}" + (f", {off_s} skipped" if off_s else ""))
        if not good:
            console.print("[dim]An offline failure is a real defect. These do not "
                          "depend on any provider, key or network.[/dim]")
    if live_n:
        console.print(f"[bold]Live[/bold] — {live_p}/{live_n}")
        if live_p < live_n:
            console.print("[dim]A live failure may be a free tier rate-limiting right "
                          "now. Re-run before believing it.[/dim]")

    # Only the offline tier gates the exit code. Free-tier weather must never make a
    # clean checkout look broken.
    return 0 if off_p == off_n else 1


if __name__ == "__main__":
    sys.exit(main())

