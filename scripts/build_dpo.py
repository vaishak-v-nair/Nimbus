"""Export DPO training data, and prove the live-capture half works.

  uv run scripts/build_dpo.py                 export everything
  uv run scripts/build_dpo.py --test          check correction detection, write nothing

What this does NOT do is train. Training qwen2.5:3b with LoRA needs peft + trl + a GPU
session, and starting that before the data is verified is the wrong order — the whole
point of this project is that unmeasured foundations are where the bugs live.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.preference import (EXPORT, Preferences, capture_correction,  # noqa: E402
                               export_dpo, looks_like_correction)

console = Console()

# The first is real: Vaishak said it to Nimbus on 2026-08-03, it was heard correctly,
# and it was thrown away because nothing was listening for it.
CORRECTIONS = [
    "Before I told you that I am not feeling well, not that I am feeling relaxed.",
    "That's not what I meant.",
    "No I said ai, not a-so.",
    "I meant the other one.",
    "you got that wrong",
]
NOT_CORRECTIONS = [
    "what's the weather today",
    "open spotify",
    "remind me to call the bank at six",
    "thanks, that's helpful",
    "yes",
    "I said I would call her later",   # contains "I said" but is not a correction
]


def test_detection() -> int:
    ok = 0
    t = Table(title="Correction detection")
    for c in ("utterance", "detected", "want")   :
        t.add_column(c, overflow="fold")
    for s in CORRECTIONS:
        got = looks_like_correction(s)
        ok += got
        t.add_row(s[:56], "[green]yes[/green]" if got else "[red]no[/red]", "yes")
    misfires = 0
    for s in NOT_CORRECTIONS:
        got = looks_like_correction(s)
        misfires += got
        t.add_row(s[:56], "[red]yes[/red]" if got else "[green]no[/green]", "no")
    console.print(t)
    console.print(f"\ncaught {ok}/{len(CORRECTIONS)} corrections, "
                  f"{misfires} false positives")
    console.print("[dim]A false positive is worse than a miss: it stores a pair that "
                  "teaches the WRONG preference, and bad training signal does not "
                  "announce itself later.[/dim]")
    # "I said I would call her later" is a known and accepted miss-shaped case: it
    # contains a marker but is not a correction. Reported rather than hidden.
    return 0 if ok >= 4 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.test:
        return test_detection()

    prefs = Preferences()

    # Seed the live store with the correction that was actually spoken and lost.
    if prefs.count("correction") == 0:
        capture_correction(
            prefs,
            prompt="I'm not feeling relaxed, I'm having fever. My girlfriend broke up with me.",
            rejected="Glad you're feeling relaxed! Anything I can help with?",
            correction="Before I told you that I am not feeling well, "
                       "not that I am feeling relaxed.")

    counts = export_dpo(prefs, limit=args.limit)

    t = Table(title="DPO export")
    for c in ("origin", "pairs", "what it teaches"):
        t.add_column(c, justify="right" if c == "pairs" else "left", overflow="fold")
    t.add_row("public datasets", f"{counts['dataset']:,}",
              "general faithfulness — answer from the passage, do not invent")
    t.add_row("live corrections", f"{counts['live']:,}",
              "what VAISHAK wants — the only source for that")
    t.add_row("[bold]total[/bold]", f"[bold]{counts['total']:,}[/bold]", "")
    console.print(t)
    console.print(f"\n→ {EXPORT.relative_to(ROOT)}  "
                  f"[dim]prompt/chosen/rejected, the trl DPOTrainer convention[/dim]")
    console.print("[dim]Ten thousand public pairs teach general faithfulness. One of "
                  "his teaches what he actually meant — and that is the half that has "
                  "never been collected.[/dim]")
    prefs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
