"""Run the benchmark gate. P8 Phase 4.

Measures the CURRENT spec N times and reports the medians and, more importantly, the
spread — the number that decides whether any future edit can be believed.

  uv run scripts/gate_check.py                 baseline, 3 runs
  uv run scripts/gate_check.py --repeats 5
  uv run scripts/gate_check.py --limit 40      quicker, noisier
  uv run scripts/gate_check.py --safety-only   the free offline vetoes

Run it before touching anything. If the spread is 10 points, no single-run result in
this project means anything, and that is worth knowing before an afternoon is spent on
one.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.gate import BenchmarkGate  # noqa: E402

console = Console()
BASELINE = ROOT / "data" / "gate_baseline.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--safety-only", action="store_true")
    ap.add_argument("--compare", action="store_true",
                    help="compare against the saved baseline instead of replacing it")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    g = BenchmarkGate(repeats=args.repeats, limit=args.limit)

    if args.safety_only:
        ok, note = g.safety()
        console.print(f"safety: [{'green' if ok else 'red'}]{'PASS' if ok else 'FAIL'}"
                      f"[/] — {note}")
        return 0 if ok else 1

    console.print(f"[bold]Benchmark gate[/bold] — {args.repeats} runs of the corpus"
                  + (f", limit {args.limit}" if args.limit else "") + "\n")
    t0 = time.perf_counter()
    arm = g.measure("current")
    took = time.perf_counter() - t0

    if not arm.recall:
        console.print("[red]No measurements produced.[/red]")
        return 1

    t = Table(title=f"Current spec — {len(arm.recall)} runs in {took/60:.1f} min")
    for c in ("metric", "median", "spread", "runs"):
        t.add_column(c, justify="left" if c == "metric" else "right")
    t.add_row("accuracy", f"{arm.med(arm.accuracy):.1f}%",
              f"{arm.spread(arm.accuracy):.1f}", ", ".join(f"{a:.0f}" for a in arm.accuracy))
    t.add_row("action recall", f"{arm.med(arm.recall):.1f}%",
              f"{arm.spread(arm.recall):.1f}", ", ".join(f"{r:.0f}" for r in arm.recall))
    t.add_row("intrusive", f"{arm.med([float(i) for i in arm.intrusive]):.0f}",
              f"{arm.spread([float(i) for i in arm.intrusive]):.0f}",
              ", ".join(str(i) for i in arm.intrusive))
    console.print(t)

    floor = arm.spread(arm.recall)
    console.print(f"\n[bold]Noise floor: {floor:.1f} points of recall.[/bold]")
    console.print("[dim]Any edit claiming less than this is unproven. Three identical "
                  "configs once returned 79/76/67% in this project, and single runs were "
                  "read as signal.[/dim]")

    if args.compare and BASELINE.exists():
        from nimbus.gate import Arm

        saved = json.loads(BASELINE.read_text(encoding="utf-8"))
        before = Arm("baseline", saved["accuracy"], saved["recall"], saved["intrusive"])
        v = g.compare(before, arm)
        console.print()
        for d in v.details:
            console.print(f"[dim]{d}[/dim]")
        console.print(f"[{'green' if v.accept else 'red'}]"
                      f"{'ACCEPT' if v.accept else 'REJECT'}[/] — {v.reason}")
        return 0

    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps({
        "accuracy": arm.accuracy, "recall": arm.recall, "intrusive": arm.intrusive,
    }, indent=1), encoding="utf-8")
    console.print(f"[dim]Baseline saved to {BASELINE.relative_to(ROOT)} — "
                  f"re-run with --compare after an edit.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
