"""Ask the teacher what is actually wrong with Nimbus right now. P8 Phase 2.

Reads the trace table, sends the AGGREGATES to a free deep-tier model, and prints
2-5 failure clusters with verified evidence and a proposed edit per cluster.

Nothing is applied. The teacher proposes; Phase 3 applies, behind a benchmark gate.
Risk tiers are assigned by which file an edit targets, in code, not by the model.

  uv run scripts/diagnose.py                 hosted teacher, aggregates only
  uv run scripts/diagnose.py --local         local model, may also read utterances
  uv run scripts/diagnose.py --days 1
  uv run scripts/diagnose.py --show-pack     print the evidence, send nothing

--local exists because `utterance` is Class L. A hosted teacher never sees the user's
words; only a model running on this machine may. That costs some power on linguistic
problems and none at all on the infrastructure problems we actually have.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.teacher import Teacher  # noqa: E402

console = Console()

TIER_STYLE = {"auto": "green", "review": "yellow", "manual": "red"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--local", action="store_true",
                    help="run on the local model; only then may it read utterances")
    ap.add_argument("--show-pack", action="store_true",
                    help="print the evidence pack and exit without calling a model")
    ap.add_argument("--raw", action="store_true", help="also print the model's raw reply")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    t = Teacher()

    if args.show_pack:
        console.print_json(json.dumps(t.evidence_pack(args.days,
                                                      include_utterances=args.local),
                                      default=str))
        return 0

    console.print(f"[bold]Diagnosing[/bold] — last {args.days} day(s)"
                  + (" [dim](local: utterances included)[/dim]" if args.local
                     else " [dim](hosted: aggregates only, Class L withheld)[/dim]"))

    d = t.diagnose(args.days, local_only=args.local)

    if not d.turns_examined:
        console.print("[yellow]No traces in this window. Talk to Nimbus or run an eval "
                      "first.[/yellow]")
        return 0

    console.print(f"[dim]{d.turns_examined} turns examined · teacher: "
                  f"{d.served_by or 'unavailable'}[/dim]\n")

    # Printed before the teacher's output, and independently of it. These are SQL
    # results, not opinions - they hold whether or not a model was reachable, and
    # whether or not it noticed them. The first teacher run missed the biggest one.
    facts = t.structural_findings(args.days)
    if facts:
        ft = Table(title="Confirmed by query — not by the model")
        for c in ("severity", "finding", "detail"):
            ft.add_column(c, overflow="fold")
        for f in facts:
            sev = f.get("severity", "")
            ft.add_row(f"[{'red' if sev == 'high' else 'yellow'}]{sev}[/]",
                       f.get("finding", ""), f.get("detail", ""))
        console.print(ft)
        console.print()

    if args.raw and d.raw:
        console.print(Panel(d.raw[:2000], title="raw reply", border_style="dim"))

    if not d.clusters and not d.dropped:
        console.print("[yellow]The teacher returned nothing usable.[/yellow]")
        return 0

    for i, c in enumerate(d.clusters, 1):
        style = TIER_STYLE.get(c.tier, "white")
        body = (f"{c.hypothesis}\n\n"
                f"[bold]proposed[/bold] ({c.target}): {c.proposed_edit or '—'}\n"
                f"[dim]evidence: {c.verified_ids}/{len(c.evidence_turn_ids)} cited turns "
                f"verified · ids {c.evidence_turn_ids[:8]}[/dim]")
        console.print(Panel(body, title=f"{i}. {c.name}  [{style}]tier={c.tier}[/{style}]",
                            border_style=style))

    if d.dropped:
        # Rejections are data. A teacher whose clusters keep getting dropped for
        # fabricated evidence is a teacher to stop trusting, and that is only visible
        # if the drops are printed rather than swallowed.
        t2 = Table(title="Dropped — not acted on")
        t2.add_column("cluster"); t2.add_column("why", style="red")
        for c in d.dropped:
            t2.add_row(c.name[:40] or "(unnamed)", c.dropped_reason)
        console.print(t2)

    console.print(f"\n[dim]{len(d.clusters)} kept, {len(d.dropped)} dropped. "
                  f"Nothing was applied — Phase 3 does that, behind the gate.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
