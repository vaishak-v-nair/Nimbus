"""Read the trace table and answer the questions I got wrong by intuition.

P8 Phase 1. Every panel here corresponds to a specific wrong conclusion I reached on
2026-08-02, and exists so that conclusion cannot be reached by guessing again:

  GATE           I said the assistant did not understand short phrasings.
                 It did. Tools were attached for 13 of the 14 "misses".
                 -> splits `withheld` from `attached+UNUSED`, which are different bugs.

  BY MODEL       I never asked which model actually served the failing turns.
                 groq served 2 of 40; the rest went to a failover leg that could not
                 call tools at all.
                 -> `no_action` next to `offered_tools`, per model.

  FAILOVER       I assumed the primary in models.yaml was answering. It was not.
                 -> depth 0 vs everything else, per task.

  SILENT TURNS   the actual utterances where tools were attached and nothing was
                 called. The teacher in P8 Phase 2 reads exactly this list.

Run:  uv run scripts/trace_report.py
      uv run scripts/trace_report.py --days 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.traces import Traces  # noqa: E402

console = Console()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--limit", type=int, default=20, help="silent turns to list")
    args = ap.parse_args()

    tr = Traces()
    turns, acted, offered, avg_ms, tokens = tr.totals(args.days)
    if not turns:
        console.print("[yellow]No traces recorded yet.[/yellow] Talk to Nimbus, or run "
                      "an eval, then come back.")
        return 0

    console.print(f"\n[bold]Traces[/bold] — last {args.days} day(s), "
                  f"{turns} turns, {tokens or 0:,} tokens in\n")

    # ---- the gate: the distinction that cost several days --------------------
    t = Table(title="Gate — was the tool even offered?")
    t.add_column("state"); t.add_column("turns", justify="right")
    t.add_column("meaning")
    MEANING = {
        "withheld": "no schemas attached — a GATE bug",
        "attached+used": "healthy",
        "attached+UNUSED": "model was handed tools and did not act — a MODEL/routing bug",
    }
    for state, n in tr.gate_breakdown(args.days):
        style = "red" if state == "attached+UNUSED" else ""
        t.add_row(f"[{style}]{state}[/{style}]" if style else state,
                  str(n), MEANING.get(state, ""))
    console.print(t)

    outages = tr.classifier_outages(args.days)
    if outages:
        console.print(f"[yellow]classifier could not run on {outages} turns "
                      f"(failed OPEN, tools attached anyway)[/yellow]")

    # ---- who actually served -------------------------------------------------
    t = Table(title="By model — does it act when handed tools?")
    for c in ("provider/model", "turns", "offered tools", "no action", "%", "avg 1st tok"):
        t.add_column(c, justify="left" if c == "provider/model" else "right")
    for prov, model, n, off, none_, ms in tr.by_model(args.days):
        pct = (100.0 * (none_ or 0) / off) if off else 0.0
        # A model that is handed tools and never calls them is the failure mode that
        # masqueraded as poor comprehension. Make it impossible to miss.
        style = "red" if off and pct >= 50 else ("yellow" if off and pct >= 20 else "")
        row = [f"{prov}/{model}"[:44], str(n), str(off or 0), str(none_ or 0),
               f"{pct:.0f}%", f"{ms or 0:,.0f}"]
        t.add_row(*([f"[{style}]{c}[/{style}]" for c in row] if style else row))
    console.print(t)

    # ---- failover ------------------------------------------------------------
    t = Table(title="Failover depth — 0 means the primary answered")
    for c in ("task", "depth", "turns", "acted"):
        t.add_column(c, justify="left" if c == "task" else "right")
    off_chain = 0
    for task, depth, n, acted_n in tr.failover_health(args.days):
        # depth NULL means the answering model is not in that task's route chain at all.
        # That is config drift, not failover, and it must not read as a blank cell -
        # the first version of this report showed "-" for every row because the task was
        # stored as "Task.CHAT" while routes are keyed "chat", and a silently empty
        # column is exactly the kind of thing this whole table exists to stop.
        if depth is None:
            off_chain += n
        d = "off-chain" if depth is None else str(depth)
        style = "" if depth == 0 else ("red" if depth is None else "yellow")
        row = [task or "-", d, str(n), str(acted_n or 0)]
        t.add_row(*([f"[{style}]{c}[/{style}]" for c in row] if style else row))
    console.print(t)
    console.print("[dim]Sustained depth > 0 means the primary is rate-limited or down "
                  "and the table is lying about what serves your users.[/dim]")
    if off_chain:
        console.print(f"[red]{off_chain} turns were served by a model that is not in "
                      f"that task's route chain — config drift, or a task key mismatch."
                      f"[/red]")

    # ---- the teacher's raw material -----------------------------------------
    silent = tr.silent_turns(args.days, args.limit)
    if silent:
        t = Table(title="Silent turns — tools attached, nothing called")
        for c in ("id", "utterance", "task", "served by", "depth"):
            t.add_column(c, justify="right" if c in ("id", "depth") else "left")
        for tid, utt, task, prov, model, depth in silent:
            t.add_row(str(tid), (utt or "")[:44], task or "-",
                      f"{prov}/{model}"[:34] if prov else "-",
                      "-" if depth is None else str(depth))
        console.print(t)

    recall = 100.0 * (acted or 0) / offered if offered else 0.0
    console.print(f"\nacted on [bold]{acted or 0}[/bold] of [bold]{offered or 0}[/bold] "
                  f"turns where tools were offered — [bold]{recall:.1f}%[/bold]  "
                  f"(avg first token {avg_ms or 0:,.0f}ms)")
    zero_cost = turns - (offered or 0)
    console.print(f"[dim]{zero_cost} turns never needed a hosted model.[/dim]")
    tr.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
