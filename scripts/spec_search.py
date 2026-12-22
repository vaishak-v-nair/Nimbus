"""The P8 loop, end to end: diagnose → propose → apply → gate → keep or revert.

Phases 1-4 each work in isolation and had never been run together. This is the
orchestrator, and it is deliberately the smallest possible amount of new logic — every
decision already belongs to a component that was tested on its own:

    traces.py    what happened          Phase 1
    teacher.py   what is wrong          Phase 2   (proposes, never applies)
    applier.py   make the change        Phase 3   (refuses by default)
    gate.py      is it actually better  Phase 4   (rejects noise, has hard vetoes)

The only thing here is the order, and the rule that a rejected edit is reverted.

  uv run scripts/spec_search.py                    dry run: diagnose and propose only
  uv run scripts/spec_search.py --apply            really edit, gate, keep or revert
  uv run scripts/spec_search.py --apply --repeats 5

DEFAULT IS DRY RUN, and stays that way. An optimiser that edits your assistant while
you are not looking is not a feature. Even with --apply, `review` and `manual` tier
edits are prepared and shown, never committed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.applier import Applier, Edit, Refused, tree_is_clean  # noqa: E402
from nimbus.gate import BenchmarkGate  # noqa: E402
from nimbus.teacher import Teacher  # noqa: E402

console = Console()


def edits_from(cluster, router_models: dict) -> list[Edit]:
    """Turn a diagnosed cluster into typed edits, or none.

    A cluster is prose plus evidence; the applier only accepts structure. This is the
    narrow, deliberate bridge - and it emits NOTHING for clusters it cannot express as
    a typed edit rather than guessing. A finding it cannot act on is still worth
    reporting to a human, which is what the console output is for.
    """
    out: list[Edit] = []
    text = f"{cluster.name} {cluster.hypothesis} {cluster.proposed_edit}".lower()

    # The one pattern worth automating so far, because it is the one the traces have
    # actually shown: a model that is first in a route and not serving, or serving and
    # not calling tools, should not be first.
    if cluster.target != "config/models.yaml":
        return out
    for task, chain in (router_models.get("routes") or {}).items():
        for entry in chain:
            provider, model = entry.get("provider", ""), entry.get("model", "")
            if not model or model.lower() not in text:
                continue
            idx = chain.index(entry)
            demote = any(w in text for w in ("rate-limit", "rate limit", "not serving",
                                             "unavailable", "exhausted", "503", "429",
                                             "does not call", "no action"))
            if demote and idx == 0 and len(chain) > 1:
                out.append(Edit("reorder_route", "config/models.yaml",
                                {"task": task, "provider": provider, "model": model,
                                 "to_position": min(idx + 1, len(chain) - 1)},
                                why=f"{cluster.name}: {cluster.hypothesis[:200]} "
                                    f"(turns {cluster.evidence_turn_ids[:6]})"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="really edit and gate")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=3, help="eval runs per arm")
    ap.add_argument("--limit", type=int, default=40, help="corpus size per eval run")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    if args.apply and not tree_is_clean():
        console.print("[red]The working tree is dirty.[/red] Commit or stash first — "
                      "a revert that also discards your work is not an undo.")
        return 1

    teacher = Teacher()

    # ---- 1. facts, computed -------------------------------------------------
    facts = teacher.structural_findings(args.days)
    console.print(f"[bold]1. Confirmed by query[/bold] — {len(facts)} finding(s)")
    for f in facts:
        console.print(f"   [{'red' if f.get('severity') == 'high' else 'yellow'}]"
                      f"{f.get('severity')}[/] {f.get('finding')}: {f.get('detail')}")
    if not facts:
        console.print("   [green]nothing structurally wrong in this window[/green]")

    # ---- 2. diagnosis -------------------------------------------------------
    console.print("\n[bold]2. Teacher[/bold]")
    d = teacher.diagnose(args.days)
    if not d.turns_examined:
        console.print("[yellow]No traces. Talk to Nimbus or run an eval first.[/yellow]")
        return 0
    console.print(f"   {d.turns_examined} turns · {d.served_by or 'unavailable'} · "
                  f"{len(d.clusters)} kept, {len(d.dropped)} dropped")
    for c in d.clusters:
        console.print(f"   [bold]{c.name}[/bold] [dim]tier={c.tier}[/dim]")
        console.print(f"     {c.hypothesis[:220]}")

    # ---- 3. typed edits -----------------------------------------------------
    proposals: list[Edit] = []
    for c in d.clusters:
        if c.tier != "auto":
            console.print(f"[yellow]   '{c.name}' is {c.tier} tier — a human decides."
                          f"[/yellow]")
            continue
        proposals += edits_from(c, teacher.router.models)

    console.print(f"\n[bold]3. Typed edits[/bold] — {len(proposals)}")
    if not proposals:
        console.print("   [dim]Nothing expressible as a typed edit. That is a normal "
                      "outcome, not a failure: the findings above are still real and "
                      "still worth a human reading them.[/dim]")
        return 0

    applier = Applier(dry_run=not args.apply)
    for e in proposals:
        try:
            applier.check(e)
            console.print(f"   [green]allowed[/green] {e.kind} {e.detail}")
        except Refused as r:
            console.print(f"   [red]refused[/red] {e.kind}: {r}")
    proposals = [e for e in proposals if _ok(applier, e)]
    if not proposals:
        return 0

    if not args.apply:
        for e in proposals:
            console.print(Panel(applier.apply(e), title="dry run", border_style="dim"))
        console.print("\n[dim]Nothing changed. Re-run with --apply to edit, gate, and "
                      "keep or revert.[/dim]")
        return 0

    # ---- 4. gate ------------------------------------------------------------
    gate = BenchmarkGate(repeats=args.repeats, limit=args.limit)
    console.print(f"\n[bold]4. Baseline[/bold] — {args.repeats} runs before touching "
                  f"anything")
    before = gate.measure("before")
    console.print(f"   {before.summary}")

    edit = proposals[0]          # one edit at a time, or the gate cannot attribute
    summary = applier.apply(edit)
    console.print(f"\n[bold]5. Applied[/bold] — {summary}")

    console.print(f"\n[bold]6. Re-measuring[/bold] — {args.repeats} runs after")
    after = gate.measure("after")
    console.print(f"   {after.summary}")

    verdict = gate.compare(before, after)
    for line in verdict.details:
        console.print(f"   [dim]{line}[/dim]")

    if verdict.accept:
        sha = applier.commit(edit, summary, verdict.reason)
        console.print(f"\n[green bold]KEPT[/green bold] — {verdict.reason}")
        console.print(f"[dim]committed {sha} · one config file · `git revert {sha}` "
                      f"undoes it[/dim]")
    else:
        applier.revert(edit)
        console.print(f"\n[red bold]REVERTED[/red bold] — {verdict.reason}")
        console.print("[dim]The file is back to what it was. A rejected hypothesis is "
                      "data too.[/dim]")

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "spec_search_last.json").write_text(json.dumps({
        "accepted": verdict.accept, "reason": verdict.reason,
        "edit": {"kind": edit.kind, "target": edit.target, "detail": edit.detail},
        "before": before.recall, "after": after.recall,
    }, indent=1), encoding="utf-8")
    return 0


def _ok(applier: Applier, e: Edit) -> bool:
    try:
        applier.check(e)
        return True
    except Refused:
        return False


if __name__ == "__main__":
    sys.exit(main())
