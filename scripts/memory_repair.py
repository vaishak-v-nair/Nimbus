"""Repair what the old memory rules stored wrongly. One-off, idempotent, previewed.

Two defects are already in the live store and no code change removes them, because
they are data:

  'their name is Vaish'   — truncated, and recalled 20 times. He is Vaishak.
  6 trivial episodes      — "asking about time is it" was recalled FORTY-ONE times,
                            crowding real memories out of a four-slot context window
                            on every single turn.

Shows the plan and does nothing unless --apply is passed. Deleting someone's memories
is not a thing to do silently on import.

  uv run scripts/memory_repair.py
  uv run scripts/memory_repair.py --apply --name Vaishak
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.memory import Memory, _episode_is_trivial  # noqa: E402

console = Console()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--name", default="", help="corrected name, e.g. Vaishak")
    args = ap.parse_args()

    m = Memory()
    rows = m.db.execute(
        "SELECT id, kind, text, hits FROM memories ORDER BY id").fetchall()

    fixes: list[tuple[str, int, str, str]] = []      # (action, id, before, after)

    for mid, kind, text, hits in rows:
        if kind == "episode":
            body = text.split(":", 1)[1].strip() if ":" in text else text
            if _episode_is_trivial(body) or len(body) < 12:
                fixes.append(("delete", mid, f"{text}  (recalled {hits}x)", ""))
        if args.name and kind == "fact" and text.lower().startswith("their name is"):
            current = text.split("is", 1)[1].strip()
            if current.lower() != args.name.lower():
                fixes.append(("rewrite", mid, text, f"their name is {args.name}"))

    if not fixes:
        console.print("[green]Nothing to repair.[/green]")
        return 0

    t = Table(title="Planned repairs")
    for c in ("action", "id", "before", "after"):
        t.add_column(c, overflow="fold")
    for action, mid, before, after in fixes:
        t.add_row(f"[{'red' if action == 'delete' else 'yellow'}]{action}[/]",
                  str(mid), before, after or "[dim]—[/dim]")
    console.print(t)

    if not args.apply:
        console.print("\n[dim]Nothing changed. Re-run with --apply "
                      "(and --name to correct the name).[/dim]")
        return 0

    for action, mid, _before, after in fixes:
        if action == "delete":
            m.forget(mid)
        else:
            # FTS5 is kept in sync by triggers on INSERT/DELETE only, so a rewrite is
            # a delete plus an insert. An UPDATE would leave the search index pointing
            # at text that no longer exists.
            m.db.execute("DELETE FROM memories WHERE id = ?", (mid,))
            m.db.commit()
            m.remember(after, kind="fact", source="user")
    console.print(f"[green]Applied {len(fixes)} repair(s).[/green]")

    console.print("\n[bold]Store now:[/bold]")
    for mid, kind, text, hits in m.db.execute(
            "SELECT id, kind, text, hits FROM memories ORDER BY kind, id").fetchall():
        console.print(f"  [{kind}] {text}   [dim]({hits} hits)[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
