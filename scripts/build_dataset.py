"""Build the Nimbus dataset from what is already on disk. No downloads.

  uv run scripts/build_dataset.py --inspect          what is available, nothing written
  uv run scripts/build_dataset.py --limit 2000       a small one, fast
  uv run scripts/build_dataset.py                    all of it

Reads E:\\hf_cache directly with pyarrow. The `datasets` library is not required: the
arrow files are already there and the extra dependency buys only a download.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.dataset import HF_CACHE, OUT_DIR, SOURCES, build, find, load  # noqa: E402

console = Console()


def inspect() -> int:
    console.print(f"[bold]Looking in[/bold] {HF_CACHE}\n")
    t = Table(title="Sources found on disk")
    for c in ("source", "files", "largest", "MB"):
        t.add_column(c, justify="right" if c in ("files", "MB") else "left")
    patterns = {"squad_v2": "squad_v2-*.arrow", "fever": "fever_gold_evidence-*.arrow",
                "halueval": "halu_eval-*.arrow", "ragtruth": "rag_truth-processed-*.arrow"}
    total = 0
    for name, pat in patterns.items():
        files = find(pat)
        mb = sum(f.stat().st_size for f in files) / 1e6
        total += mb
        biggest = max(files, key=lambda f: f.stat().st_size).name if files else "—"
        t.add_row(name if files else f"[red]{name}[/red]", str(len(files)),
                  biggest[:42], f"{mb:,.0f}")
    console.print(t)
    console.print(f"[dim]{total:,.0f} MB of source data, already downloaded.[/dim]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="max rows kept per source")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.inspect:
        return inspect()

    console.print("[bold]Building the Nimbus dataset[/bold] "
                  f"{'(limited to ' + str(args.limit) + '/source)' if args.limit else ''}\n")
    stats = build(limit_per_source=args.limit)

    t = Table(title="Kept")
    for c in ("source", "rows", "dropped", "main reason"):
        t.add_column(c, justify="right" if c in ("rows", "dropped") else "left")
    for name in SOURCES:
        d = stats["dropped"].get(name, {})
        why = d.get("why", {})
        top = max(why.items(), key=lambda kv: kv[1])[0] if why else "—"
        t.add_row(name, f"{stats['sources'].get(name, 0):,}",
                  f"{d.get('total', 0):,}", top)
    console.print(t)

    t2 = Table(title="Splits")
    t2.add_column("split"); t2.add_column("rows", justify="right")
    for k, v in sorted(stats["splits"].items()):
        t2.add_row(k, f"{v:,}")
    console.print(t2)

    # Counted during the build, over every row. Counting by re-loading a prefix once
    # reported zero preference pairs purely because of file write order.
    total = stats["total"]
    unanswerable = stats.get("unanswerable", 0)
    pairs = stats.get("preference_pairs", 0)
    console.print(f"\n[bold]{total:,} rows[/bold] → {OUT_DIR.relative_to(ROOT)}")
    console.print(f"  [bold]{unanswerable:,}[/bold] correctly UNANSWERABLE "
                  f"({100*unanswerable/max(total,1):.0f}%) — "
                  f"[dim]the anti-hallucination half: the right answer is 'I don't know'[/dim]")
    console.print(f"  [bold]{pairs:,}[/bold] preference pairs — [dim]a faithful and a "
                  f"hallucinated answer to the SAME question. DPO data, already labelled.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
