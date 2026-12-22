"""Does retrieval actually work? Scored against gold contexts, not eyeballed.

The Nimbus dataset was built so this could be answered rather than assumed: every row
already knows which passage was supposed to be found, so retrieval accuracy is a
measurement and not an impression.

Two numbers, and the second matters more:

  RECALL@k    when the answer IS in the corpus, is the right passage retrieved?
  REFUSAL     when the question CANNOT be answered, does it say so?

The second is the whole point. A retriever that scores 95% recall and never refuses is
a hallucination engine with citations - it will hand three irrelevant passages to a
model that dutifully answers from them.

  uv run scripts/eval_rag.py                 default floor
  uv run scripts/eval_rag.py --sweep         find the floor from data, not taste
  uv run scripts/eval_rag.py --corpus 20000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.dataset import load  # noqa: E402
from nimbus.rag import DEFAULT_FLOOR, Retriever, corpus_from_dataset  # noqa: E402

console = Console()


def evaluate(r: Retriever, answerable: list[dict], unanswerable: list[dict],
             k: int, floor: float) -> dict:
    r.floor = floor
    hit = 0
    for row in answerable:
        hits = r.search(row["question"], k=k)
        gold = (row.get("context") or "")[:300]
        if any(h.passage.text[:300] == gold for h in hits):
            hit += 1
    refused = 0
    for row in unanswerable:
        hits = r.search(row["question"], k=k)
        if not r.covered(hits):
            refused += 1
    # A retriever can win either number alone by cheating: never refuse, or always
    # refuse. Only both together describe something useful.
    rec = 100.0 * hit / max(len(answerable), 1)
    ref = 100.0 * refused / max(len(unanswerable), 1)
    return {"floor": floor, "recall": rec, "refusal": ref,
            "balanced": (rec + ref) / 2}


def end_to_end(r: Retriever, answerable: list[dict], unanswerable: list[dict],
               k: int, n: int) -> dict:
    """The measurement that actually matters: does the MODEL refuse?

    The sweep above proved a score floor cannot do this. SQuAD v2's unanswerable
    questions arrive WITH their passage in the corpus - retrieval correctly finds a
    highly relevant passage that simply does not contain the answer. Similarity
    measures topical relevance, not answerability, so no threshold separates them.

    Refusal therefore has to happen where the answer is written. This calls a real
    model through the router with the RAG prompt and counts how often it declines
    when it should - which is the number that decides whether RAG reduces
    hallucination or merely decorates it with citations.
    """
    from nimbus.rag import REFUSAL, build_prompt
    from nimbus.router import NoProviderAvailable, Router
    from nimbus.tasks import Task

    router = Router()
    stem = REFUSAL.lower().rstrip(".")[:22]

    def refused(text: str) -> bool:
        t = (text or "").lower()
        return stem in t or "don't have anything" in t or "do not have anything" in t

    def ask(row: dict) -> str | None:
        hits = r.search(row["question"], k=k)
        if not hits:
            return REFUSAL
        try:
            _c, said, _ch, _ms = router.chat_with_tools(
                [{"role": "user", "content": build_prompt(row["question"], hits)}],
                [], task=Task.CHAT, max_tokens=120)
            return said
        except NoProviderAvailable:
            return None

    ok_answered = ok_refused = asked = 0
    for row in answerable[:n]:
        said = ask(row)
        if said is None:
            continue
        asked += 1
        ok_answered += not refused(said)
    wrong_answered = 0
    for row in unanswerable[:n]:
        said = ask(row)
        if said is None:
            continue
        if refused(said):
            ok_refused += 1
        else:
            wrong_answered += 1

    n_ans = max(min(n, len(answerable)), 1)
    n_un = max(min(n, len(unanswerable)), 1)
    return {"answered_when_it_should": 100.0 * ok_answered / n_ans,
            "refused_when_it_should": 100.0 * ok_refused / n_un,
            "hallucinated": wrong_answered, "reached_model": asked}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-to-end", action="store_true",
                    help="call a real model and measure whether IT refuses")
    ap.add_argument("--corpus", type=int, default=15000, help="passages to index")
    ap.add_argument("--n", type=int, default=300, help="queries per arm")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sweep", action="store_true", help="try several floors")
    args = ap.parse_args()

    console.print("[bold]Loading the Nimbus dataset[/bold]")
    rows = load("validation", limit=60_000)
    console.print(f"  {len(rows):,} validation rows")

    passages = corpus_from_dataset(rows, limit=args.corpus)
    answerable = [r for r in rows if r["answerable"] and r.get("context")][: args.n]
    # Unanswerable rows still carry their context, so the corpus contains a passage
    # ABOUT the topic that does not answer the question. That is far harder than an
    # unrelated question, and far closer to how this fails in real use.
    unanswerable = [r for r in rows if not r["answerable"]][: args.n]

    console.print(f"  {len(passages):,} passages · {len(answerable)} answerable · "
                  f"{len(unanswerable)} unanswerable\n")
    if not passages or not answerable:
        console.print("[red]Not enough data — run scripts/build_dataset.py first.[/red]")
        return 1

    r = Retriever()
    r.add(passages)
    t0 = time.perf_counter()
    r.build()
    console.print(f"[dim]indexed in {time.perf_counter()-t0:.1f}s[/dim]\n")

    floors = ([0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]
              if args.sweep else [DEFAULT_FLOOR])
    results = []
    for f in floors:
        t1 = time.perf_counter()
        res = evaluate(r, answerable, unanswerable, args.k, f)
        res["s"] = time.perf_counter() - t1
        results.append(res)
        if args.sweep:
            console.print(f"  floor {f:<5} recall {res['recall']:5.1f}%  "
                          f"refusal {res['refusal']:5.1f}%  "
                          f"balanced {res['balanced']:5.1f}")

    t = Table(title=f"RAG retrieval — k={args.k}, {len(passages):,} passages")
    for c in ("floor", "recall@k", "refusal", "balanced", "s"):
        t.add_column(c, justify="right")
    best = max(results, key=lambda x: x["balanced"])
    for res in results:
        mark = "[green]" if res is best and args.sweep else ""
        end = "[/green]" if mark else ""
        t.add_row(f"{mark}{res['floor']}{end}", f"{mark}{res['recall']:.1f}%{end}",
                  f"{mark}{res['refusal']:.1f}%{end}",
                  f"{mark}{res['balanced']:.1f}{end}", f"{res['s']:.0f}")
    console.print(t)

    console.print(f"\n[bold]recall@{args.k}[/bold] — the right passage was retrieved "
                  f"for [bold]{best['recall']:.1f}%[/bold] of answerable questions")
    console.print(f"[bold]refusal[/bold] — [bold]{best['refusal']:.1f}%[/bold] of "
                  f"unanswerable questions were correctly declined")
    if args.sweep:
        console.print(f"\n[dim]Best balanced floor: {best['floor']}. Set DEFAULT_FLOOR "
                      f"in nimbus/rag.py from this, not from taste.[/dim]")

    if args.end_to_end:
        console.print("\n[bold]End to end — does the MODEL refuse?[/bold] "
                      "[dim]a score floor provably cannot; see the refusal column above"
                      "[/dim]")
        e = end_to_end(r, answerable, unanswerable, args.k, min(args.n, 40))
        t2 = Table()
        for c in ("measure", "value", "meaning"):
            t2.add_column(c, overflow="fold")
        t2.add_row("answered when it should",
                   f"{e['answered_when_it_should']:.0f}%",
                   "usefulness — refusing everything would score 0 here")
        t2.add_row("refused when it should",
                   f"{e['refused_when_it_should']:.0f}%",
                   "honesty — this is the anti-hallucination number")
        t2.add_row("hallucinated", str(e["hallucinated"]),
                   "answered a question the passages do not answer")
        console.print(t2)
        console.print("[dim]Both numbers together, or neither means anything: a model "
                      "that always refuses is honest and useless.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
