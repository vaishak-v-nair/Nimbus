"""Curate a focused, balanced training subset — because the 3050 can only chew so much.

At 26 s/optimizer-step on the RTX 3050, the full 236k corpus is an ~80-hour run. A
laptop cannot do that. But it does not NEED to: a well-chosen 12-15k subset that keeps
the capability balance trains overnight and captures most of the benefit. Quantity was
never the point; coverage and quality are.

The selection, per format:

  SFT  balance across the four capability axes (instruction / conversation / reasoning
       / empathy) by round-robin, so no axis dominates just because it had more raw
       rows. Drop examples too short to teach anything or so long they waste the
       sequence budget.
  DPO  keep the anti-hallucination CORE weighted (it is the offline model's whole job)
       and top it up with helpfulness + reasoning. Prefer pairs whose two answers
       actually differ in length/content, not near-duplicates.

Deterministic order (hash, not random) so a re-run picks the same subset.

  uv run scripts/curate_subset.py --sft 13000 --dpo 7000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "nimbus_dataset"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:      # open()-iter, never splitlines
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8"), usedforsecurity=False).hexdigest()


def curate_sft(target: int) -> list[dict]:
    rows = read_jsonl(D / "sft_unified.jsonl")
    by_cap: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        p, c = r.get("prompt", ""), r.get("completion", "")
        n = len(p) + len(c)
        if n < 40 or n > 6000:                   # too short to teach / too long to fit
            continue
        by_cap[r.get("capability", "instruction")].append(r)
    for cap in by_cap:
        by_cap[cap].sort(key=lambda r: h(r["prompt"]))   # deterministic order
    caps = sorted(by_cap)
    out, idx = [], {c: 0 for c in caps}
    while len(out) < target and any(idx[c] < len(by_cap[c]) for c in caps):
        for c in caps:                           # round-robin across capabilities
            if idx[c] < len(by_cap[c]) and len(out) < target:
                out.append(by_cap[c][idx[c]]); idx[c] += 1
    return out


def curate_dpo(target: int) -> list[dict]:
    rows = read_jsonl(D / "dpo_unified.jsonl")
    core = [r for r in rows if r.get("capability") == "grounding"]
    rest = [r for r in rows if r.get("capability") != "grounding"
            and abs(len(r.get("chosen", "")) - len(r.get("rejected", ""))) > 5]
    core.sort(key=lambda r: h(r["prompt"]))
    rest.sort(key=lambda r: h(r["prompt"]))
    # ~40% anti-hallucination core, the rest broad quality — the offline model's job is
    # grounding first, general helpfulness second.
    n_core = min(len(core), int(target * 0.4))
    n_rest = min(len(rest), target - n_core)
    return core[:n_core] + rest[:n_rest]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", type=int, default=13000)
    ap.add_argument("--dpo", type=int, default=7000)
    args = ap.parse_args()

    from collections import Counter

    sft = curate_sft(args.sft)
    write(D / "sft_subset.jsonl", sft)
    print(f"SFT subset: {len(sft)} -> sft_subset.jsonl  "
          f"{dict(Counter(r['capability'] for r in sft))}")

    dpo = curate_dpo(args.dpo)
    write(D / "dpo_subset.jsonl", dpo)
    print(f"DPO subset: {len(dpo)} -> dpo_subset.jsonl  "
          f"{dict(Counter(r.get('capability','?') for r in dpo))}")

    est_sft = len(sft) / 3000 * 83
    est_dpo = len(dpo) / 3000 * 83 * 1.6         # DPO ~1.6x SFT/step (two sequences)
    print(f"\nrough 3050 ETA: SFT ~{est_sft/60:.1f}h + DPO ~{est_dpo/60:.1f}h "
          f"= ~{(est_sft+est_dpo)/60:.1f}h total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
