"""Unify the ingested SFT examples into the Nimbus SFT training set.

New track, so there is no core to protect — just dedup, tag, and write. Every example
is {prompt, completion}; each is tagged with a capability axis (from its source) so a
later run can rebalance the instruction/warmth/reasoning mix without re-downloading.

All SFT sources are public datasets, so the whole set is cloud-safe — but the same
open()-iteration reader is used (str.splitlines breaks on Unicode line separators that
web data carries, which cut a JSON row in half; see unify_dpo).

  uv run scripts/unify_sft.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "nimbus_dataset"
STAGING = D / "sft_ingested_staging.jsonl"
UNIFIED = D / "sft_unified.jsonl"

CAPABILITY = {
    "allenai/tulu-3-sft-mixture": "instruction",
    "HuggingFaceH4/ultrachat_200k": "conversation",
    "nvidia/Daring-Anteater": "instruction",
    "Open-Orca/SlimOrca": "instruction",
    "microsoft/orca-math-word-problems-200k": "reasoning",
    "allenai/prosocial-dialog": "empathy",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm(p: str) -> str:
    return " ".join((p or "").lower().split())


def main() -> int:
    if not STAGING.is_file():
        raise SystemExit("no sft_ingested_staging.jsonl — run the SFT ingest first")
    staged = read_jsonl(STAGING)
    seen: set[str] = set()
    out: list[dict] = []
    for r in staged:
        k = norm(r.get("prompt", ""))
        if not k or k in seen:
            continue
        seen.add(k)
        r["capability"] = CAPABILITY.get(r.get("source", ""), "instruction")
        out.append(r)

    UNIFIED.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                       encoding="utf-8")
    caps = Counter(r["capability"] for r in out)
    srcs = Counter(r.get("source", "?") for r in out)
    stats = {"total": len(out), "from_staging": len(staged),
             "by_capability": dict(caps), "by_source": dict(srcs)}
    (D / "stats_sft.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"staged {len(staged)} -> unified {len(out)} SFT examples (deduped on prompt)")
    print(f"by capability: {dict(caps)}")
    print(f"-> {UNIFIED.name}, stats_sft.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
