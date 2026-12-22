"""Merge the ingested quality pairs into the unified Nimbus DPO set.

The existing 12,242 pairs are the anti-hallucination CORE (halueval + ragtruth). The
ingested_staging.jsonl adds broad intelligence: helpfulness, reasoning, self-model
grounding, human correctness labels. This unifies them under three rules from the
acquisition plan:

  1. GLOBAL DEDUP ON PROMPT — and the CORE wins every collision. The anti-hallucination
     pairs are the thing that makes Nimbus refuse to invent; a general-helpfulness pair
     on the same prompt must not overwrite that lesson.
  2. EVERY PAIR IS TAGGED with a `capability`, from its source, so a later run can
     rebalance the mix without re-downloading.
  3. CLASS L NEVER TRAVELS. The unified-cloud copy excludes the one `correction` pair
     (the user's own speech), same rule as export_cloud_dpo.

  uv run scripts/unify_dpo.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "nimbus_dataset"
CORE = D / "dpo.jsonl"
STAGING = D / "ingested_staging.jsonl"
UNIFIED = D / "dpo_unified.jsonl"
UNIFIED_CLOUD = D / "dpo_unified_cloud.jsonl"

# source -> capability axis. The core sources are anti-hallucination; the rest by fit.
CAPABILITY = {
    "halueval": "grounding", "ragtruth": "grounding", "correction": "self-correction",
    "HuggingFaceH4/ultrafeedback_binarized": "helpfulness",
    "jondurbin/truthy-dpo-v0.1": "self-model-grounding",
    "argilla/distilabel-intel-orca-dpo-pairs": "reasoning",
    "jondurbin/gutenberg-dpo-v0.1": "style",
    "nvidia/HelpSteer2": "human-correctness",
}
PUBLIC = {"halueval", "ragtruth", "HuggingFaceH4/ultrafeedback_binarized",
          "jondurbin/truthy-dpo-v0.1", "argilla/distilabel-intel-orca-dpo-pairs",
          "jondurbin/gutenberg-dpo-v0.1", "nvidia/HelpSteer2"}


def norm(p: str) -> str:
    return " ".join((p or "").lower().split())


def main() -> int:
    if not STAGING.is_file():
        raise SystemExit("no ingested_staging.jsonl — run scripts/ingest_datasets.py first")

    def read_jsonl(path: Path) -> list[dict]:
        # open()-iteration, NOT read_text().splitlines(). str.splitlines() also breaks
        # on Unicode line separators (U+2028, U+0085, ...), and web-sourced rows
        # contain them inside strings - which cut a JSON object in half and produced
        # an "unterminated string" that the data was wrongly blamed for. A file handle
        # splits on real newlines only, which is exactly the jsonl contract.
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    core = read_jsonl(CORE)
    staged = read_jsonl(STAGING)

    seen: set[str] = set()
    unified: list[dict] = []
    # core first, so it wins every prompt collision
    for r in core:
        k = norm(r["prompt"])
        if k in seen:
            continue
        seen.add(k)
        r.setdefault("source", "halueval")
        r["capability"] = CAPABILITY.get(r["source"], "grounding")
        unified.append(r)
    added = 0
    for r in staged:
        k = norm(r["prompt"])
        if k in seen:
            continue
        seen.add(k)
        r["capability"] = CAPABILITY.get(r.get("source", ""), "helpfulness")
        unified.append(r)
        added += 1

    def write(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                        encoding="utf-8")

    write(UNIFIED, unified)
    cloud = [r for r in unified if r.get("source") in PUBLIC]
    write(UNIFIED_CLOUD, cloud)

    # prove Class L stays home
    cloud_text = UNIFIED_CLOUD.read_text(encoding="utf-8")
    leaked = any(r.get("source") not in PUBLIC and norm(r["prompt"])[:40] in cloud_text.lower()
                 for r in unified)

    caps = Counter(r["capability"] for r in unified)
    srcs = Counter(r.get("source", "?") for r in unified)
    stats = {"total": len(unified), "core": len(core), "added_from_staging": added,
             "cloud_safe": len(cloud), "withheld_class_l": len(unified) - len(cloud),
             "by_capability": dict(caps), "by_source": dict(srcs)}
    (D / "stats_unified.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"core {len(core)} + staged {len(staged)} -> unified {len(unified)} "
          f"({added} new after dedup)")
    print(f"by capability: {dict(caps)}")
    print(f"cloud-safe: {len(cloud)}   withheld (Class L): {len(unified)-len(cloud)}")
    print("Class L leak into cloud file:", "YES — ABORTING" if leaked else "none")
    print(f"-> {UNIFIED.name}, {UNIFIED_CLOUD.name}, stats_unified.json")
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main())
