"""Export a CLOUD-SAFE copy of the DPO data — Class L stripped, provably.

Training on a free cloud GPU (Kaggle) means the data leaves this machine, and the
design has one absolute rule about that: Class L — anything the user actually said —
never leaves. The halueval and ragtruth pairs are public academic corpora and are
safe to upload. The `correction` pairs are different: they are built from real things
the user said to Nimbus ("I'm having fever. My girlfriend broke up with me.") and are
Class L. They stay here.

So this writes dpo_cloud.jsonl containing ONLY the public-sourced pairs, and prints
exactly what it withheld and why. The local dpo.jsonl keeps everything; only the copy
that travels is filtered. A privacy rule you cannot see enforced is a privacy rule you
do not have.

  uv run scripts/export_cloud_dpo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "nimbus_dataset" / "dpo.jsonl"
OUT = ROOT / "data" / "nimbus_dataset" / "dpo_cloud.jsonl"

# Sources that are PUBLIC datasets — safe to upload. Anything not on this list is
# treated as Class L and withheld: the allowlist fails closed, so a new source added
# later does not silently travel to the cloud.
PUBLIC_SOURCES = {"halueval", "ragtruth"}


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    safe, withheld = [], []
    for r in rows:
        (safe if r.get("source") in PUBLIC_SOURCES else withheld).append(r)

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in safe) + "\n",
                   encoding="utf-8")

    print(f"total pairs:      {len(rows)}")
    print(f"cloud-safe (public sources {sorted(PUBLIC_SOURCES)}): {len(safe)} -> {OUT.name}")
    print(f"WITHHELD (Class L, stays local): {len(withheld)}")
    for r in withheld:
        print(f"  [{r.get('source')}] {r.get('prompt','')[:60]!r}")

    # Prove the filter: no withheld prompt may appear anywhere in the exported file.
    exported = OUT.read_text(encoding="utf-8")
    leaked = [r for r in withheld if r.get("prompt", "") and r["prompt"][:40] in exported]
    if leaked:
        print(f"\nERROR: {len(leaked)} Class L prompt(s) leaked into the export — NOT SAFE")
        OUT.unlink(missing_ok=True)
        return 1
    print("\nverified: no Class L content is present in the cloud export.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
