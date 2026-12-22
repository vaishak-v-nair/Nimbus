"""Scout new training data for Nimbus - emotions, personality, conversation depth.

Enumerate-then-probe, like the model census: ask the Hugging Face hub what EXISTS
for each theme, keep only what the licence allows ($0 rule applies to data exactly
as it does to models - a dataset we cannot legally train on is not a dataset), and
write a ranked shortlist for the next training round. Downloads nothing by itself:
scouting and ingesting are different decisions, and ingestion goes through the
same quarantine-and-review path every external artifact takes.

  uv run scripts/hunt_datasets.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "datasets" / f"shortlist-{date.today():%Y-%m-%d}.md"

# What the next Nimbus needs more of, in the user's words: "adapt, learn, grow,
# think, show emotions, laugh, smile, sad, calm".
THEMES = {
    "emotion & empathy": ["empathetic dialogues", "emotion", "empathy conversation"],
    "personality & character": ["persona chat", "personality dialogue", "character"],
    "assistant behaviour": ["assistant conversations", "instruction following",
                            "helpfulness preference"],
    "humour": ["humor", "jokes dataset"],
    "voice-shaped text": ["conversational speech", "spoken dialogue"],
}

OK_LICENCES = ("apache", "mit", "cc-by", "cc0", "odc", "openrail")
# Prefix matching let cc-by-NC through the cc-by door. Non-commercial is a real
# restriction and the licence gate is a hard rule, so restrictions are checked
# explicitly rather than hoping no permissive prefix ever grows a suffix.
BAD_MARKERS = ("-nc", "nc-", "-nd")


def main() -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    lines = [f"# Dataset shortlist — {date.today()}", "",
             "Scouted from the HF hub. Licence-filtered (permissive only). "
             "Nothing here is downloaded yet: ingestion is a separate, reviewed step.",
             ""]
    total = 0
    for theme, queries in THEMES.items():
        seen: dict[str, tuple] = {}
        for q in queries:
            try:
                # hf-hub 1.x dropped `direction`; sort="downloads" already means
                # descending. Pin the call to the installed signature, not memory.
                for d in list(api.list_datasets(search=q, sort="downloads", limit=15)):
                    lic = ""
                    for t in (d.tags or []):
                        if t.startswith("license:"):
                            lic = t.split(":", 1)[1]
                    if not any(lic.startswith(ok) for ok in OK_LICENCES):
                        continue
                    if any(m in lic for m in BAD_MARKERS):
                        continue
                    seen[d.id] = (d.downloads or 0, lic)
            except Exception as e:  # noqa: BLE001
                lines.append(f"- search {q!r} failed: {type(e).__name__}")
        top = sorted(seen.items(), key=lambda kv: kv[1][0], reverse=True)[:8]
        lines.append(f"## {theme}")
        for name, (dl, lic) in top:
            total += 1
            lines.append(f"- `{name}`  ({dl:,} downloads, {lic})")
        lines.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{total} candidates -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
