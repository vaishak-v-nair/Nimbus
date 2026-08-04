"""RLHF for Nimbus — the honest version. Preference data from two sources.

Vaishak asked for RLHF, strictly. Here is exactly what that can and cannot mean here,
because the acronym covers three quite different things and only two are reachable.

  RLHF proper (PPO + a reward model)   NOT reachable. Needs a reward model, a policy
                                       model, a rollout loop and GPU hours. It is also
                                       aimed at models we do not own - the ones that
                                       answer are hosted and their weights are not ours.

  DPO on the LOCAL model               REACHABLE and worth doing. qwen2.5:3b is the $0
                                       floor AND the action classifier - it IS ours.
                                       12,609 preference pairs are already on disk,
                                       labelled, from HaluEval and RAGTruth. DPO needs
                                       no reward model: the pairs are the signal.

  PREFERENCE COLLECTION FROM REAL USE  REACHABLE, and the part nobody builds. Public
                                       datasets teach general faithfulness; only
                                       Vaishak's own corrections teach what HE wants.

This module is the data layer for the second and third: it exports DPO-ready pairs,
and it captures preferences from live conversation so the corpus grows from use.

WHY THE LIVE HALF MATTERS MORE THAN THE DATASET HALF.

He has already corrected Nimbus out loud, on the record - "Before I told you that I am
NOT feeling well, not that I am feeling relaxed." That is a preference pair: a rejected
response, and the correction that should have been given. It was thrown away, because
nothing was listening for it. 10,000 HaluEval pairs cannot teach that; one of his can.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "preferences.db"
EXPORT = ROOT / "data" / "nimbus_dataset" / "dpo.jsonl"

log = logging.getLogger("nimbus.preference")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pairs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    prompt    TEXT NOT NULL,
    chosen    TEXT NOT NULL,
    rejected  TEXT NOT NULL,
    source    TEXT NOT NULL,     -- correction | thumbs | dataset
    context   TEXT,
    note      TEXT
);
CREATE INDEX IF NOT EXISTS pairs_source ON pairs(source);
"""

# Someone rejecting an answer out loud. These were being heard and discarded.
#
# "i said" is deliberately NOT here on its own. It caught "I said I would call her
# later", which is a person recounting a conversation, not correcting Nimbus - and a
# false positive stores a pair teaching the WRONG preference, which is training signal
# pointing backwards that will not announce itself later. A correction contrasts: it
# pairs what was said with what was not.
CORRECTION_MARKERS = (
    "that's not what i", "thats not what i", "no i said", "not that", "i meant",
    "you got that wrong", "that's wrong", "thats wrong", "wrong answer",
    "i didn't say", "i did not say", "not what i asked", "i never said",
    "that's incorrect", "no that's not",
)

# "I said X, not Y" is a correction; "I said I would call her" is not. The difference
# is the contrast, so the marker requires one nearby rather than standing alone.
_CONTRAST = ("not", "n't", "instead", "rather")


@dataclass
class Pair:
    prompt: str
    chosen: str
    rejected: str
    source: str
    context: str = ""
    note: str = ""


class Preferences:
    def __init__(self, path: Path | str = DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def add(self, p: Pair) -> int | None:
        if not (p.prompt and p.chosen and p.rejected):
            return None
        if p.chosen.strip() == p.rejected.strip():
            return None
        cur = self.db.execute(
            "INSERT INTO pairs (ts, prompt, chosen, rejected, source, context, note) "
            "VALUES (?,?,?,?,?,?,?)",
            (time.time(), p.prompt[:2000], p.chosen[:4000], p.rejected[:4000],
             p.source, (p.context or "")[:4000], p.note[:300]))
        self.db.commit()
        return int(cur.lastrowid or 0)

    def count(self, source: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM pairs" + (" WHERE source=?" if source else "")
        return self.db.execute(sql, (source,) if source else ()).fetchone()[0]

    def all(self, limit: int = 100_000) -> list[dict]:
        cols = ("prompt", "chosen", "rejected", "source", "context")
        rows = self.db.execute(
            f"SELECT {', '.join(cols)} FROM pairs ORDER BY id LIMIT ?", (limit,)
        ).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def close(self) -> None:
        self.db.close()


def looks_like_correction(text: str) -> bool:
    """Is the person telling Nimbus it got the last answer wrong?

    Deliberately conservative. A false positive stores a pair that teaches the WRONG
    preference, which is worse than missing one - a bad pair is training signal
    pointing the wrong way, and it does not announce itself later.
    """
    t = (text or "").strip().lower()
    if len(t) < 4:
        return False
    if any(t.startswith(m) or f" {m}" in t for m in CORRECTION_MARKERS):
        return True
    # "i said" alone is ambiguous, so it only counts with a contrast nearby.
    i = t.find("i said")
    if i >= 0:
        window = t[i:i + 60]
        return any(c in window for c in _CONTRAST)
    return False


def capture_correction(prefs: Preferences, *, prompt: str, rejected: str,
                       correction: str) -> int | None:
    """Store a live correction as a preference pair.

    `rejected` is what Nimbus said. `correction` is what the person said next, which
    is not itself the ideal answer - it is the instruction for one. Stored as the
    chosen side anyway, and marked, because the pair still carries the signal that
    matters: this response was wrong for this prompt.
    """
    if not looks_like_correction(correction):
        return None
    return prefs.add(Pair(prompt=prompt, chosen=correction.strip(),
                          rejected=rejected.strip(), source="correction",
                          note="captured live; chosen is a correction, not an ideal answer"))


def export_dpo(prefs: Preferences | None = None, *, include_dataset: bool = True,
               limit: int | None = None) -> dict:
    """Write one JSONL that a DPO trainer can read directly.

    Format is the trl/DPOTrainer convention - prompt/chosen/rejected - so training is
    a config away rather than a data-wrangling project.
    """
    from nimbus.dataset import load

    EXPORT.parent.mkdir(parents=True, exist_ok=True)
    counts = {"dataset": 0, "live": 0}
    with EXPORT.open("w", encoding="utf-8") as f:
        if include_dataset:
            for split in ("train", "validation"):
                try:
                    rows = load(split)
                except FileNotFoundError:
                    continue
                for r in rows:
                    if not (r.get("chosen") and r.get("rejected")):
                        continue
                    # The context is part of the prompt, not a separate field: the
                    # preference being taught is "answer THIS from THESE passages",
                    # and a pair stripped of its context teaches something else.
                    ctx = (r.get("context") or "").strip()
                    prompt = (f"Answer only from the passage.\n\nPASSAGE\n{ctx}\n\n"
                              f"QUESTION\n{r['question']}" if ctx else r["question"])
                    f.write(json.dumps({"prompt": prompt, "chosen": r["chosen"],
                                        "rejected": r["rejected"],
                                        "source": r.get("source", "dataset")},
                                       ensure_ascii=False) + "\n")
                    counts["dataset"] += 1
                    if limit and counts["dataset"] >= limit:
                        break
        if prefs:
            for r in prefs.all():
                ctx = (r.get("context") or "").strip()
                prompt = (f"{ctx}\n\n{r['prompt']}" if ctx else r["prompt"])
                f.write(json.dumps({"prompt": prompt, "chosen": r["chosen"],
                                    "rejected": r["rejected"],
                                    "source": r["source"]}, ensure_ascii=False) + "\n")
                counts["live"] += 1
    counts["total"] = counts["dataset"] + counts["live"]
    counts["path"] = str(EXPORT)
    return counts
