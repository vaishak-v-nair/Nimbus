"""The Nimbus dataset — four sources, one schema, one file to read for the rest of it.

Vaishak's plan, and it is the right one: define the goal, collect and clean, then
evaluate. Four datasets already sat in E:\\hf_cache in four different shapes; every
future piece of work would otherwise have to learn all four.

---------------------------------------------------------------------------
FIRST, THE HONEST PART, because it changes what this is FOR.

We do not train the models that answer. Nimbus routes to hosted models on free tiers,
and no dataset on this disk changes their weights. So a dataset cannot make Groq
hallucinate less.

What it CAN do, in descending order of value:

  1. MEASURE hallucination. Nimbus currently has no metric for it at all - not one
     number, anywhere. HaluEval and RAGTruth are benchmarks built for exactly this,
     and "is it getting worse" is unanswerable today.
  2. GROUND answers. SQuAD and FEVER are (context, question, answer) triples, which
     is a retrieval corpus with the right answers attached - so RAG can be built AND
     scored rather than built and hoped for.
  3. TRAIN THE LOCAL MODEL. qwen2.5:3b is the $0 floor and the action classifier, and
     it IS ours to fine-tune. HaluEval and RAGTruth give chosen/rejected pairs
     directly, which is DPO data with no labelling work.

The goal, stated so the data can be judged against it:

    Nimbus should answer from evidence when evidence exists, and SAY IT DOES NOT KNOW
    when it does not. Refusing correctly is a success, not a failure.

That is why SQuAD **v2** and FEVER's NOT ENOUGH INFO matter more here than any amount
of ordinary question answering: they are the only parts that contain the right answer
being "I can't tell you".

---------------------------------------------------------------------------
THE SCHEMA

One row, five things that matter:

    question / context      what was asked, and what may be used to answer it
    answer                  the correct answer, or None when there isn't one
    answerable              THE anti-hallucination signal
    chosen / rejected       a faithful response and a hallucinated one, where a
                            source provides both - ready for DPO
"""

from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
HF_CACHE = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
OUT_DIR = ROOT / "data" / "nimbus_dataset"

log = logging.getLogger("nimbus.dataset")

SCHEMA_VERSION = 1


@dataclass
class Row:
    id: str
    source: str                  # squad_v2 | fever | ragtruth | halueval
    split: str                   # train | validation | test
    kind: str                    # grounded_qa | claim_verification | preference
    question: str = ""
    context: str = ""
    answer: str | None = None    # None means: correctly unanswerable
    answerable: bool = True
    chosen: str | None = None    # faithful response
    rejected: str | None = None  # hallucinated response
    label: str | None = None     # SUPPORTS | REFUTES | NOT ENOUGH INFO
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reading. pyarrow directly rather than `datasets`, because the arrow files are
# already on disk and the extra dependency buys nothing but a download.

def _read_arrow(path: Path):
    import pyarrow as pa

    with pa.memory_map(str(path), "rb") as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            src.seek(0)
            return pa.ipc.open_file(src).read_all()


def find(pattern: str) -> list[Path]:
    return sorted(HF_CACHE.rglob(pattern))


def _split_of(name: str) -> str:
    n = name.lower()
    for s in ("validation", "valid", "test", "train"):
        if s in n:
            return "validation" if s in ("valid", "validation") else s
    return "train"


def _clean(s: Any, limit: int = 4000) -> str:
    """Whitespace-normalised and length-capped.

    The cap is not cosmetic: a 40,000-character context cannot fit in a prompt, so a
    row carrying one is a row that can never be used. Better to hold what is usable.
    """
    if s is None:
        return ""
    return " ".join(str(s).split())[:limit]


# ---------------------------------------------------------------------------
# One adapter per source. Each knows exactly one shape.

def squad_v2() -> Iterator[Row]:
    """Context + question + answer, and 43k questions that CANNOT be answered from it.

    The unanswerable half is the valuable half. A model that answers everything is
    indistinguishable from a model that makes things up.
    """
    for p in find("squad_v2-*.arrow"):
        split = _split_of(p.name)
        t = _read_arrow(p)
        for r in t.to_pylist():
            texts = (r.get("answers") or {}).get("text") or []
            yield Row(
                id=f"squad_v2:{r.get('id')}", source="squad_v2", split=split,
                kind="grounded_qa",
                question=_clean(r.get("question"), 500),
                context=_clean(r.get("context")),
                answer=_clean(texts[0], 500) if texts else None,
                answerable=bool(texts),
                meta={"title": _clean(r.get("title"), 120)},
            )


def fever() -> Iterator[Row]:
    """Claim + gold evidence + verdict, including NOT ENOUGH INFO.

    Mapped onto the same shape as QA on purpose: "is this claim supported by this
    evidence" and "can this question be answered from this passage" are the same
    question wearing different clothes, and Nimbus needs one answer to both.
    """
    for p in find("fever_gold_evidence-*.arrow"):
        split = _split_of(p.name)
        t = _read_arrow(p)
        for r in t.to_pylist():
            ev = r.get("evidence") or []
            passages = []
            for item in ev:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    passages.append(str(item[2]))
                elif isinstance(item, str):
                    passages.append(item)
            label = _clean(r.get("label"), 40) or None
            yield Row(
                id=f"fever:{r.get('id')}", source="fever", split=split,
                kind="claim_verification",
                question=_clean(r.get("claim"), 500),
                context=_clean(" ".join(passages)),
                answer=label if label in ("SUPPORTS", "REFUTES") else None,
                answerable=label in ("SUPPORTS", "REFUTES"),
                label=label,
                meta={"verifiable": _clean(r.get("verifiable"), 40)},
            )


def halueval() -> Iterator[Row]:
    """A right answer and a hallucinated one, side by side. DPO data, pre-labelled."""
    for p in find("halu_eval-*.arrow"):
        t = _read_arrow(p)
        cols = set(t.schema.names)
        for i, r in enumerate(t.to_pylist()):
            right = _clean(r.get("right_answer"), 1500)
            wrong = _clean(r.get("hallucinated_answer"), 1500)
            if not right or not wrong:
                continue
            yield Row(
                id=f"halueval:{i}", source="halueval", split="train",
                kind="preference",
                question=_clean(r.get("question") or r.get("query"), 500),
                context=_clean(r.get("knowledge") or r.get("context") or ""),
                answer=right, answerable=True,
                chosen=right, rejected=wrong,
                meta={"cols": sorted(cols)[:8]},
            )


def ragtruth() -> Iterator[Row]:
    """Real model outputs over real contexts, labelled where they hallucinated.

    `hallucination_labels` non-empty means the output contains a span unsupported by
    the context. That is the closest thing on this disk to Nimbus's actual failure
    mode: not a wrong fact from nowhere, but a plausible sentence about a document
    that the document does not support.
    """
    # RAGTruth runs SEVERAL models over the SAME prompt and labels each output. So a
    # preference pair is not one row - it is two rows that share a prompt, one
    # hallucinated and one not. The first version of this emitted chosen OR rejected
    # per row and the cleaner then correctly threw away 14,912 of 17,790 as incomplete
    # pairs. The data was never incomplete; the adapter was reading it one row at a
    # time when its value is in the grouping.
    #
    # This is the closest thing on disk to Nimbus's real failure mode: not a wrong fact
    # from nowhere, but a plausible sentence about a document the document does not
    # support - and here the SAME question has both a faithful and an unfaithful answer,
    # which is what makes it teachable.
    for p in find("rag_truth-processed-*.arrow"):
        split = _split_of(p.name)
        t = _read_arrow(p)
        groups: dict[tuple[str, str], dict[str, list[str]]] = {}
        for r in t.to_pylist():
            out = _clean(r.get("output"), 2000)
            if not out:
                continue
            labels = r.get("hallucination_labels") or r.get("hallucination_labels_processed")
            bad = bool(labels) and str(labels) not in ("[]", "None", "")
            key = (_clean(r.get("query"), 500), _clean(r.get("context")))
            g = groups.setdefault(key, {"good": [], "bad": [], "meta": []})
            g["bad" if bad else "good"].append(out)
            g["meta"].append(_clean(r.get("task_type"), 40))

        for i, ((query, context), g) in enumerate(groups.items()):
            if not query or not context:
                continue
            if g["good"] and g["bad"]:
                # A real pair: same prompt, same context, one faithful, one not.
                yield Row(
                    id=f"ragtruth:{split}:{i}:pair", source="ragtruth", split=split,
                    kind="preference", question=query, context=context,
                    answer=g["good"][0], answerable=True,
                    chosen=g["good"][0], rejected=g["bad"][0],
                    meta={"task_type": g["meta"][0] if g["meta"] else "",
                          "n_good": len(g["good"]), "n_bad": len(g["bad"])},
                )
            elif g["good"]:
                # No hallucinated counterpart, but still a grounded answer worth having.
                yield Row(
                    id=f"ragtruth:{split}:{i}:ok", source="ragtruth", split=split,
                    kind="grounded_qa", question=query, context=context,
                    answer=g["good"][0], answerable=True,
                    meta={"task_type": g["meta"][0] if g["meta"] else ""},
                )


SOURCES = {"squad_v2": squad_v2, "fever": fever,
           "halueval": halueval, "ragtruth": ragtruth}


# ---------------------------------------------------------------------------
# Cleaning, and it is not cosmetic.

def is_usable(r: Row) -> tuple[bool, str]:
    """Reject rows that cannot teach or test anything. Returns (ok, why-not).

    Every rule here removes a row that would silently corrupt a measurement rather
    than one that merely looks untidy.
    """
    if not r.question:
        return False, "no question"
    if r.kind in ("grounded_qa", "claim_verification") and not r.context:
        # Without context there is nothing to be grounded IN, so the row cannot
        # distinguish a grounded answer from a recalled one - which is the only
        # distinction this dataset exists to make.
        return False, "no context"
    if r.kind == "preference" and not (r.chosen and r.rejected):
        return False, "incomplete preference pair"
    if r.chosen and r.rejected and r.chosen.strip() == r.rejected.strip():
        return False, "chosen equals rejected"
    if r.answerable and r.kind == "grounded_qa" and not r.answer:
        return False, "answerable but no answer"
    if len(r.question) < 8:
        return False, "question too short"
    return True, ""


def build(limit_per_source: int | None = None, seed: int = 7) -> dict:
    """Read every source, clean, deduplicate, and write one JSONL per split."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen: set[str] = set()
    stats: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "sources": {},
                             "dropped": {}, "splits": {}}
    writers: dict[str, Any] = {}

    try:
        for name, fn in SOURCES.items():
            kept = dropped = 0
            reasons: dict[str, int] = {}
            for i, row in enumerate(fn()):
                if limit_per_source and kept >= limit_per_source:
                    break
                ok, why = is_usable(row)
                if not ok:
                    dropped += 1
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                # Deduplicate on question+context: SQuAD asks several questions per
                # passage and FEVER repeats evidence, so an undeduplicated corpus
                # over-weights whatever happens to be verbose.
                key = f"{row.question[:200]}|{row.context[:200]}"
                if key in seen:
                    dropped += 1
                    reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                    continue
                seen.add(key)

                split = row.split
                if split not in writers:
                    writers[split] = (OUT_DIR / f"{split}.jsonl").open(
                        "w", encoding="utf-8")
                writers[split].write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
                stats["splits"][split] = stats["splits"].get(split, 0) + 1
                # Counted HERE, while writing. The first version counted by loading the
                # first 200k lines back, which reported ZERO preference pairs simply
                # because HaluEval is written after SQuAD and FEVER - a statistic about
                # file ordering, presented as a statistic about the data.
                if not row.answerable:
                    stats["unanswerable"] = stats.get("unanswerable", 0) + 1
                if row.chosen and row.rejected:
                    stats["preference_pairs"] = stats.get("preference_pairs", 0) + 1
                kept += 1
            stats["sources"][name] = kept
            stats["dropped"][name] = {"total": dropped, "why": reasons}
            log.info("%s: kept %d, dropped %d", name, kept, dropped)
    finally:
        for w in writers.values():
            w.close()

    stats["total"] = sum(stats["splits"].values())
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def load(split: str = "train", limit: int | None = None) -> list[dict]:
    p = OUT_DIR / f"{split}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} — run scripts/build_dataset.py first")
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out
