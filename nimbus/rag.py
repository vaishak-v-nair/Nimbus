"""RAG — answer from retrieved evidence, or say you cannot. The real hallucination fix.

A dataset cannot make a hosted model hallucinate less; we do not train it. Retrieval
can, because it changes what the model is *asked*: not "what do you know about X" but
"here are three passages, answer only from these, and say so if they do not cover it".

That reframing is the whole mechanism, and it has a second half people skip. Retrieval
that always returns its best three passages will happily return three irrelevant ones,
and a model told to answer from them will oblige. So this refuses:

    if the best passage scores below a floor, the answer is "I don't know"

which is why the corpus was built with 128,129 deliberately UNANSWERABLE rows. Both
halves are measurable against them.

WHY TF-IDF FIRST, AND NOT EMBEDDINGS.

sklearn is already installed; sentence-transformers is a download and a model load.
More importantly, this project's rule is to measure before adding: scripts/eval_rag.py
scores retrieval against gold contexts, so the question "do embeddings actually help
here" gets an answer instead of an assumption. Character n-grams are used alongside
words, which handles the misspellings a speech pipeline produces - "nimbus" and
"nimbes" share n-grams but no tokens.

The interface is deliberately embedding-shaped, so swapping the scorer later touches
one method.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.rag")

# Below this, the corpus does not cover the question and Nimbus must say so rather
# than answer from the nearest thing it found. Tuned on the dataset, not guessed:
# see scripts/eval_rag.py --sweep.
DEFAULT_FLOOR = 0.12


@dataclass
class Passage:
    id: str
    text: str
    meta: dict[str, Any]


@dataclass
class Hit:
    passage: Passage
    score: float


class Retriever:
    """Sparse retrieval over a passage corpus. Built to be replaced, measured first."""

    def __init__(self, *, floor: float = DEFAULT_FLOOR, max_features: int = 200_000) -> None:
        self.floor = floor
        self.max_features = max_features
        self.passages: list[Passage] = []
        self._matrix = None
        self._vec = None

    def add(self, passages: Iterable[Passage]) -> None:
        self.passages.extend(passages)
        self._matrix = None          # invalidate; index is rebuilt lazily

    def build(self) -> None:
        if not self.passages:
            raise ValueError("no passages to index")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack

        texts = [p.text for p in self.passages]
        # Words carry meaning; character n-grams survive mishearing. A speech pipeline
        # produces "nimbes" for "nimbus" - no shared token, plenty of shared n-grams.
        self._vec = (
            TfidfVectorizer(lowercase=True, stop_words="english", sublinear_tf=True,
                            max_features=self.max_features, ngram_range=(1, 2)),
            TfidfVectorizer(lowercase=True, analyzer="char_wb", sublinear_tf=True,
                            max_features=self.max_features, ngram_range=(3, 5)),
        )
        self._matrix = hstack([v.fit_transform(texts) for v in self._vec]).tocsr()
        log.info("indexed %d passages", len(self.passages))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if self._matrix is None:
            self.build()
        from scipy.sparse import hstack
        from sklearn.metrics.pairwise import linear_kernel

        q = hstack([v.transform([query]) for v in self._vec]).tocsr()
        scores = linear_kernel(q, self._matrix).ravel()
        top = scores.argsort()[::-1][:k]
        return [Hit(self.passages[i], float(scores[i])) for i in top if scores[i] > 0]

    # ---------- the part that makes it honest ----------

    def covered(self, hits: list[Hit]) -> bool:
        """Does the corpus actually cover this question?

        Retrieval always returns SOMETHING. Without this check, a question the corpus
        cannot answer produces three irrelevant passages and a model that dutifully
        answers from them - which is hallucination with extra steps and a citation.
        """
        return bool(hits) and hits[0].score >= self.floor


REFUSAL = ("I don't have anything on that.")

PROMPT = """Answer ONLY from the passages below. They are the only source you may use.

If the passages do not contain the answer, say exactly: {refusal}
Do not use anything you know from outside them. Do not guess. Do not fill gaps.
Answer in one or two spoken sentences.

PASSAGES
{passages}

QUESTION
{question}"""


def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(f"[{i+1}] {h.passage.text}" for i, h in enumerate(hits))
    return PROMPT.format(refusal=REFUSAL, passages=passages, question=question)


def corpus_from_dataset(rows: list[dict], *, limit: int | None = None) -> list[Passage]:
    """Turn Nimbus dataset rows into a passage corpus, deduplicated by context.

    The context field IS the passage - that is what makes retrieval scoreable here:
    every row already knows which passage was supposed to be found.
    """
    seen: set[str] = set()
    out: list[Passage] = []
    for r in rows:
        ctx = (r.get("context") or "").strip()
        if len(ctx) < 40:
            continue
        key = ctx[:300]
        if key in seen:
            continue
        seen.add(key)
        out.append(Passage(id=r["id"], text=ctx,
                           meta={"source": r.get("source"), "title":
                                 (r.get("meta") or {}).get("title", "")}))
        if limit and len(out) >= limit:
            break
    return out
