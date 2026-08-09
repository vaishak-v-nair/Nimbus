"""The brain folder — Nimbus's own knowledge, readable by Obsidian, searchable by voice.

`brain/` in the project root is an ordinary folder of markdown. That is the entire
trick: Obsidian can open it as a vault, a person can drop anything into it, git
ignores it (personal knowledge is Class L), and Nimbus indexes it with the same
retrieval that already proved itself on the eval corpus (recall@4 83.5%, refusal
floor measured, scripts/eval_rag.py).

It also reaches OUTWARD, read-only: if the Second Brain vault exists on this
machine, its notes are indexed too. Asked "what do I know about X", Nimbus answers
from everything written down - project brain plus personal vault - or says plainly
that nothing covers it. The refusal floor matters more here than anywhere: this is
the person's OWN knowledge, and inventing an answer inside it would be gaslighting
with a citation.

Class L, throughout. Retrieved text is spoken directly (LOCAL_ONLY in the agent)
and never re-enters a hosted prompt.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from .rag import Passage, Retriever

ROOT = Path(__file__).resolve().parents[1]
BRAIN = ROOT / "brain"
log = logging.getLogger("nimbus.brain")

# Read-only outward reach. Extra roots come from the environment so a different
# machine (or none) changes configuration, not code.
_DEFAULT_EXTRA = r"E:\Second Brain"


def _roots() -> list[Path]:
    roots = [BRAIN]
    extra = os.environ.get("NIMBUS_BRAIN_EXTRA", _DEFAULT_EXTRA)
    for raw in extra.split(";"):
        p = Path(raw.strip())
        if raw.strip() and p.is_dir():
            roots.append(p)
    return roots


def _chunks(text: str, *, size: int = 700) -> list[str]:
    """Paragraph-preserving chunks. Sentences belong together; walls of text don't."""
    out, buf = [], ""
    for para in text.split("\n\n"):
        if len(buf) + len(para) > size and buf:
            out.append(buf.strip())
            buf = ""
        buf += para + "\n\n"
    if buf.strip():
        out.append(buf.strip())
    return out


class Brain:
    """Lazy, cached, and rebuilt when the folder changes - not per question."""

    def __init__(self) -> None:
        self._retriever: Retriever | None = None
        self._stamp: float = 0.0
        self._files = 0

    def _newest_mtime(self) -> float:
        newest = 0.0
        for root in _roots():
            for p in root.rglob("*.md"):
                try:
                    newest = max(newest, p.stat().st_mtime)
                except OSError:
                    continue
        return newest

    def _index(self) -> Retriever | None:
        stamp = self._newest_mtime()
        if self._retriever is not None and stamp <= self._stamp:
            return self._retriever
        t0 = time.perf_counter()
        passages: list[Passage] = []
        files = 0
        for root in _roots():
            for p in sorted(root.rglob("*.md")):
                # .obsidian and friends carry config, not knowledge.
                if any(part.startswith(".") for part in p.relative_to(root).parts):
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                files += 1
                for i, chunk in enumerate(_chunks(text)):
                    passages.append(Passage(
                        id=f"{p}:{i}", text=chunk,
                        meta={"source": p.stem, "path": str(p)}))
        if not passages:
            return None
        r = Retriever()
        r.add(passages)
        r.build()
        self._retriever, self._stamp, self._files = r, stamp, files
        log.info("brain indexed: %d files, %d passages in %.1fs",
                 files, len(passages), time.perf_counter() - t0)
        return r

    def ask(self, query: str, k: int = 3) -> list[dict]:
        """Best covering passages, or [] - and [] MEANS 'nothing covers this',
        which the caller must say instead of improvising."""
        r = self._index()
        if r is None:
            return []
        hits = r.search(query, k=k)
        if not r.covered(hits):
            return []
        return [{"note": h.passage.meta["source"],
                 "text": h.passage.text[:400],
                 "score": round(h.score, 3)} for h in hits]


_brain: Brain | None = None


def brain() -> Brain:
    global _brain
    if _brain is None:
        _brain = Brain()
    return _brain
