"""Persistent memory — the difference between software and someone.

The agent already remembers within a conversation. Close the process and it forgets you
exist, which is the single largest gap between Nimbus and something that feels like a
relationship: every session starts as a stranger.

Three ideas, all local, all free:

  FACTS      Durable things about the person. "I'm vegetarian." "My bank is HDFC."
             "Call me Vaish." Stored once, recalled forever.
  EPISODES   What happened, with a date. "Asked about GPU pricing (2026-08-01)."
  RECALL     Before each turn, the utterance is searched against memory and anything
             relevant is put in front of the model. This is what the research means by
             "notices patterns and adapts without manual prompting" - the person never
             types "remember that", it simply knows.

SQLite with FTS5, no embeddings. The design doc's decision stands: full-text first,
vectors only if recall measurably fails (>=15% miss over 100 labelled attempts). FTS5
costs nothing, needs no model, and survives a laptop closing mid-sentence.

PRIVACY: this is Class L data. The store never leaves the machine. The few lines relevant
to the current utterance DO go with it to the online model, unless the person turned that
off (NIMBUS_SHARE_MEMORY=0, see agent.shares_memory).
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "memory.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    kind     TEXT NOT NULL,          -- fact | episode | preference
    text     TEXT NOT NULL,
    created  REAL NOT NULL,
    last_hit REAL,
    hits     INTEGER NOT NULL DEFAULT 0,
    source   TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(text, content='memories', content_rowid='id');

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

-- Every recall that returned nothing useful, so the FTS5-vs-embeddings decision is
-- settled by data rather than by feel (design doc, decision #6).
CREATE TABLE IF NOT EXISTS recall_log (
    ts REAL NOT NULL, query TEXT, hits INTEGER
);
"""

# Patterns that mean "this is worth keeping". Deliberately rules, not an LLM call:
# extracting memories with a model would double the cost of every single turn, and
# these catch the explicit cases, which are the ones people expect to be remembered.
# Words a name capture must never accept. Mishearings put "my" and "son" here as
# names; the list is small on purpose - it only needs the function words a garbled
# "call me X" plausibly captures, not a dictionary.
_NOT_NAMES = {
    "my", "me", "you", "son", "sir", "madam", "mom", "dad", "a", "an", "the",
    "it", "that", "this", "he", "she", "they", "him", "her", "them", "your",
    "please", "now", "later", "anything", "something", "nothing", "whatever",
}

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fact", re.compile(r"\b(?:remember|don'?t forget|keep in mind)\s+(?:that\s+)?(.{4,160})", re.I)),
    ("fact", re.compile(r"\bmy\s+(\w[\w\s]{2,40}?)\s+is\s+(.{2,80})", re.I)),
    ("fact", re.compile(r"\bcall me\s+(\w{2,30})", re.I)),
    ("fact", re.compile(r"\bi(?:'m| am)\s+(?:a\s+|an\s+)?((?:vegetarian|vegan|allergic|diabetic|left-handed)\b.{0,60})", re.I)),
    ("preference", re.compile(r"\bi\s+(?:prefer|like|love|hate|can'?t stand|always|never)\s+(.{3,100})", re.I)),
]

# HOW SOMEONE IS TODAY, which is not the same as who they are.
#
# From a real conversation on 2026-08-03: "I'm not feeling relaxed, I'm having fever.
# My girlfriend broke up with me." Nimbus stored NOTHING - the fact patterns above only
# match vegetarian, vegan, allergic, diabetic and left-handed. So the next morning it
# had no idea anything had happened, which is not what being known feels like.
#
# These are stored as `state`: dated, and EXPIRING. A fever is true on Tuesday and
# false on Friday, and a fact store that cannot forget would have Nimbus asking about
# a breakup for the rest of the person's life. STATE_TTL_DAYS is why they are a
# separate kind rather than more facts.
_STATES: list[re.Pattern[str]] = [
    re.compile(r"\bi(?:'m| am| ve| have| had)?\s*(?:got\s+|having\s+|running\s+)?"
               r"(a\s+)?(fever|temperature|flu|cold|migraine|headache|covid)\b", re.I),
    re.compile(r"\bi(?:'m| am)\s+(?:feeling\s+)?"
               r"(unwell|ill|sick|exhausted|drained|burnt out|burned out|"
               r"overwhelmed|stressed|anxious|upset|heartbroken|devastated)\b", re.I),
    re.compile(r"\bi\s+(?:don'?t|do not)\s+feel\s+(well|good|great|okay|ok)\b", re.I),
    re.compile(r"\b(?:my\s+)?(girlfriend|boyfriend|partner|wife|husband)\s+"
               r"(?:just\s+)?(broke up with me|left me|and i (?:broke up|split))", re.I),
    re.compile(r"\bi\s+(?:just\s+)?(?:got\s+)?(fired|laid off|dumped|rejected)\b", re.I),
    re.compile(r"\bi\s+(?:didn'?t|did not|couldn'?t|could not)\s+sleep\b", re.I),
]
STATE_TTL_DAYS = 3.0

# NEGATION KILLS A CAPTURE. He had to correct Nimbus out loud - "Before I told you that
# I am NOT feeling well, NOT that I am feeling relaxed" - because the negation was being
# dropped somewhere between hearing and understanding. Whatever the model does with it,
# the memory store must never turn "I don't like X" into "they like X": a wrong fact
# outlives the conversation that produced it and is repeated with total confidence.
_NEGATION = re.compile(
    r"\b(?:not|never|no longer|isn'?t|aren'?t|wasn'?t|don'?t|doesn'?t|didn'?t|"
    r"can'?t|cannot|won'?t|wouldn'?t|stopped|quit)\b", re.I)

# Episodes worth nothing. "2026-08-01: asking about time is it" was recalled FORTY-ONE
# times, crowding real memories out of a four-slot context window on every turn. An
# episode has to be worth the tokens it costs to carry.
# Quotes are stripped first: the real store holds `asking "what time is it"` with the
# quotation marks intact, and a pattern anchored at ^ never sees past them.
_TRIVIAL_EPISODE = re.compile(
    r"^(?:asking\s+)?(?:about\s+)?(?:what(?:'s| is)?\s+)?(?:the\s+)?"
    r"(time|date|day|weather(\s+in\s+\w+)?|clock)\b[\s\w']*$", re.I)


def _episode_is_trivial(summary: str) -> bool:
    s = (summary or "").strip().strip('"“”‘’\' ')
    s = re.sub(r'^(asking|about)\s+', "", s, flags=re.I).strip('"“”\' ')
    return bool(_TRIVIAL_EPISODE.match(s))

_STOP = re.compile(r"[^\w\s]")


@dataclass
class Memory_:
    id: int
    kind: str
    text: str
    created: float
    hits: int


class Memory:
    def __init__(self, path: Path | str = DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---------- writing ----------

    def remember(self, text: str, *, kind: str = "fact", source: str = "user") -> int | None:
        text = " ".join((text or "").split())
        if len(text) < 3:
            return None
        # Cheap dedup: an assistant that says "I'll remember that" three times about the
        # same fact sounds broken, not attentive.
        existing = self.db.execute(
            "SELECT id FROM memories WHERE lower(text)=lower(?)", (text,)
        ).fetchone()
        if existing:
            return existing[0]
        cur = self.db.execute(
            "INSERT INTO memories (kind, text, created, source) VALUES (?,?,?,?)",
            (kind, text, time.time(), source),
        )
        self.db.commit()
        return cur.lastrowid

    @staticmethod
    def _negated(utterance: str, span: tuple[int, int]) -> bool:
        """Is there a negation attached to this match?

        Checked over the clause the match sits in, not the whole utterance: in
        "I'm not feeling well, I'm having fever" the fever is real and the negation
        belongs to the other half. Splitting on commas and conjunctions keeps one
        clause's "not" from cancelling the next clause's statement.
        """
        start = utterance.rfind(",", 0, span[0]) + 1
        for sep in (" and ", " but ", " so ", ". "):
            i = utterance.rfind(sep, 0, span[0])
            if i + len(sep) > start:
                start = i + len(sep)
        return bool(_NEGATION.search(utterance[start:span[0]]))

    def observe(self, utterance: str) -> list[str]:
        """Extract anything worth keeping from something the person just said."""
        # NOTHING A MICROPHONE HALLUCINATED MAY CRYSTALLISE INTO MEMORY. The phantom
        # filter guarded the live loop, and this path trusted its caller - so a
        # Whisper invention on near-silence ("I love you. I love you. I love you
        # too.") was stored as a PREFERENCE, permanent, recalled into prompts, and
        # eventually spoken back. Garbage that expires is noise; garbage that
        # persists is a false biography. Memory does its own gate-keeping now,
        # whoever the caller is.
        from .listen import is_phantom

        if is_phantom(utterance or ""):
            return []
        kept: list[str] = []
        text = utterance or ""

        # How they are TODAY. Dated and expiring - see _STATES.
        for pat in _STATES:
            for m in pat.finditer(text):
                if self._negated(text, m.span()):
                    continue
                phrase = " ".join(m.group(0).split()).strip(" .,!?")
                piece = f"{datetime.now():%Y-%m-%d}: they said \"{phrase}\""
                if self.remember(piece, kind="state", source="user"):
                    kept.append(piece)

        for kind, pat in _PATTERNS:
            for m in pat.finditer(text):
                # A wrong fact outlives the conversation that produced it.
                if self._negated(text, m.span()):
                    continue
                groups = [g.strip(" .,!?") for g in m.groups() if g]
                if not groups:
                    continue
                # Store a READABLE SENTENCE, not a fragment. The first version joined
                # capture groups, so "my bank is HDFC" became "their bank HDFC" - and the
                # model could not read that as a statement, answering "I cannot find the
                # bank you use" while the fact sat right there in its context.
                if pat.pattern.startswith(r"\bmy\s"):
                    piece = f"their {groups[0]} is {groups[1]}" if len(groups) > 1 else f"their {groups[0]}"
                elif pat.pattern.startswith(r"\bcall me"):
                    # A NAME is an identity claim, and mishearings produced "their
                    # name is my" and "their name is son" - junk that then competed
                    # with the real name in every lookup. A name capture must look
                    # like a name: not a bare function word, not one letter.
                    cand = groups[0].strip()
                    if len(cand) < 2 or cand.lower() in _NOT_NAMES:
                        continue
                    piece = f"their name is {cand}"
                elif pat.pattern.startswith(r"\bi(?:'m| am)"):
                    piece = f"they are {groups[0]}"
                elif kind == "preference":
                    piece = "they " + m.group(0).strip().lstrip("iI").strip()
                else:
                    piece = groups[0]
                piece = " ".join(piece.split())
                if self.remember(piece, kind=kind):
                    kept.append(piece)
        return kept

    def add_episode(self, summary: str) -> bool:
        """Store a session summary, unless it is worth nothing.

        "asking about time is it" was stored and then RECALLED 41 TIMES, crowding real
        memories out of a four-slot context on every turn. Asking the time is not an
        event in someone's life; it is the assistant working. An episode must earn the
        tokens it costs to carry, so the trivial ones are dropped at the door rather
        than filtered later.
        """
        s = (summary or "").strip()
        if len(s) < 12 or _episode_is_trivial(s):
            return False
        return bool(self.remember(f"{datetime.now():%Y-%m-%d}: {s}",
                                  kind="episode", source="session"))

    def recent_states(self, days: float = STATE_TTL_DAYS) -> list[Memory_]:
        """How they have been lately. Expires, deliberately.

        A fever is true on Tuesday and false on Friday. Carrying it forever would have
        Nimbus asking about a breakup for the rest of someone's life, which is the
        opposite of being known well.
        """
        since = time.time() - days * 86_400
        return [Memory_(*r) for r in self.db.execute(
            "SELECT id, kind, text, created, hits FROM memories "
            "WHERE kind='state' AND created > ? ORDER BY created DESC LIMIT 6",
            (since,)).fetchall()]

    def last_episode(self) -> Memory_ | None:
        row = self.db.execute(
            "SELECT id, kind, text, created, hits FROM memories WHERE kind='episode' "
            "ORDER BY created DESC LIMIT 1").fetchone()
        return Memory_(*row) if row else None

    def name(self) -> str | None:
        row = self.db.execute(
            "SELECT text FROM memories WHERE kind='fact' AND lower(text) LIKE 'their name is %' "
            "ORDER BY created DESC LIMIT 1").fetchone()
        return row[0].split("is", 1)[1].strip() if row else None

    # ---------- pattern noticing (the skill-forge seed) ----------

    def note_action(self, tool: str, args: dict) -> int:
        """Count how often a specific action is repeated.

        This is the seed of the skill forge: an assistant that notices "you've done this
        three times" and offers to learn it turns repetition into capability. Counting is
        local, free, and needs no model.
        """
        key = f"{tool}:{sorted(args.items())!r}"[:200]
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS action_counts ("
            "key TEXT PRIMARY KEY, tool TEXT, n INTEGER NOT NULL DEFAULT 0, last REAL)")
        self.db.execute(
            "INSERT INTO action_counts (key, tool, n, last) VALUES (?,?,1,?) "
            "ON CONFLICT(key) DO UPDATE SET n = n + 1, last = excluded.last",
            (key, tool, time.time()))
        self.db.commit()
        return self.db.execute("SELECT n FROM action_counts WHERE key=?", (key,)).fetchone()[0]

    # ---------- reading ----------

    def recall(self, query: str, limit: int = 4) -> list[Memory_]:
        terms = [w for w in _STOP.sub(" ", query or "").split() if len(w) > 2]
        if not terms:
            return []
        # OR the terms: a spoken sentence rarely matches memory word-for-word, and an
        # AND query on "what's my bank again" finds nothing at all.
        match = " OR ".join(terms[:8])
        try:
            rows = self.db.execute(
                "SELECT m.id, m.kind, m.text, m.created, m.hits FROM memories_fts f "
                "JOIN memories m ON m.id = f.rowid WHERE memories_fts MATCH ? "
                "ORDER BY bm25(memories_fts) LIMIT ?", (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        self.db.execute("INSERT INTO recall_log (ts, query, hits) VALUES (?,?,?)",
                        (time.time(), query[:120], len(rows)))
        for r in rows:
            self.db.execute(
                "UPDATE memories SET hits = hits + 1, last_hit = ? WHERE id = ?",
                (time.time(), r[0]))
        self.db.commit()
        return [Memory_(*r) for r in rows]

    def core_facts(self, limit: int = 20) -> list[Memory_]:
        """Durable identity: name, diet, allergies, standing preferences.

        These are ALWAYS injected, never searched. Full-text search matches words, not
        meaning - "suggest dinner" shares no word with "they are vegetarian", so search
        misses exactly the recall that matters most. A person has perhaps twenty such
        facts; carrying all of them costs ~100 tokens and beats any retrieval.
        """
        return [Memory_(*r) for r in self.db.execute(
            "SELECT id, kind, text, created, hits FROM memories "
            "WHERE kind IN ('fact','preference') ORDER BY hits DESC, created DESC LIMIT ?",
            (limit,)).fetchall()]

    def context_for(self, utterance: str, limit: int = 4) -> str:
        """What to put in front of the model for THIS utterance.

        Two tiers, because they fail differently:
          core facts  always present, no query needed  (solves the semantic gap)
          episodes    searched, since there are many and most are irrelevant
        """
        core = self.core_facts()
        states = self.recent_states()
        known = {c.id for c in core} | {s.id for s in states}
        hits = [m for m in self.recall(utterance, limit=limit) if m.id not in known]
        if not core and not hits and not states:
            return ""

        parts = []
        if core:
            parts.append(
                "IDENTITY: YOU are Nimbus. That is your name and it never changes. The "
                "facts below are about the OTHER PERSON in this conversation - the human "
                "you are speaking to. They are not autobiography. Asked your own name, "
                "the answer is always Nimbus; asked THEIR name, use the list.\n"
                "ESTABLISHED FACTS about the human you are speaking to. These are true "
                "and you ALREADY KNOW them.\n"
                "ANSWER FROM THIS LIST DIRECTLY. Do NOT call a tool for anything listed "
                "here - look_up and web_search are for the world, not for this person. "
                "Asked which bank they use, say the bank; do not search Wikipedia for it.\n"
                "Never say you do not know something listed here, and never announce that "
                "you are recalling:\n"
                + "\n".join(f"- {m.text}" for m in core))
        if states:
            # Held separately from facts because they are TEMPORARY and because the
            # right use of them is restraint. He told Nimbus he had a fever and that
            # his girlfriend had left, and Nimbus carried on as though nothing had been
            # said. The fix is not sympathy on demand - it is knowing, and letting that
            # show in what you do NOT do: no cheerfulness, no piling on suggestions,
            # and if he raises it, an answer that already has the context.
            parts.append(
                "RECENTLY, they mentioned the following about themselves. This is "
                "TEMPORARY, not part of who they are, and it may already have passed.\n"
                "Do NOT bring it up unprompted, do NOT open with it, and NEVER offer "
                "medical advice or a diagnosis. Let it change your manner, not your "
                "words: be brief, skip the cheerfulness, and do not stack up "
                "suggestions. If they raise it, you already know:\n"
                + "\n".join(f"- {m.text}" for m in states))
        if hits:
            parts.append("Possibly relevant from earlier:\n"
                         + "\n".join(f"- {m.text}" for m in hits))
        return "\n\n".join(parts)

    # ---------- maintenance ----------

    def forget(self, memory_id: int) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.db.commit()
        return cur.rowcount > 0

    def all(self, kind: str | None = None, limit: int = 50) -> list[Memory_]:
        sql = "SELECT id, kind, text, created, hits FROM memories"
        args: tuple = ()
        if kind:
            sql += " WHERE kind = ?"
            args = (kind,)
        sql += " ORDER BY created DESC LIMIT ?"
        return [Memory_(*r) for r in self.db.execute(sql, args + (limit,)).fetchall()]

    def miss_rate(self) -> tuple[int, int]:
        """(misses, total) recalls. Feeds the FTS5-vs-embeddings trip-wire: revisit
        embeddings only if >=15% of recalls return nothing over 100 attempts."""
        row = self.db.execute(
            "SELECT SUM(CASE WHEN hits = 0 THEN 1 ELSE 0 END), COUNT(*) FROM recall_log"
        ).fetchone()
        return (row[0] or 0, row[1] or 0)
