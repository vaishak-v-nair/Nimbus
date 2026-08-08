"""Capability routing — HuggingGPT's idea, with the parts it got wrong fixed.

Nimbus routes by TASK CLASS: chat, command, reason, code, summarize. Four buckets, and
a model per bucket. That is coarse. "Transcribe this file" and "explain this error" are
both `reason`, and they need completely different things.

HuggingGPT (microsoft/JARVIS, MIT) routes by CAPABILITY instead: a controller model
plans the steps, and each step names what it needs — segmentation, transcription,
captioning — which is then satisfied by whatever is best at that one thing. Same insight
one level finer.

WHAT THIS ADDS THAT HUGGINGGPT DOES NOT HAVE.

  LICENCE AS A ROUTING CONSTRAINT. Reviewing 58 repos found three AGPL projects whose
  network clause would oblige Nimbus to publish everything. So a capability carries its
  licence, and an executor that cannot be linked is only ever invoked out-of-process -
  enforced in code rather than remembered. HuggingGPT has no notion of this because it
  never had to sell anything.

  COST AS A ROUTING CONSTRAINT. Every executor declares what it costs. $0-forever means
  a capability with no free executor must be honestly unavailable, not quietly expensive.

  MEASURED, NOT DECLARED. An executor claims a capability; the ledger records whether it
  actually delivered. Same discipline as the routing table, which was fiction until
  traces showed the primary serving 4% of turns.

WHY A REGISTRY AND NOT A MERGE. The obvious reading of "combine 58 repos into one" is to
vendor their code. That fails on contact: AGPL would infect the product, two repos carry
95 and 129 known CVEs, they span four languages, and nobody could maintain the result.
What IS mergeable is the KNOWLEDGE - what each can do, whether it may be linked, and how
to invoke it. That is this file. The code stays in quarantine where it cannot hurt us.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("nimbus.capability")


class Licence(str, Enum):
    """How close this executor is allowed to get.

    PERMISSIVE  MIT / Apache / BSD - may be imported, vendored, shipped
    COPYLEFT    GPL - may be invoked as a separate PROCESS, never linked
    NETWORK     AGPL - copyleft that also triggers on network use. Out-of-process only,
                and even then it is a business decision, not a technical one
    UNLICENSED  no licence = all rights reserved. Read only. Never invoked.
    """

    PERMISSIVE = "permissive"
    COPYLEFT = "copyleft"
    NETWORK = "network"
    UNLICENSED = "unlicensed"

    @property
    def may_link(self) -> bool:
        return self is Licence.PERMISSIVE

    @property
    def may_invoke(self) -> bool:
        """May Nimbus run this AUTOMATICALLY, without a human deciding first?

        UNLICENSED: no. No licence means no grant of any right, including the right to
        use. That is the default, not caution.

        NETWORK (AGPL): no, and this was wrong in the first version. Invoking an AGPL
        program as a subprocess is ordinarily mere aggregation and fine - but whether
        the obligations attach when its functionality is OFFERED AS PART OF A NETWORKED
        SERVICE is genuinely unsettled, and Nimbus is planned as exactly that. "Probably
        fine" is not a thing to default to when the downside is publishing the entire
        product. It stays registered and routable only behind an explicit opt-in, so the
        decision is made by a person once rather than by a router every time.

        COPYLEFT (GPL): yes, out-of-process. GPL triggers on distribution, and shelling
        out to a binary is not distributing it - the same reason every commercial editor
        may call ffmpeg.
        """
        return self in (Licence.PERMISSIVE, Licence.COPYLEFT)


class Kind(str, Enum):
    MODEL = "model"          # a routed LLM call
    TOOL = "tool"            # one of our in-process tools
    LOCAL = "local"          # a local model or binary we control
    EXTERNAL = "external"    # a quarantined third-party repo, out-of-process only


@dataclass(frozen=True)
class Executor:
    """One way of satisfying one capability."""

    name: str
    kind: Kind
    licence: Licence
    cost: str = "free"                # free | free-tier | paid
    ref: str = ""                     # tool name, model id, or quarantine path
    notes: str = ""

    @property
    def usable(self) -> bool:
        """$0-forever and the licence rules, applied before anything is chosen.

        Both checks live here rather than at the call site because a constraint that
        has to be remembered at every call site is a constraint that will be forgotten
        at one of them.

        AGPL executors require NIMBUS_ALLOW_AGPL=1 - a deliberate, logged, one-time
        decision rather than a default. See Licence.may_invoke for why.
        """
        import os

        if self.licence is Licence.NETWORK:
            if os.environ.get("NIMBUS_ALLOW_AGPL") != "1":
                return False
            log.warning("using AGPL executor %s — obligations may attach to the whole "
                        "product if its functionality is offered over a network",
                        self.name)
            return self.cost != "paid"
        if not self.licence.may_invoke:
            return False
        return self.cost != "paid"


@dataclass
class Capability:
    """One thing Nimbus can do, and every way it knows to do it."""

    name: str
    description: str
    executors: list[Executor] = field(default_factory=list)

    def best(self) -> Executor | None:
        """First usable executor, in declared preference order.

        Preference order is authored, not scored, and deliberately so: there is not yet
        enough measurement to rank executors by outcome. When the ledger has enough
        turns per capability, this becomes a lookup instead of a list - and that is the
        same path config/models.yaml took from hand-picked to measured.
        """
        for e in self.executors:
            if e.usable:
                return e
        return None


# ---------------------------------------------------------------------------
# THE CATALOGUE — the "one space" the 58 repos were being asked to become.
#
# Not their code. Their capabilities, with the licence that decides how close each may
# get and the cost that decides whether it may be used at all.

REGISTRY: dict[str, Capability] = {}


def register(cap: Capability) -> Capability:
    REGISTRY[cap.name] = cap
    return cap


def _c(name: str, desc: str, *executors: Executor) -> Capability:
    return register(Capability(name, desc, list(executors)))


# --- things Nimbus already does, expressed as capabilities -------------------
_c("answer_question", "Answer from knowledge or conversation",
   Executor("router:chat", Kind.MODEL, Licence.PERMISSIVE, "free-tier", "task=chat"))

_c("reason_deeply", "Multi-step reasoning, comparison, planning",
   Executor("router:reason", Kind.MODEL, Licence.PERMISSIVE, "free-tier", "task=reason"))

_c("write_code", "Write or explain code",
   Executor("router:code", Kind.MODEL, Licence.PERMISSIVE, "free-tier", "task=code"))

_c("search_web", "Find current information",
   Executor("tool:web_search", Kind.TOOL, Licence.PERMISSIVE, "free", "web_search"))

_c("answer_from_documents", "Answer strictly from retrieved passages",
   Executor("nimbus:rag", Kind.LOCAL, Licence.PERMISSIVE, "free", "nimbus.rag",
            notes="measured 83.5% recall@4; refuses when uncovered"))

_c("transcribe_speech", "Speech to text",
   Executor("faster-whisper", Kind.LOCAL, Licence.PERMISSIVE, "free", "medium.en"))

_c("speak", "Text to speech",
   Executor("piper", Kind.LOCAL, Licence.PERMISSIVE, "free", "en_US-lessac-medium"))

_c("read_vocal_affect", "Hear HOW something was said",
   Executor("emotion2vec", Kind.LOCAL, Licence.PERMISSIVE, "free",
            "iic/emotion2vec_plus_large", notes="MIT; off by default"))

_c("control_computer", "Open apps, media, volume, screenshots",
   Executor("tool:pc", Kind.TOOL, Licence.PERMISSIVE, "free", "pc pack"))

_c("edit_files", "Read and change files in a declared workspace",
   Executor("tool:dev", Kind.TOOL, Licence.PERMISSIVE, "free", "dev pack",
            notes="workspace-bounded; writes are CONFIRM class"))

# --- capabilities the 58 repos supply, that Nimbus does not have -------------
# Every one is EXTERNAL: invoked as a subprocess, never imported. That is what keeps a
# GPL editor and an unmaintained lip-sync model from becoming our problem.
_c("edit_video", "Trim, join, resize, extract audio, grab a frame from a video",
   Executor("moviepy", Kind.EXTERNAL, Licence.PERMISSIVE, "free",
            "quarantine/Zulko__moviepy",
            notes="MIT. EXECUTABLE — nimbus.external.ExternalRunner, own interpreter, "
                  "own process, paths bounded to NIMBUS_MEDIA, typed operations only. "
                  "The model chooses an operation and supplies numbers; it never "
                  "writes code."))

_c("select_clips", "Choose the interesting segments from long footage",
   Executor("funclip", Kind.EXTERNAL, Licence.PERMISSIVE, "free",
            "quarantine/modelscope__FunClip",
            notes="MIT; transcript-driven — edit by selecting text"))

_c("remove_background", "Strip the background from video or images",
   Executor("backgroundremover", Kind.EXTERNAL, Licence.PERMISSIVE, "free",
            "quarantine/nadermx__backgroundremover",
            notes="MIT; ships a .pth — load with weights_only=True"))

_c("caption_video", "Generate and burn in subtitles",
   Executor("auto-subs", Kind.EXTERNAL, Licence.PERMISSIVE, "free",
            "quarantine/tmoroney__auto-subs", notes="MIT"))

_c("scan_dependencies", "Find known CVEs and committed secrets",
   Executor("trivy", Kind.EXTERNAL, Licence.PERMISSIVE, "free", "trivy",
            notes="Apache 2.0; already wired into verify_all"))

# --- declared and DENIED, which is the point of recording them ---------------
# These exist, they are good, and the registry refuses them. Writing the refusal down is
# more useful than omitting them: the next person to find khoj will find this note too.
_c("personal_knowledge_search", "Search personal documents and notes semantically",
   Executor("khoj", Kind.EXTERNAL, Licence.NETWORK, "free",
            "quarantine/khoj-ai__khoj",
            notes="AGPL — network clause would oblige publishing all of Nimbus. "
                  "READ ONLY. Nimbus builds its own; see nimbus/rag.py"))

_c("generate_shorts", "Turn long video into short-form clips",
   Executor("ai-youtube-shorts", Kind.EXTERNAL, Licence.UNLICENSED, "free",
            "quarantine/Anil-matcha__AI-Youtube-Shorts-Generator",
            notes="NO LICENCE despite 4,521 stars — all rights reserved. "
                  "Popularity is not permission."))


def available() -> list[Capability]:
    return [c for c in REGISTRY.values() if c.best() is not None]


def blocked() -> list[tuple[Capability, Executor]]:
    """Capabilities we know how to do but may not. Worth surfacing, not hiding."""
    out = []
    for c in REGISTRY.values():
        if c.best() is None and c.executors:
            out.append((c, c.executors[0]))
    return out


# ---------------------------------------------------------------------------
# Planning: decompose a request into capability steps.

PLANNER_SYSTEM = """Break the user's request into steps, where each step names ONE
capability from the list. Most requests are a single step - do not invent work.

CAPABILITIES
{capabilities}

Rules:
- Use only capability names from the list. If nothing fits, return an empty plan.
- One step per capability needed, in the order they must happen.
- If a later step needs an earlier step's output, say so in "needs".

Reply with ONLY JSON:
{{"steps":[{{"capability":"name","why":"one clause","needs":[]}}]}}"""


def planner_prompt() -> str:
    lines = [f"- {c.name}: {c.description}" for c in available()]
    return PLANNER_SYSTEM.format(capabilities="\n".join(lines))


def parse_plan(text: str) -> list[dict]:
    """Extract the step list, tolerating fences and prose around the JSON."""
    import json
    import re

    if not text:
        return []
    blob = text.strip()
    if "```" in blob:
        m = re.search(r"```(?:json)?\s*(.+?)```", blob, re.S)
        if m:
            blob = m.group(1).strip()
    i = blob.find("{")
    if i < 0:
        return []
    try:
        obj = json.loads(blob[i:])
    except json.JSONDecodeError:
        j = blob.rfind("}")
        try:
            obj = json.loads(blob[i:j + 1])
        except json.JSONDecodeError:
            return []
    steps = obj.get("steps") if isinstance(obj, dict) else obj
    out = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        name = str(s.get("capability", "")).strip()
        # A plan step naming a capability we do not have is dropped, not attempted.
        # A planner hallucinating "book_flight" must not become an attempt to book one.
        if name in REGISTRY and REGISTRY[name].best() is not None:
            out.append({"capability": name, "why": str(s.get("why", ""))[:120],
                        "needs": [str(n) for n in (s.get("needs") or [])]})
    return out


def resolve(plan: list[dict]) -> list[tuple[str, Executor]]:
    """Bind each planned step to the executor that will actually run it."""
    bound = []
    for step in plan:
        cap = REGISTRY.get(step["capability"])
        ex = cap.best() if cap else None
        if ex:
            bound.append((step["capability"], ex))
    return bound
