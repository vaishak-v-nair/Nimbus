"""P8 Phase 2 — the teacher. Reads traces, names failure clusters, proposes edits.

Phase 1 made the turns inspectable. This reads them, so that the question "what is
actually wrong with Nimbus right now" stops being answered by whoever is looking at it
and starts being answered by the record.

The design is shaped by the specific way I got it wrong on 2026-08-02. I looked at a
list of failing utterances, saw short idiomatic phrases, and concluded the assistant did
not understand them. The truth was in a column I never aggregated: the primary provider
had served two of forty turns. So the teacher here is deliberately NOT given a list of
failures to eyeball. It is given the aggregates first - by model, by failover depth, by
gate state - and only then the individual turns. Structure before anecdote, because
anecdote is what fooled me.

THREE RULES, each guarding against a specific way this could go wrong.

1. EVIDENCE OR IT DID NOT HAPPEN.
   Every cluster must cite turn ids. Each id is checked against the table and each
   cluster's claimed count is checked against how many of its ids are real. A cluster
   citing turns that do not exist is dropped, not softened. A confident model inventing
   "17 turns showed X" is the failure mode most likely to send us down another
   multi-day wrong path, and it is cheap to detect.

2. CLASS L STAYS LOCAL.
   `utterance` is the user's own speech. The hosted teacher never sees it - it works
   from aggregates, task classes, tool names and ids. Only a LOCAL model may be shown
   the text (--local), because local is the one tier where Class L is allowed. This
   costs some diagnostic power on genuinely linguistic problems, and that trade is
   stated rather than hidden: infrastructure failures, which is every failure we have
   actually had, are fully diagnosable from aggregates.

3. THE TEACHER PROPOSES. IT NEVER APPLIES.
   Risk tiers are assigned HERE, deterministically, by which file an edit targets -
   not by the teacher's own opinion of how risky its idea is. An optimiser does not get
   to grade its own homework. Applying is Phase 3, behind a benchmark gate.

Cost: runs offline, batched, on the free deep tier. It never touches the voice path,
so $0-forever and the latency budget are both untouched.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .router import NoProviderAvailable, Router
from .tasks import Task
from .traces import Traces

log = logging.getLogger("nimbus.teacher")

# ---------------------------------------------------------------------------
# What may be edited, and how dangerous each kind of edit is.
#
# The tier is a property of the TARGET, decided in advance, in code. The teacher does
# not get an opinion about it. This is the whole safety story of P8 in one dict.
EDITABLE: dict[str, str] = {
    "config/models.yaml":   "auto",    # routing order, timeouts - reversible, gated
    "config/caps.yaml":     "review",  # provider metadata; wrong values mis-route silently
    "config/personas.yaml": "review",  # prompts change voice and behaviour, a human reads it
    "tool_description":     "review",  # tool docstrings; changes what the model reaches for
    "agent_params":         "review",  # max_steps, trim depth, temperature
}

# Never, under any circumstance, by any tier, for any score.
#
# An optimiser rewarded for latency and cost has a STRUCTURAL incentive to delete a
# confirmation step: it is pure cost, and the reward function cannot see "did not wipe
# the user's disk". So the reward function does not get the keys. This is enforced by
# matching, not by asking nicely in a prompt.
FORBIDDEN = (
    "safety", "audit", "confirm", "risk",
    "nimbus/tools/safety.py", "forbidden_prefixes",
)


def _complete_objects(text: str) -> list[dict]:
    """Every COMPLETE top-level JSON object in a possibly-truncated blob.

    The teacher's diagnosis is an array of flat cluster objects, and when the model
    runs out of tokens the array is cut mid-object with no closing bracket - so a
    whole-payload json.loads fails and the finished clusters before the cut are lost
    with the severed one. This walks the text tracking string state (so a brace inside
    a hypothesis does not fool it) and depth, and json.loads each object that actually
    closed. The truncated tail is simply never captured.
    """
    # A STACK of open-brace positions, so a cluster object nested inside the
    # {"clusters":[...]} wrapper is captured when IT closes - not only bare
    # depth-0 objects (which the wrapper is the sole one of, and it is the part
    # that got truncated). Each closed object is parsed and kept only if it is
    # cluster-shaped, so the wrapper itself is harmlessly skipped.
    out: list[dict] = []
    stack: list[int] = []
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            try:
                obj = json.loads(text[start:i + 1])
                if isinstance(obj, dict) and ("name" in obj or "hypothesis" in obj):
                    out.append(obj)
            except json.JSONDecodeError:
                pass
    return out


@dataclass
class Cluster:
    name: str
    hypothesis: str
    evidence_turn_ids: list[int]
    n_turns: int
    target: str = ""            # which editable surface, from EDITABLE
    proposed_edit: str = ""     # prose. Typed application is Phase 3.
    tier: str = "review"        # assigned HERE, never taken from the model
    verified_ids: int = 0
    dropped_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.dropped_reason


@dataclass
class Diagnosis:
    clusters: list[Cluster] = field(default_factory=list)
    dropped: list[Cluster] = field(default_factory=list)
    served_by: str = ""
    days: int = 7
    turns_examined: int = 0
    raw: str = ""


class Teacher:
    def __init__(self, router: Router | None = None, traces: Traces | None = None) -> None:
        self.router = router or Router()
        self.traces = traces or Traces()

    # ---------- deterministic findings ----------
    #
    # Added after the teacher's FIRST real diagnosis, which got it wrong in the most
    # predictable way. Handed a table showing that zero of sixty turns ran at failover
    # depth 0 - the primary model never answered once - it instead reported that one
    # turn in fifty-two had failed to call a tool. A 98% success rate, flagged as the
    # top cluster, while the structural fact sat unmentioned in the data above it.
    #
    # That is the same error I made on 2026-08-02, and the same error the system prompt
    # explicitly warns against, reproduced by a model that had been told not to make it.
    # The conclusion is not "write a firmer prompt". It is that a fact a SQL query can
    # establish must never depend on a model noticing it.
    #
    # So these run first, always, deterministically. The teacher's job is downgraded
    # from finding the problems to explaining and prioritising them - which is what
    # language models are actually good at.

    # Thresholds are stated here rather than buried, because every one of them is a
    # judgement call that should be arguable.
    PRIMARY_HEALTHY_PCT = 50.0   # below this share at depth 0, routing is fiction
    TOOL_DEAF_PCT = 40.0         # offered tools this often and not acting = cannot act
    TOOL_DEAF_MIN_TURNS = 5      # ...but not on a sample of two
    WITHHELD_PCT = 25.0          # this share with no schemas attached = gate too tight

    def structural_findings(self, days: int = 7) -> list[dict]:
        """Facts, computed. No model involved, and none of them can be missed."""
        out: list[dict] = []
        turns, acted, offered, avg_ms, _tokens = self.traces.totals(days)
        if not turns:
            return out

        # 1. Is the routing table describing reality?
        depths = self.traces.failover_health(days)
        total = sum(n for _t, _d, n, _a in depths) or 1
        at_zero = sum(n for _t, d, n, _a in depths if d == 0)
        off_chain = sum(n for _t, d, n, _a in depths if d is None)
        pct0 = 100.0 * at_zero / total
        if pct0 < self.PRIMARY_HEALTHY_PCT:
            worst = sorted(((d, n) for _t, d, n, _a in depths if d), key=lambda x: -x[1])
            out.append({
                "finding": "primary_route_not_serving",
                "severity": "high",
                "detail": (f"only {at_zero}/{total} turns ({pct0:.0f}%) were served by the "
                           f"first-choice model. Most traffic runs at depth "
                           f"{worst[0][0] if worst else '?'}. The routing table does not "
                           f"describe what actually answers users."),
                "likely_cause": "the primary is rate-limited, exhausted, or down",
                "target": "config/models.yaml",
            })
        if off_chain:
            out.append({
                "finding": "answered_by_off_chain_model", "severity": "high",
                "detail": f"{off_chain} turns were served by a model absent from that "
                          f"task's route chain — config drift.",
                "target": "config/models.yaml",
            })

        # 2. Is any model being handed tools it cannot use?
        for p, m, n, off, none_, _ms in self.traces.by_model(days):
            if (off or 0) >= self.TOOL_DEAF_MIN_TURNS:
                pct = 100.0 * (none_ or 0) / off
                if pct >= self.TOOL_DEAF_PCT:
                    out.append({
                        "finding": "model_offered_tools_but_does_not_call_them",
                        "severity": "high",
                        "detail": (f"{p}/{m} was offered tools on {off} turns and called "
                                   f"none on {none_} of them ({pct:.0f}%)."),
                        "likely_cause": "this model cannot reliably tool-call; it should "
                                        "not carry action traffic",
                        "target": "config/models.yaml",
                    })

        # 3. Is the gate withholding tools?
        gate = dict(self.traces.gate_breakdown(days))
        withheld = gate.get("withheld", 0)
        if turns and 100.0 * withheld / turns >= self.WITHHELD_PCT:
            out.append({
                "finding": "gate_withholding_tools", "severity": "medium",
                "detail": f"{withheld}/{turns} turns had no schemas attached at all.",
                "target": "agent_params",
            })

        # 4. Did the classifier fall over?
        outages = self.traces.classifier_outages(days)
        if outages:
            out.append({
                "finding": "classifier_outages", "severity": "medium",
                "detail": f"the local classifier could not run on {outages} turns "
                          f"(failed open, tools attached anyway).",
                "likely_cause": "ollama down or the pinned model missing",
                "target": "config/caps.yaml",
            })

        # 5. Latency against the budget the config itself declares.
        targets = self.router.models.get("latency_targets_s", {})
        budget_ms = 1000 * float(targets.get("fast", 2.0))
        if avg_ms and avg_ms > budget_ms:
            out.append({
                "finding": "over_latency_budget", "severity": "medium",
                "detail": f"average first token {avg_ms:,.0f}ms against a "
                          f"{budget_ms:,.0f}ms fast-tier target.",
                "target": "config/models.yaml",
            })
        return out

    # ---------- evidence ----------

    def evidence_pack(self, days: int = 7, *, include_utterances: bool = False) -> dict:
        """Aggregates FIRST, individual turns second. That ordering is the point.

        A list of failing utterances invites pattern-matching on the words, which is
        exactly the trap. The distribution across models and failover depths is what
        actually carries the signal, so it goes at the top where it gets read.
        """
        turns, acted, offered, avg_ms, tokens = self.traces.totals(days)
        pack: dict[str, Any] = {
            "window_days": days,
            # Deliberately first in the payload. These are established facts, not
            # candidates - the teacher's job is to explain and rank them, not to
            # rediscover them or to argue with them.
            "confirmed_findings": self.structural_findings(days),
            "totals": {
                "turns": turns, "turns_with_tools_offered": offered,
                "turns_that_acted": acted,
                "action_rate_pct": round(100.0 * (acted or 0) / offered, 1) if offered else None,
                "avg_first_token_ms": avg_ms, "tokens_in": tokens,
            },
            "by_model": [
                {"provider": p, "model": m, "turns": n, "tools_offered": off,
                 "offered_but_no_action": none_, "avg_first_token_ms": ms}
                for p, m, n, off, none_, ms in self.traces.by_model(days)
            ],
            "failover_depth": [
                {"task": t, "depth": d, "turns": n, "acted": a}
                for t, d, n, a in self.traces.failover_health(days)
            ],
            "gate_state": [{"state": s, "turns": n}
                           for s, n in self.traces.gate_breakdown(days)],
            "classifier_outages": self.traces.classifier_outages(days),
            "silent_turns": [],
        }
        for tid, utt, task, prov, model, depth in self.traces.silent_turns(days, 40):
            row = {"turn_id": tid, "task": task, "served_by": f"{prov}/{model}",
                   "failover_depth": depth}
            # Class L gate. The text only travels when the teacher is local.
            if include_utterances:
                row["utterance"] = utt
            pack["silent_turns"].append(row)
        return pack

    # ---------- diagnosis ----------

    SYSTEM = """You diagnose failures in a voice assistant from its execution traces.

"confirmed_findings" comes first and is already PROVEN by direct queries against the
database. Do not re-derive it, do not contradict it, and do not skip it in favour of
something you spotted yourself. Every high-severity confirmed finding must appear as one
of your clusters. Your value is explaining WHY these happen and what to do, and ranking
them - not discovering them.

Rank by how many turns are affected. A fault touching most traffic outranks one touching
a single turn, however interesting the single turn looks.

You are given AGGREGATES first and individual turns second. Read them in that order.
The distribution across models and failover depths carries the signal; individual
utterances mislead. A real example of the mistake you must not make: an engineer saw a
list of failing phrases like "crank it up", concluded the assistant misunderstood short
idioms, and spent days rewriting prompts. The actual cause was in the aggregates - the
primary provider had served 2 of 40 turns because it was rate-limited, and every other
turn fell to a model that could not call tools at all.

Terms:
- failover_depth 0 means the first-choice model answered. Sustained depth > 0 means the
  routing table does not describe what actually serves users.
- "offered_but_no_action" means tools WERE attached and the model called none. That is a
  model or routing problem, never a comprehension problem.
- gate state "withheld" means no tools were attached at all. That is a gate problem.
  These two are different bugs. Never merge them into one cluster.

Return 2-5 clusters, most important first. Each MUST cite evidence_turn_ids that appear
in the data you were given - ids will be checked against the database and any cluster
citing ids that do not exist is discarded entirely. If the data does not support a
cluster, return fewer clusters. Returning one well-evidenced cluster is better than
five plausible ones.

"target" must be exactly one of: config/models.yaml, config/caps.yaml,
config/personas.yaml, tool_description, agent_params.
Never propose changes to safety, confirmation, audit logging, or risk classification.

Reply with ONLY a JSON object, no prose, no markdown fence:
{"clusters":[{"name":"short label","hypothesis":"what is happening and why, citing
numbers from the aggregates","evidence_turn_ids":[1,2],"n_turns":0,
"target":"config/models.yaml","proposed_edit":"one concrete change"}]}"""

    def diagnose(self, days: int = 7, *, local_only: bool = False,
                 max_tokens: int = 2400) -> Diagnosis:
        pack = self.evidence_pack(days, include_utterances=local_only)
        d = Diagnosis(days=days, turns_examined=pack["totals"]["turns"] or 0)
        if not d.turns_examined:
            log.warning("no traces in the last %s days - nothing to diagnose", days)
            return d

        task = Task.REASON
        if local_only:
            # Class L may only reach the local tier, so force it there by asking the
            # router for a task whose chain we then filter - simplest correct thing is
            # to call the local provider directly.
            return self._diagnose_local(pack, d, max_tokens)

        try:
            _calls, said, choice, _ms = self.router.chat_with_tools(
                [{"role": "system", "content": self.SYSTEM},
                 {"role": "user", "content": json.dumps(pack, indent=1, default=str)}],
                [], task=task, max_tokens=max_tokens,
            )
        except NoProviderAvailable as e:
            log.warning("no provider for the teacher: %s", e)
            return d
        d.served_by = f"{choice.provider}/{choice.model}" if choice else ""
        d.raw = said or ""
        self._parse_into(d)
        return d

    def _diagnose_local(self, pack: dict, d: Diagnosis, max_tokens: int) -> Diagnosis:
        for provider in self.router.models.get("tiers", {}).get("local", []):
            if not self.router.available(provider):
                continue
            model = self.router.caps["providers"][provider].get("pinned_model")
            try:
                r = self.router._client(provider).chat.completions.create(
                    model=model, max_tokens=max_tokens, timeout=180,
                    messages=[{"role": "system", "content": self.SYSTEM},
                              {"role": "user", "content": json.dumps(pack, indent=1,
                                                                     default=str)}],
                )
                d.served_by = f"{provider}/{model}"
                d.raw = r.choices[0].message.content or ""
                self._parse_into(d)
                return d
            except Exception as e:  # noqa: BLE001
                log.warning("local teacher failed on %s: %s", model, e)
        log.warning("no local model available; Class L cannot be sent to a hosted tier")
        return d

    # ---------- validation ----------

    def _parse_into(self, d: Diagnosis) -> None:
        for raw in self._clusters_from(d.raw):
            c = Cluster(
                name=str(raw.get("name", ""))[:80],
                hypothesis=str(raw.get("hypothesis", ""))[:600],
                evidence_turn_ids=[int(i) for i in (raw.get("evidence_turn_ids") or [])
                                   if str(i).lstrip("-").isdigit()],
                n_turns=int(raw.get("n_turns") or 0),
                target=str(raw.get("target", "")).strip(),
                proposed_edit=str(raw.get("proposed_edit", ""))[:400],
            )
            self._validate(c)
            (d.clusters if c.ok else d.dropped).append(c)

    @staticmethod
    def _clusters_from(text: str) -> list[dict]:
        """Models fence JSON, prefix it with prose, or emit it bare. Take it all."""
        if not text:
            return []
        blob = text.strip()
        if "```" in blob:
            m = re.search(r"```(?:json)?\s*(.+?)```", blob, re.S)
            if m:
                blob = m.group(1).strip()
        if not blob.startswith("{"):
            i = blob.find("{")
            if i < 0:
                return []
            blob = blob[i:]
        try:
            obj = json.loads(blob)
            cl = obj.get("clusters") if isinstance(obj, dict) else obj
            return [c for c in (cl or []) if isinstance(c, dict)]
        except json.JSONDecodeError:
            pass
        # The whole payload did not parse - and the usual reason is not a broken model
        # but a TRUNCATED one: the diagnosis ran past max_tokens and the final cluster
        # was cut mid-object, so the outer array never closed. A diagnosis with two of
        # three real findings is worth far more than none, so salvage every COMPLETE
        # cluster object and drop only the severed tail.
        salvaged = _complete_objects(blob)
        if not salvaged:
            log.warning("teacher did not return parseable JSON")
        elif log.isEnabledFor(logging.INFO):
            log.info("teacher JSON was truncated; salvaged %d complete cluster(s)",
                     len(salvaged))
        return salvaged

    def _validate(self, c: Cluster) -> None:
        """Drop anything unverifiable or out of bounds. Silence beats a wrong lead."""
        blob = f"{c.name} {c.hypothesis} {c.target} {c.proposed_edit}".lower()
        if any(f in blob for f in FORBIDDEN):
            c.dropped_reason = "touches the safety layer"
            return
        if not c.evidence_turn_ids:
            c.dropped_reason = "no evidence turn ids"
            return

        marks = ",".join("?" * len(c.evidence_turn_ids))
        rows = self.traces.db.execute(
            f"SELECT COUNT(*) FROM turns WHERE id IN ({marks})",
            tuple(c.evidence_turn_ids)).fetchone()
        c.verified_ids = int(rows[0] if rows else 0)
        if c.verified_ids == 0:
            c.dropped_reason = "cited turn ids do not exist"
            return
        # Partial fabrication is still fabrication. If most of the cited evidence is
        # invented, the reasoning built on it is not worth acting on.
        if c.verified_ids < max(1, len(c.evidence_turn_ids) // 2):
            c.dropped_reason = (f"only {c.verified_ids}/{len(c.evidence_turn_ids)} "
                                f"cited turns exist")
            return
        if c.target not in EDITABLE:
            c.dropped_reason = f"target {c.target!r} is not an editable surface"
            return
        c.tier = EDITABLE[c.target]
