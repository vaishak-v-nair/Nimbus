"""Capability routing, and the constraints that make it safe to route across 58 repos.

The routing itself is the easy half. The half worth testing is that licence and cost are
enforced in CODE — a rule that has to be remembered at every call site is a rule that
will be forgotten at one of them.

Run:  uv run scripts/test_capability.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.capability import (REGISTRY, Executor, Kind, Licence,  # noqa: E402
                               available, blocked, parse_plan, planner_prompt, resolve)

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    # ---- licence is enforced, not documented -----------------------------
    print("Licence enforcement")
    agpl = Executor("x", Kind.EXTERNAL, Licence.NETWORK, "free")
    unl = Executor("y", Kind.EXTERNAL, Licence.UNLICENSED, "free")
    mit = Executor("z", Kind.EXTERNAL, Licence.PERMISSIVE, "free")
    gpl = Executor("g", Kind.EXTERNAL, Licence.COPYLEFT, "free")

    check(not unl.usable, "UNLICENSED is never usable — no licence grants no rights")
    check(not Licence.UNLICENSED.may_invoke, "unlicensed code may not even be invoked")
    check(not Licence.NETWORK.may_link, "AGPL may NOT be linked")
    check(not Licence.COPYLEFT.may_link, "GPL may NOT be linked")
    check(Licence.PERMISSIVE.may_link, "MIT/Apache may be linked")
    check(gpl.usable and mit.usable,
          "GPL and MIT are usable out-of-process")
    # AGPL is default-DENY, which is a deliberate change from the first design. Shelling
    # out to an AGPL binary is ordinarily mere aggregation, but whether obligations
    # attach when its functionality is offered as part of a NETWORKED SERVICE is
    # unsettled — and Nimbus is planned as exactly that. "Probably fine" is not a
    # default when the downside is publishing the whole product.
    import os

    os.environ.pop("NIMBUS_ALLOW_AGPL", None)
    check(not agpl.usable, "AGPL is DENIED by default, even out-of-process")
    os.environ["NIMBUS_ALLOW_AGPL"] = "1"
    check(agpl.usable, "AGPL becomes usable only behind an explicit opt-in")
    os.environ.pop("NIMBUS_ALLOW_AGPL", None)
    check(not agpl.usable, "removing the opt-in denies it again")

    # ---- $0 forever ------------------------------------------------------
    print("\nCost enforcement")
    paid = Executor("p", Kind.MODEL, Licence.PERMISSIVE, "paid")
    check(not paid.usable, "a paid executor is never selected — $0 is a hard premise")

    # ---- the real registry -----------------------------------------------
    print("\nThe catalogue")
    caps = available()
    check(len(caps) >= 12, f"{len(caps)} capabilities available")
    names = {c.name for c in caps}
    for must in ("answer_question", "search_web", "transcribe_speech", "edit_video",
                 "select_clips", "answer_from_documents"):
        check(must in names, f"'{must}' is routable")

    blk = {c.name for c, _e in blocked()}
    check("personal_knowledge_search" in blk,
          "khoj (AGPL) is registered but BLOCKED — the refusal is recorded, not omitted")
    check("generate_shorts" in blk,
          "the 4,521-star unlicensed repo is BLOCKED")
    check("personal_knowledge_search" not in names and "generate_shorts" not in names,
          "blocked capabilities never appear as available")

    # ---- the planner prompt only ever offers what is routable ------------
    print("\nPlanner")
    prompt = planner_prompt()
    check("khoj" not in prompt.lower() and "personal_knowledge_search" not in prompt,
          "the planner is never shown a capability it may not use")
    check("answer_question" in prompt, "the planner is shown real capabilities")

    # ---- plans are validated against the registry ------------------------
    good = '{"steps":[{"capability":"search_web","why":"needs current info"},' \
           '{"capability":"answer_question","why":"say it","needs":["search_web"]}]}'
    p = parse_plan(good)
    check(len(p) == 2 and p[0]["capability"] == "search_web", f"parses a plan: {p}")

    fenced = "```json\n" + good + "\n```"
    check(len(parse_plan(fenced)) == 2, "tolerates a fenced plan")
    check(len(parse_plan("Sure! Here you go:\n" + good)) == 2, "tolerates prose before")

    # THE important one: a hallucinated capability must be dropped, never attempted.
    bad = '{"steps":[{"capability":"book_flight","why":"user asked"},' \
          '{"capability":"transfer_money","why":"why not"}]}'
    check(parse_plan(bad) == [], "invented capabilities are DROPPED, not attempted")

    mixed = '{"steps":[{"capability":"search_web","why":"ok"},' \
            '{"capability":"launch_missile","why":"no"}]}'
    mp = parse_plan(mixed)
    check(len(mp) == 1 and mp[0]["capability"] == "search_web",
          "a valid step survives alongside an invented one")

    blocked_plan = '{"steps":[{"capability":"personal_knowledge_search","why":"search"}]}'
    check(parse_plan(blocked_plan) == [],
          "a BLOCKED capability cannot be planned even if named exactly")

    check(parse_plan("") == [] and parse_plan("no json here") == [],
          "garbage produces an empty plan, not an exception")

    # ---- resolution binds to real executors ------------------------------
    bound = resolve(parse_plan(good))
    check(len(bound) == 2 and all(e.usable for _n, e in bound),
          "every resolved step binds to a usable executor")

    bad_ = results.count(False)
    print(f"\n{len(results) - bad_}/{len(results)} capability checks hold")
    return 1 if bad_ else 0


if __name__ == "__main__":
    sys.exit(main())
