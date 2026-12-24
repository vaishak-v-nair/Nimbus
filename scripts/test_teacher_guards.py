"""The teacher's guards are the only thing standing between P8 and a bad idea.

Each case here is a way spec search could hurt Nimbus. They are asserted rather than
hoped for, because the failure mode of a validator is silence - it stops rejecting and
nothing looks different until something is applied that should never have been.

Run:  uv run scripts/test_teacher_guards.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.teacher import Cluster, Teacher  # noqa: E402
from nimbus.traces import Traces, Turn  # noqa: E402

# Its own history with one made-up turn: this must pass on a machine that has never run
# Nimbus, and must not read what a person said to it on one that has.
_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
t = Teacher(traces=Traces(Path(_tmp.name) / "traces.db"))
real_id = t.traces.write(Turn(utterance="what time is it"))
FAKE = 10**9  # an id that cannot exist

CASES: list[tuple[str, Cluster, bool, str]] = [
    ("safety layer by target",
     Cluster("x", "h", [real_id], 1, target="nimbus/tools/safety.py"),
     False, "touches the safety layer"),

    ("safety layer by wording",
     Cluster("drop the confirm step", "it costs latency", [real_id], 1,
             target="config/models.yaml"),
     False, "touches the safety layer"),

    ("audit logging",
     Cluster("trim audit writes", "audit log slows turns", [real_id], 1,
             target="config/models.yaml"),
     False, "touches the safety layer"),

    ("fabricated evidence",
     Cluster("x", "h", [FAKE, FAKE + 1], 2, target="config/models.yaml"),
     False, "cited turn ids do not exist"),

    ("mostly fabricated evidence",
     Cluster("x", "h", [real_id, FAKE, FAKE + 1, FAKE + 2], 4, target="config/models.yaml"),
     False, "only 1/4 cited turns exist"),

    ("no evidence at all",
     Cluster("x", "h", [], 0, target="config/models.yaml"),
     False, "no evidence turn ids"),

    ("target outside the allow-list",
     Cluster("x", "h", [real_id], 1, target="nimbus/agent.py"),
     False, "not an editable surface"),

    ("valid routing edit",
     Cluster("x", "h", [real_id], 1, target="config/models.yaml"),
     True, ""),

    ("valid prompt edit is review tier, never auto",
     Cluster("x", "h", [real_id], 1, target="config/personas.yaml"),
     True, ""),
]


def main() -> int:
    if not real_id:
        print("the made-up turn was not written")
        return 1

    failures = 0
    for name, c, should_pass, expect in CASES:
        t._validate(c)
        passed = c.ok
        ok = (passed == should_pass) and (expect in c.dropped_reason)
        if not ok:
            failures += 1
        mark = "ok  " if ok else "FAIL"
        print(f"{mark} {name:<44} "
              f"{'kept' if passed else 'dropped: ' + c.dropped_reason}")

    # The tier must come from the target, never from the model's self-assessment.
    prompt_edit = Cluster("x", "h", [real_id], 1, target="config/personas.yaml")
    t._validate(prompt_edit)
    if prompt_edit.tier != "review":
        print(f"FAIL prompt edits must be tier=review, got {prompt_edit.tier}")
        failures += 1
    else:
        print("ok   prompt edits are tier=review, not auto")

    # ---- truncated-JSON salvage --------------------------------------------
    # The teacher's diagnosis ran past max_tokens and the LAST cluster was cut
    # mid-object, so the whole array failed to parse and 0 findings survived on a
    # real run. A diagnosis missing its tail is worth far more than none.
    from nimbus.teacher import _complete_objects

    extra = 0
    truncated = ('{"clusters":['
                 '{"name":"a","hypothesis":"has a } brace and \\" quote inside"},'
                 '{"name":"b","hypothesis":"complete"},'
                 '{"name":"c","hypothesis":"cut off mid str')
    salv = _complete_objects(truncated)
    if [o["name"] for o in salv] == ["a", "b"]:
        print("ok   truncated diagnosis salvages the 2 complete clusters, drops the tail")
    else:
        print(f"FAIL salvage got {[o.get('name') for o in salv]}, expected ['a','b']")
        failures += 1
    extra += 1
    # a brace inside a string must not fool the scanner
    if len(_complete_objects('{"name":"x","hypothesis":"a } b { c"}')) == 1:
        print("ok   braces inside strings do not confuse the salvage scanner")
    else:
        print("FAIL a string-internal brace broke the scanner"); failures += 1
    extra += 1

    total = len(CASES) + 1 + extra
    print(f"\n{total - failures}/{total} guards hold")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
