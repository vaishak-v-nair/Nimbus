"""The teacher's guards are the only thing standing between P8 and a bad idea.

Each case here is a way spec search could hurt Nimbus. They are asserted rather than
hoped for, because the failure mode of a validator is silence - it stops rejecting and
nothing looks different until something is applied that should never have been.

Run:  uv run scripts/test_teacher_guards.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.teacher import Cluster, Teacher  # noqa: E402

t = Teacher()
real_id = (t.traces.db.execute("SELECT id FROM turns ORDER BY id DESC LIMIT 1")
           .fetchone() or [0])[0]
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
        print("no traces yet — run an eval first so a real turn id exists")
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

    print(f"\n{len(CASES) + 1 - failures}/{len(CASES) + 1} guards hold")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
