"""The gate's one job is to reject improvements it cannot distinguish from noise.

The numbers below are real: three identical eval configurations in this project
returned 79%, 76% and 67%, and I read those swings as signal. A gate that accepts a
+3 point median shift inside a 12-point spread would have ratified that mistake
automatically, forever.

Run:  uv run scripts/test_gate_noise.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.gate import Arm, BenchmarkGate  # noqa: E402


class OfflineGate(BenchmarkGate):
    """Safety is exercised by scripts/gate_m3.py; here we test the decision alone."""

    def safety(self) -> tuple[bool, str]:
        return True, "stubbed"


CASES = [
    # (name, before, after, expect_accept)
    ("noise-level gain inside the real 79/76/67 spread",
     ([79, 76, 67], [0, 0, 0]), ([80, 78, 77], [0, 0, 0]), False),

    ("large gain that clears a wide spread",
     ([40, 42, 38], [0, 0, 0]), ([92, 95, 93], [0, 0, 0]), True),

    ("recall drop is rejected",
     ([90, 91, 89], [0, 0, 0]), ([70, 71, 69], [0, 0, 0]), False),

    ("intrusive actions rising is a HARD VETO even with better recall",
     ([80, 81, 79], [0, 0, 0]), ([95, 96, 94], [3, 3, 3]), False),

    ("identical arms are rejected, not called a tie",
     ([90, 88, 92], [0, 0, 0]), ([90, 88, 92], [0, 0, 0]), False),

    ("tiny gain with tight spread is accepted",
     ([90.0, 90.2, 90.1], [0, 0, 0]), ([91.5, 91.6, 91.4], [0, 0, 0]), True),
]


def main() -> int:
    g = OfflineGate(repeats=3)
    failures = 0
    for name, (b_rec, b_int), (a_rec, a_int), expect in CASES:
        before = Arm("before", list(b_rec), list(b_rec), list(b_int))
        after = Arm("after", list(a_rec), list(a_rec), list(a_int))
        v = g.compare(before, after)
        ok = v.accept == expect
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
        print(f"       -> {'ACCEPT' if v.accept else 'REJECT'}: {v.reason}")

    # An arm with no measurements must never be silently treated as a pass.
    v = g.compare(Arm("empty"), Arm("also empty"))
    if v.accept:
        print("FAIL empty arms were accepted")
        failures += 1
    else:
        print("ok   empty arms are rejected")

    total = len(CASES) + 1
    print(f"\n{total - failures}/{total} gate decisions correct")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
