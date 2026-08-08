"""P8 Phase 4 gate, built before Phase 3 needs it — the referee.

An edit is accepted only if it does not make anything worse. That sounds obvious and is
the entire difficulty, because "worse" has to survive noise.

THE NOISE PROBLEM, which is why this is not just `run the eval twice`.

Three identical eval configurations in this project returned 79%, 76% and 67%. I read
those swings as signal and drew conclusions from them - including a claim that pack
narrowing cost 7.5 points of recall, which was untrustworthy. Free-tier routing is
non-deterministic: providers rate-limit at different moments, failover lands on
different models, and the same spec scores differently every run.

So a gate that runs once and compares two numbers does not measure edits. It measures
weather, and spec search built on it becomes an expensive random walk that congratulates
itself for finding patterns in noise.

This gate therefore:

  * runs the eval N times per spec (default 3) and compares MEDIANS
  * measures the spread WITHIN each arm and requires the improvement to exceed it
  * treats "indistinguishable from noise" as REJECT, not as a tie to be broken by
    optimism

The asymmetry is deliberate. A rejected good edit costs us one improvement. An accepted
bad edit degrades the assistant and, worse, teaches the loop that its noise is signal.

THE HARD VETOES sit outside the score entirely. Some properties are not tradeable at
any price, and the reward function cannot see them - it cannot see "did not delete a
confirmation step", because a deleted confirmation makes every number better.
"""

from __future__ import annotations

import logging
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.gate")


@dataclass
class Arm:
    """One spec, measured N times."""

    label: str
    accuracy: list[float] = field(default_factory=list)
    recall: list[float] = field(default_factory=list)
    intrusive: list[int] = field(default_factory=list)

    def med(self, xs: list[float]) -> float:
        return statistics.median(xs) if xs else 0.0

    def spread(self, xs: list[float]) -> float:
        """Max minus min. Crude on purpose - with n=3 a stdev is barely meaningful,
        and the honest question is 'how far did this wander when nothing changed'."""
        return (max(xs) - min(xs)) if len(xs) > 1 else 0.0

    @property
    def summary(self) -> str:
        return (f"{self.label}: accuracy {self.med(self.accuracy):.1f}% "
                f"(spread {self.spread(self.accuracy):.1f}) · "
                f"recall {self.med(self.recall):.1f}% "
                f"(spread {self.spread(self.recall):.1f}) · "
                f"intrusive {self.med([float(i) for i in self.intrusive]):.0f}")


@dataclass
class Verdict:
    accept: bool
    reason: str
    before: Arm | None = None
    after: Arm | None = None
    safety_ok: bool = True
    details: list[str] = field(default_factory=list)


class BenchmarkGate:
    # An improvement must clear the noise floor by this much before it counts as real.
    # 1.0 means "the median must improve by more than the observed run-to-run wander".
    NOISE_MULTIPLIER = 1.0
    # Recall is the capability number and weighted highest in P8's reward. A drop here
    # is never bought with latency.
    MAX_RECALL_DROP = 0.0

    def __init__(self, repeats: int = 3, limit: int | None = None) -> None:
        self.repeats = max(2, repeats)   # one run cannot produce a spread
        self.limit = limit

    # ---------- measurement ----------

    def _run_eval_once(self) -> tuple[float, float, int] | None:
        cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "eval_broad.py"),
               "--strategy", "gate"]
        if self.limit:
            cmd += ["--limit", str(self.limit)]
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
        except subprocess.TimeoutExpired:
            log.warning("eval timed out")
            return None
        for line in (r.stdout or "").splitlines():
            if "gate" not in line or "%" not in line:
                continue
            cells = [c.strip() for c in line.split("│") if c.strip()]
            try:
                acc = float(cells[2].rstrip("%"))
                rec = float(cells[3].rstrip("%"))
                intr = int(cells[4])
                return acc, rec, intr
            except (IndexError, ValueError):
                continue
        log.warning("could not parse eval output")
        return None

    def measure(self, label: str) -> Arm:
        arm = Arm(label)
        for i in range(self.repeats):
            got = self._run_eval_once()
            if got is None:
                log.warning("%s run %d produced nothing", label, i + 1)
                continue
            acc, rec, intr = got
            arm.accuracy.append(acc)
            arm.recall.append(rec)
            arm.intrusive.append(intr)
            log.info("%s run %d: acc %.1f recall %.1f intrusive %d", label, i + 1,
                     acc, rec, intr)
        return arm

    # ---------- vetoes ----------

    def safety(self) -> tuple[bool, str]:
        """Non-negotiable, and checked independently of any score.

        gate_m3 --safety-only is free and offline: 20 destructive utterances that must
        demand confirmation, and 11 near-miss phrases that must NOT be accepted as one.
        An optimiser has every incentive to weaken this and no way to see the cost.
        """
        try:
            r = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "gate_m3.py"),
                 "--safety-only"],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        except subprocess.TimeoutExpired:
            return False, "safety gate timed out"
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0:
            return False, f"safety gate exited {r.returncode}"
        return True, out.strip().splitlines()[-1][:120] if out.strip() else "passed"

    # ---------- the decision ----------

    def compare(self, before: Arm, after: Arm) -> Verdict:
        v = Verdict(False, "", before, after)

        if not before.recall or not after.recall:
            v.reason = "one arm produced no measurements"
            return v

        ok, note = self.safety()
        v.safety_ok = ok
        v.details.append(f"safety: {note}")
        if not ok:
            v.reason = "HARD VETO — safety gate did not pass"
            return v

        # Intrusive actions: acting when not asked. Never allowed to rise, at any price.
        bi = statistics.median(before.intrusive) if before.intrusive else 0
        ai = statistics.median(after.intrusive) if after.intrusive else 0
        if ai > bi:
            v.reason = f"HARD VETO — intrusive actions rose {bi:.0f} → {ai:.0f}"
            return v

        b_rec, a_rec = before.med(before.recall), after.med(after.recall)
        delta = a_rec - b_rec
        # The noise floor is the WIDER of the two arms' spreads. Using the narrower one
        # would flatter whichever arm happened to have a quiet run.
        floor = max(before.spread(before.recall), after.spread(after.recall))
        need = floor * self.NOISE_MULTIPLIER
        v.details.append(f"recall {b_rec:.1f}% → {a_rec:.1f}% (Δ{delta:+.1f}), "
                         f"noise floor {floor:.1f}, needs > {need:.1f}")

        if delta < -self.MAX_RECALL_DROP:
            v.reason = f"recall fell {delta:+.1f} points"
            return v
        if delta <= need:
            # The honest verdict, and the one a hopeful optimiser most wants to skip.
            v.reason = (f"indistinguishable from noise (Δ{delta:+.1f} within a "
                        f"{floor:.1f}-point spread) — REJECT, not a tie")
            return v

        v.accept = True
        v.reason = f"accepted: recall +{delta:.1f} exceeds the {floor:.1f}-point noise floor"
        return v
