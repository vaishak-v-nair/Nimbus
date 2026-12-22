"""Nimbus Hands, offline: motion that looks human, and a gate that reads the REAL name.

No screen, no UI Automation, no model. What must hold regardless of any of those:

  MOTION   Fitts duration grows with distance and shrinks with target size; the
           minimum-jerk profile starts and ends at rest; the path lands EXACTLY on
           target and never overshoots.
  RISK     Send/Delete/Pay are caught in the request AND in the element's real
           accessible name - "click the blue one" cannot launder a Send button.
  GATE     click_on_confirmed is CONFIRM class: it cannot run without the phrase.
  DATA     screen text comes back marked untrusted.

Run:  uv run scripts/test_hands.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["NIMBUS_HANDS_GHOST"] = "0"      # never draw during a test
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus.hands import act, ground, motion  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


print("\nMotion")
near, far = motion.fitts_duration(120, 40), motion.fitts_duration(1500, 40)
check(far > near, f"far moves take longer ({far:.2f}s > {near:.2f}s)")
check(motion.fitts_duration(600, 200) < motion.fitts_duration(600, 20),
      "big targets are quicker to hit than small ones")
check(motion.fitts_duration(600, 40, speed=0.5) > motion.fitts_duration(600, 40),
      "speed 0.5 is the slow 'watch it work' mode")
check(motion.min_jerk(0) == 0 and abs(motion.min_jerk(1) - 1) < 1e-12,
      "minimum-jerk starts at 0 and ends at 1")
eps = 1e-4
v0 = (motion.min_jerk(eps) - motion.min_jerk(0)) / eps
v1 = (motion.min_jerk(1) - motion.min_jerk(1 - eps)) / eps
check(v0 < 1e-3 and v1 < 1e-3, "velocity is ~0 at both ends - no visible kick")
p = motion.plan((100, 100), (900, 500), 40)
end = p.at(p.duration * 5)
check(abs(end[0] - 900) < 1e-6 and abs(end[1] - 500) < 1e-6, "lands exactly on target")
xs = [p.at(p.duration * i / 50)[0] for i in range(51)]
check(all(b >= a - 1e-9 for a, b in zip(xs, xs[1:])), "never overshoots or doubles back")
mid = p.at(p.duration / 2)
chord_mid = (500, 300)
check(abs(mid[0] - chord_mid[0]) + abs(mid[1] - chord_mid[1]) > 20,
      "path arcs rather than running a straight line")
check(motion.plan((5, 5), (5, 5)).duration == 0, "a zero-length move is instant")

print("\nRisk words")
for t in ["Send", "Delete draft", "Pay now", "Submit order", "Post", "Share", "Uninstall",
          "Reply all", "Empty trash", "Sign out"]:
    check(act.risky(t) is not None, f"'{t}' is risky")
for t in ["Seven", "Next", "Downloads", "Bold", "Settings", "Sender details"]:
    check(act.risky(t) is None, f"'{t}' is not risky")

print("\nThe gate reads the element's real name")
from nimbus.tools import registry  # noqa: E402
from nimbus.tools.safety import ConfirmationRequired, Executor  # noqa: E402

if registry.get("click_on") is None:
    check(True, "hands pack disabled on this platform - gate tests skipped")
else:
    clicked: list[str] = []

    class FakeCtrl:
        pass

    def fake_find(query, typeable=False, limit=5, root=None):
        return [ground.Element(name="Send", role="ButtonControl", rect=(10, 10, 90, 40),
                               score=0.9, ref=FakeCtrl())]

    real_find, real_click = ground.find, act.click
    ground.find = fake_find
    act.click = lambda el, watch, label=None: clicked.append(el.name) or "invoke"

    class NoCOM:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    real_thread = act.uia_thread
    act.uia_thread = NoCOM
    try:
        out = registry.call("click_on", {"target": "the blue one"})
        check(not clicked, "a vague request that resolves to Send does NOT click")
        check("click_on_confirmed" in out, "and it names the confirm-class tool instead")
        ex = Executor(audit_path=ROOT / "data" / "test_hands_audit.jsonl")
        try:
            ex.execute("click_on_confirmed", {"target": "Send"})
            check(False, "click_on_confirmed ran without confirmation")
        except ConfirmationRequired as cr:
            check(not clicked, "click_on_confirmed waits for the phrase")
            check("confirm" in cr.prompt.lower(), f"it asks out loud: {cr.prompt!r}")
        check(not ex.resolve_confirmation("yeah go on").ok and not clicked,
              "a near-yes cancels it")
        out2 = registry.call("point_at", {"target": "send"})
        check("untrusted" in out2, "screen text is returned marked untrusted")
    finally:
        ground.find, act.click, act.uia_thread = real_find, real_click, real_thread

print(f"\n{sum(results)}/{len(results)} checks hold")
sys.exit(0 if all(results) else 1)
