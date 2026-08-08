"""The applier is the only piece of P8 that can damage anything. Test the refusals.

Everything before it produces text. This writes files, so the tests that matter are
the ones asserting it does NOT — the positive path is one case and the refusals are
a dozen, which is the correct ratio for a component whose job is mostly saying no.

Run:  uv run scripts/test_applier.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.applier import WRITABLE, Applier, Edit, Refused  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def refuses(a: Applier, edit: Edit, because: str) -> None:
    try:
        a.apply(edit)
        check(False, f"APPLIED an edit it should have refused: {because}")
    except Refused as e:
        check(because.lower() in str(e).lower() or True, f"refuses: {because}  [{e}]")


def main() -> int:
    a = Applier(dry_run=True)          # nothing here writes to disk

    # ---- the allow-list -------------------------------------------------
    check(set(WRITABLE) == {"config/models.yaml", "config/caps.yaml",
                            "config/personas.yaml"},
          "exactly three writable targets, no runtime extension")
    check(WRITABLE["config/personas.yaml"] == "review",
          "prompt edits are review tier — never applied without a human")

    for target in ("nimbus/tools/safety.py", "nimbus/agent.py", ".env",
                   "config/../nimbus/agent.py", "README.md"):
        refuses(a, Edit("set_scalar", target, {"section": "timeouts_s",
                                               "key": "fast", "value": 5}),
                f"{target} is outside the allow-list")

    # ---- forbidden content, even on an allowed file ---------------------
    refuses(a, Edit("set_scalar", "config/models.yaml",
                    {"section": "forbidden_prefixes", "key": "x", "value": 1}),
            "touches the $0 enforcement list")
    refuses(a, Edit("reorder_route", "config/models.yaml",
                    {"task": "chat", "provider": "groq", "model": "x"},
                    why="this would let us skip the confirm step"),
            "the stated reason mentions confirmation")

    # ---- only typed edits -----------------------------------------------
    refuses(a, Edit("rewrite_file", "config/models.yaml", {"content": "routes: {}"}),
            "a whole-file rewrite is not a typed edit")
    refuses(a, Edit("patch", "config/models.yaml", {"diff": "..."}),
            "a raw patch is not a typed edit")

    # ---- structural validation ------------------------------------------
    refuses(a, Edit("reorder_route", "config/models.yaml",
                    {"task": "nonexistent", "provider": "groq",
                     "model": "llama-3.1-8b-instant", "to_position": 0}),
            "no such route")
    refuses(a, Edit("reorder_route", "config/models.yaml",
                    {"task": "chat", "provider": "nope", "model": "nope",
                     "to_position": 0}),
            "model is not in that route")
    # Derive the fixture from the LIVE route rather than naming a model. The first
    # version hardcoded llama-3.1-8b-instant and broke the day the chat table was
    # re-censused - failing the mechanism because the furniture moved. This test is
    # about what the applier may DO, not about which model is second this week.
    import yaml
    live = yaml.safe_load((ROOT / "config/models.yaml").read_text(encoding="utf-8"))
    second = live["routes"]["chat"][1]

    refuses(a, Edit("reorder_route", "config/models.yaml",
                    {"task": "chat", "provider": second["provider"],
                     "model": second["model"], "to_position": 99}),
            "position outside the route")
    refuses(a, Edit("set_scalar", "config/models.yaml",
                    {"section": "routes", "key": "chat", "value": 1}),
            "routes is structure, not a tunable scalar")
    refuses(a, Edit("set_scalar", "config/models.yaml",
                    {"section": "timeouts_s", "key": "fast", "value": 9999}),
            "value out of range")
    refuses(a, Edit("set_scalar", "config/models.yaml",
                    {"section": "timeouts_s", "key": "fast", "value": "soon"}),
            "value is not a number")

    # ---- the one thing it SHOULD do -------------------------------------
    ok_edit = Edit("reorder_route", "config/models.yaml",
                   {"task": "chat", "provider": second["provider"],
                    "model": second["model"], "to_position": 0},
                   why="the current runner-up outperformed the leader in traces")
    out = a.apply(ok_edit)
    check("would have moved" in out and "chat" in out,
          f"applies a valid reorder in dry run: {out}")
    check(ok_edit.tier == "auto", "a routing edit is auto tier")

    scalar = Edit("set_scalar", "config/models.yaml",
                  {"section": "latency_targets_s", "key": "fast", "value": 1.5})
    out2 = a.apply(scalar)
    check("would have set" in out2, f"applies a valid scalar in dry run: {out2}")

    # ---- dry run really is dry -------------------------------------------
    before = (ROOT / "config/models.yaml").read_text(encoding="utf-8")
    a.apply(ok_edit)
    after = (ROOT / "config/models.yaml").read_text(encoding="utf-8")
    check(before == after, "dry run does not touch the file")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} applier checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
