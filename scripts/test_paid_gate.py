"""$0-forever must hold by DEFAULT, not by discipline.

Claude is a paid API. Adding it as an optional ceiling is only safe if the default
install cannot possibly spend money — including on a machine where an ANTHROPIC_API_KEY
is already sitting in .env for a completely different project.

Two gates, both required, and this asserts that both are load-bearing.

Run:  uv run scripts/test_paid_gate.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.router import PAID_PROVIDERS, Router  # noqa: E402
from nimbus.tasks import Task  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def eligible_providers(r: Router, task: Task) -> list[str]:
    attempts: list[str] = []
    return [c.provider for c in r.eligible(task, attempts)]


def main() -> int:
    saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)
    saved_allow = os.environ.pop("NIMBUS_ALLOW_PAID", None)

    try:
        check("anthropic" in PAID_PROVIDERS, "anthropic is declared a PAID provider")

        # ---- 1. no key, no switch: the default install ---------------------
        r = Router()
        check(r.key_for("anthropic") is None, "no key, no switch -> unavailable")
        check(not r.available("anthropic"), "not available to the router")
        for task in (Task.REASON, Task.CODE):
            check("anthropic" not in eligible_providers(r, task),
                  f"never eligible for {task.value}")

        # ---- 2. THE CASE THAT MATTERS: key present, switch absent ----------
        # Someone has an Anthropic key in .env for another project. A voice assistant
        # that starts billing it because it happened to be there is a bug.
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-not-a-real-key"
        r = Router()
        check(r.key_for("anthropic") is None,
              "KEY PRESENT but no switch -> STILL unavailable (the important one)")
        check(not r.available("anthropic"), "a stray key cannot start spending money")
        for task in (Task.REASON, Task.CODE):
            check("anthropic" not in eligible_providers(r, task),
                  f"a stray key does not enter the {task.value} route")

        # ---- 3. switch on, no key: nothing to use -------------------------
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ["NIMBUS_ALLOW_PAID"] = "1"
        r = Router()
        check(r.key_for("anthropic") is None, "switch without a key -> unavailable")

        # ---- 4. both: deliberately opted in --------------------------------
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-not-a-real-key"
        r = Router()
        check(r.key_for("anthropic") is not None, "key AND switch -> available")
        check("anthropic" == eligible_providers(r, Task.REASON)[0],
              "opted in, Claude leads the reason route")
        check("anthropic" == eligible_providers(r, Task.CODE)[0],
              "opted in, Claude leads the code route")

        # ---- 5. the free tiers are untouched either way --------------------
        for task in (Task.CHAT, Task.COMMAND):
            provs = eligible_providers(r, task)
            check("anthropic" not in provs,
                  f"{task.value} stays free even when opted in — "
                  f"chat and commands do not need Claude")

        os.environ.pop("NIMBUS_ALLOW_PAID", None)
        r = Router()
        free = eligible_providers(r, Task.REASON)
        check(free and "anthropic" not in free,
              f"turning the switch off restores $0 exactly: {free[0]}")

    finally:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ.pop("NIMBUS_ALLOW_PAID", None)
        if saved_key:
            os.environ["ANTHROPIC_API_KEY"] = saved_key
        if saved_allow:
            os.environ["NIMBUS_ALLOW_PAID"] = saved_allow

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} paid-gate checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
