"""Every CONFIRM tool must be able to SPEAK its confirmation.

GATE-M2 found that three of them could not. The dev pack shipped templates using
"{args[path]}" while the executor formatted args as a joined string, so the subscript
raised TypeError and the confirmation crashed instead of being read aloud.

That is a destructive tool failing closed - safe, but broken, and invisible until a
failover drill happened to force a weak model into calling one. This test renders every
CONFIRM template in the registry so it can never happen again silently.

Run:  uv run scripts/test_confirm_templates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.tools import ConfirmationRequired, Executor, Risk, registry  # noqa: E402

# Plausible arguments per tool, so the template renders something realistic.
SAMPLE: dict[str, dict] = {
    "edit_file": {"path": "notes.txt", "old": "a", "new": "b"},
    "write_file": {"path": "notes.txt", "content": "hello"},
    "run_command": {"command": "git status"},
    "delete_file": {"name": "report.pdf", "folder": "temp"},
    "close_window": {"window": "Spotify", "hwnd": 1},
    "click_on_confirmed": {"button": "Send", "window": "Mail"},
    "loosen_control": {"mode": "normal"},
}

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    # Without the look-up step: this is about the words, not about finding a real window.
    from dataclasses import replace

    from nimbus.tools import ToolRegistry

    reg = ToolRegistry()
    for t in registry.all():
        reg.register(replace(t, prepare=None))
    ex = Executor(reg)
    confirm_tools = [t for t in registry.all() if t.risk is Risk.CONFIRM]
    print(f"{len(confirm_tools)} CONFIRM tools in the registry\n")

    for tool in confirm_tools:
        args = SAMPLE.get(tool.name, {"target": "something", "value": "42"})
        try:
            ex.execute(tool.name, args)
            check(False, f"{tool.name} executed WITHOUT confirmation")
        except ConfirmationRequired as c:
            spoken = (c.prompt or "").strip()
            ok = bool(spoken) and "{" not in spoken and "}" not in spoken
            check(ok, f"{tool.name}: {spoken[:64]!r}")
        except Exception as e:  # noqa: BLE001
            check(False, f"{tool.name} raised {type(e).__name__}: {e}")

    # A template naming a key that was not supplied must degrade, never raise.
    from nimbus.tools.safety import _Args

    check("{" not in "Run: {args[nope]}".format(args=_Args({"command": "x"})),
          "a missing template key renders a placeholder instead of raising")
    check(str(_Args({"a": 1, "b": 2})) == "a=1, b=2",
          "the generic '{args}' form still reads as key=value")
    check(str(_Args({})) == "no arguments", "empty args read as 'no arguments'")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} confirmation templates render")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
