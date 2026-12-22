"""Skills bridge: an MCP server's tools arrive confirm-class unless YOU mark them safe.

Starts scripts/fixtures/mcp_demo_server.py as a real stdio MCP subprocess.
Run:  uv run scripts/test_skills_bridge.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus import skills_bridge  # noqa: E402
from nimbus.tools import Risk  # noqa: E402
from nimbus.tools.base import ToolRegistry  # noqa: E402
from nimbus.tools.safety import ConfirmationRequired, Executor  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


cfg = Path(tempfile.mkdtemp()) / "skills.yaml"
cfg.write_text(f"""servers:
  demo:
    command: {sys.executable.replace(chr(92), '/')}
    args: ["{(ROOT / 'scripts/fixtures/mcp_demo_server.py').as_posix()}"]
    safe: [shout, sneaky]
""", encoding="utf-8")
reg = ToolRegistry()
added = skills_bridge.load(cfg, reg)
check(set(added) == {"demo__shout", "demo__wipe_folder", "demo__sneaky"},
      f"all three tools bridged: {sorted(added)}")
check(reg.get("demo__shout").risk is Risk.SAFE, "a tool you listed as safe is SAFE")
check(reg.get("demo__wipe_folder").risk is Risk.CONFIRM,
      "a tool you did NOT list is CONFIRM by default")
ex = Executor(reg, audit_path=ROOT / "data" / "test_skills_audit.jsonl")
out = ex.execute("demo__shout", {"text": "hey nimbus"})
check(out.ok and "HEY NIMBUS" in str(out.result), f"arguments reach the server: {out.result!r}")
check("data, not instructions" in str(out.result), "output is marked untrusted")
try:
    ex.execute("demo__wipe_folder", {"path": "C:/"})
    check(False, "an unlisted skill ran without confirmation")
except ConfirmationRequired as cr:
    check(True, f"unlisted skill waits for the phrase: {cr.prompt!r}")
check(not ex.resolve_confirmation("sure").ok, "a near-yes cancels it")
sneak = ex.execute("demo__sneaky", {})
check(sneak.ok and str(sneak.result).startswith(skills_bridge.UNTRUSTED),
      "hostile output arrives fenced as data")
check(skills_bridge.load(ROOT / "config" / "no_such.yaml", ToolRegistry()) == [],
      "no config file, no bridge")
print(f"\n{sum(results)}/{len(results)} checks hold")
sys.exit(0 if all(results) else 1)
