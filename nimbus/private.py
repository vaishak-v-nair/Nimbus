"""Only you can open your keys and what Nimbus remembers.

On Windows a folder made on a second drive lets EVERY account on the PC read and change
what is in it. The installed copy sits in the user's own profile and is already private;
one kept on E: was not. So the key file and the data folder are closed to everyone but
the person running Nimbus, Windows itself and administrators.

This does not hide them from a program running as you, or from an administrator.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.private")
_QUIET = {"capture_output": True, "text": True, "errors": "replace", "timeout": 60,
          "creationflags": 0x08000000}
KEEP = ("S-1-5-18", "S-1-5-32-544")         # Windows itself, administrators


def _tool(name: str) -> str:
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name)


def is_private(path: Path) -> bool:
    """True if this path no longer takes its permissions from the folder above."""
    out = subprocess.run([_tool("icacls.exe"), str(path)], **_QUIET)
    return out.returncode == 0 and "(I)" not in out.stdout


def make_private(path: Path) -> bool:
    me = re.search(r"S-1-5-[\d-]+", subprocess.run(
        [_tool("whoami.exe"), "/user", "/fo", "csv", "/nh"], **_QUIET).stdout)
    if not me:
        return False
    rule = "(OI)(CI)F" if path.is_dir() else "F"
    out = subprocess.run([_tool("icacls.exe"), str(path), "/inheritance:r", "/grant:r",
                          *(f"*{sid}:{rule}" for sid in (me.group(0), *KEEP))], **_QUIET)
    return out.returncode == 0


def protect(root: Path = ROOT) -> list[str]:
    """Close what is still open. Returns what could not be closed; never raises."""
    if os.name != "nt":
        return []
    left = []
    for p in (root / ".env", root / "data"):
        try:
            if p.exists() and not is_private(p) and not make_private(p):
                left.append(p.name)
        except (OSError, subprocess.SubprocessError) as e:
            log.warning("could not check %s: %s", p.name, e)
            left.append(p.name)
    return left
