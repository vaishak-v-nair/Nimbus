"""Pack: the hands a coding assistant needs. The gap between Nimbus and Claude Code.

Nimbus could already talk, act, remember and chain tools. What it could not do was the
thing that makes an agentic coding assistant useful: read a file, understand a project,
change something, run it, and check whether that worked.

These are those tools. The loop that uses them already exists in agent.py.

---------------------------------------------------------------------------
THE WORKSPACE BOUNDARY, which is the only reason this is safe to ship

Voice-driven file writing and shell execution on someone's own machine is the most
dangerous thing in this codebase by a wide margin. A misheard word costs a file.

So every tool here is dead unless NIMBUS_WORKSPACE names a directory, and every path
is resolved to an absolute real path and checked to be INSIDE it. Not string-prefixed -
resolved, so `../../` and symlinks and `C:\Windows\System32` all fail the same way.

No workspace, no dev tools. That is not a default to be overridden by a prompt; it is
an exception raised before the handler runs.

---------------------------------------------------------------------------
CLASS L: A DELIBERATE, NARROW EXCEPTION - stated because it changes a standing rule

The design doc classifies file contents as Class L: never sent to a hosted model. That
rule and "read my code and fix it" are in direct conflict, and pretending otherwise
would be dishonest.

The resolution: declaring NIMBUS_WORKSPACE is the user explicitly designating ONE
directory whose contents may be reasoned about by a hosted model - the same act as
pointing Claude Code at a repo. Everything outside it stays Class L and unreachable.

This is a real narrowing of a privacy guarantee, opted into per-directory, and it is
written here rather than buried so that turning it on is a decision rather than a
discovery.

---------------------------------------------------------------------------
WHAT THIS IS NOT

It is not dictation. Speaking code aloud is worse than typing it, and nothing here
tries to make that work. The value is DELEGATION - "run the tests and tell me what
broke", "what changed in the router this week" - where the answer is short enough to
listen to and the work is long enough to be worth handing off.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .base import Risk, registry

PACK = "dev"
MAX_READ = 60_000        # characters; a model cannot use more and tokens are the budget
MAX_OUTPUT = 8_000       # characters of command output kept
COMMAND_TIMEOUT = 120    # seconds


class OutsideWorkspace(PermissionError):
    pass


def workspace() -> Path:
    """The one directory these tools may touch. Absent means the pack is inert."""
    raw = os.environ.get("NIMBUS_WORKSPACE", "").strip().strip('"')
    if not raw:
        raise OutsideWorkspace(
            "No workspace is set, so I can't touch any files. Set NIMBUS_WORKSPACE "
            "to the project folder you want me to work in.")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise OutsideWorkspace(f"The workspace {root} isn't a directory.")
    return root


def _resolve(path: str) -> Path:
    """Resolve, then prove containment. Resolution first is the whole point.

    A string check on the prefix is defeated by `..`, by a symlink, and by Windows
    short names. `Path.resolve()` collapses all three before the comparison happens.
    """
    root = workspace()
    p = (root / path).expanduser() if not Path(path).is_absolute() else Path(path)
    p = p.resolve()
    if p != root and root not in p.parents:
        raise OutsideWorkspace(
            f"{p} is outside the workspace. I can only work inside {root}.")
    return p


# Commands that are never worth the risk of a misheard word. This is a backstop, not
# the security model - run_command is CONFIRM class and the user hears it read back
# before anything executes. But some strings should not be reachable even then.
#
# NO TRAILING \b, and the test is why. The first version wrapped the whole alternation
# in \b(...)\b, which silently let `rm -rf /` and `format c:` straight through: \b after
# `/` or `:` can never match, because a word boundary needs a word character and there
# is none. This is the SECOND time a trailing \b has quietly disabled a pattern in this
# project - the first broke every stem in the tool-gate regex, so "rain" never matched
# "raining". A leading \b is a real guard; a trailing one on a pattern ending in
# punctuation is a hole.
FORBIDDEN_COMMAND = re.compile(
    r"(\brm\s+-rf\s+/|\bdel\s+/[sq]|\bformat\s+[a-z]:|\bmkfs|\bdd\s+if=|"
    r"\bshutdown\b|\breboot\b|\breg\s+delete\b|\brmdir\s+/s|\btakeown\b|\bicacls\b|"
    r"\bcurl[^|]*\|\s*(ba)?sh\b|\biwr[^|]*\|\s*iex\b|\bInvoke-Expression\b|"
    r":\s*\(\)\s*\{.*\|.*&\s*\}\s*;)", re.I)


# ---------------------------------------------------------------------------
# Reading. SAFE: nothing changes, and the boundary still applies.

@registry.tool(
    name="read_file", pack=PACK, risk=Risk.SAFE,
    description=("Read a text file from the workspace. Use before changing anything, "
                 "and to answer questions about how code works."),
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string",
                                "description": "path relative to the workspace"}},
        "required": ["path"],
    },
)
def read_file(path: str) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise ValueError(f"There's no file at {path}.")
    text = p.read_text(encoding="utf-8", errors="replace")
    return {"path": str(p.relative_to(workspace())), "lines": text.count("\n") + 1,
            "truncated": len(text) > MAX_READ, "content": text[:MAX_READ]}


@registry.tool(
    name="list_files", pack=PACK, risk=Risk.SAFE,
    description=("List files in a workspace folder, to see what a project contains "
                 "before reading anything."),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "folder, default the workspace root"},
            "pattern": {"type": "string", "description": "glob such as **/*.py"},
        },
    },
)
def list_files(path: str = ".", pattern: str = "*") -> dict:
    p = _resolve(path)
    root = workspace()
    skip = {".git", "node_modules", ".venv", "__pycache__", "dist", "build", ".uv"}
    out = []
    for f in sorted(p.glob(pattern)):
        if any(s in f.parts for s in skip):
            continue
        if f.is_file():
            out.append({"path": str(f.relative_to(root)), "kb": round(f.stat().st_size / 1024, 1)})
        if len(out) >= 200:
            break
    return {"folder": str(p.relative_to(root)) or ".", "count": len(out), "files": out}


@registry.tool(
    name="search_code", pack=PACK, risk=Risk.SAFE,
    description=("Search the workspace for a pattern and return matching lines with "
                 "their file and line number. Use to find where something is defined "
                 "or used."),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "regular expression"},
            "glob": {"type": "string", "description": "limit to files, e.g. *.py"},
        },
        "required": ["pattern"],
    },
)
def search_code(pattern: str, glob: str = "**/*") -> dict:
    root = workspace()
    rx = re.compile(pattern, re.I)
    skip = {".git", "node_modules", ".venv", "__pycache__", "dist", "build", ".uv"}
    hits: list[dict] = []
    for f in root.glob(glob):
        if not f.is_file() or any(s in f.parts for s in skip):
            continue
        if f.stat().st_size > 2_000_000:
            continue
        try:
            for n, line in enumerate(f.read_text(encoding="utf-8", errors="ignore")
                                     .splitlines(), 1):
                if rx.search(line):
                    hits.append({"file": str(f.relative_to(root)), "line": n,
                                 "text": line.strip()[:200]})
                    if len(hits) >= 60:
                        return {"pattern": pattern, "count": len(hits),
                                "truncated": True, "hits": hits}
        except (OSError, UnicodeDecodeError):
            continue
    return {"pattern": pattern, "count": len(hits), "truncated": False, "hits": hits}


# ---------------------------------------------------------------------------
# Changing. CONFIRM: the user hears it read back and must say the confirm phrase.

@registry.tool(
    name="edit_file", pack=PACK, risk=Risk.CONFIRM,
    description=("Replace an exact string in a workspace file. Read the file first so "
                 "the old text matches exactly. Preferred over rewriting a whole file."),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string", "description": "exact text to replace"},
            "new": {"type": "string", "description": "replacement"},
        },
        "required": ["path", "old", "new"],
    },
    confirm_template="Edit {args[path]} — replacing one section. Say confirm.",
)
def edit_file(path: str, old: str, new: str) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise ValueError(f"There's no file at {path}.")
    text = p.read_text(encoding="utf-8")
    n = text.count(old)
    if n == 0:
        raise ValueError("That exact text isn't in the file — read it again first.")
    if n > 1:
        # Ambiguity is refused rather than guessed. Editing the wrong one of three
        # identical blocks is a silent corruption the user cannot see or hear.
        raise ValueError(f"That text appears {n} times — give me more surrounding "
                         f"context so there's only one match.")
    p.write_text(text.replace(old, new), encoding="utf-8")
    return {"path": str(p.relative_to(workspace())), "replaced": 1}


@registry.tool(
    name="write_file", pack=PACK, risk=Risk.CONFIRM,
    description=("Create a file, or overwrite one completely. For small changes to an "
                 "existing file use edit_file instead."),
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    confirm_template="Write {args[path]}. Say confirm.",
)
def write_file(path: str, content: str) -> dict:
    p = _resolve(path)
    existed = p.is_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return {"path": str(p.relative_to(workspace())), "overwrote": existed,
            "bytes": len(content.encode("utf-8"))}


@registry.tool(
    name="run_command", pack=PACK, risk=Risk.CONFIRM,
    description=("Run a shell command inside the workspace — tests, a build, a linter, "
                 "git status. Use this to CHECK that a change actually worked, rather "
                 "than assuming it did."),
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
    confirm_template="Run: {args[command]} — say confirm.",
)
def run_command(command: str) -> dict:
    root = workspace()
    if FORBIDDEN_COMMAND.search(command):
        raise PermissionError("I won't run that one.")
    try:
        r = subprocess.run(command, cwd=root, shell=True, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"command": command, "timed_out": True,
                "note": f"still running after {COMMAND_TIMEOUT}s, so I stopped it"}
    out = ((r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")).strip()
    return {"command": command, "exit_code": r.returncode,
            "ok": r.returncode == 0,
            "output": out[-MAX_OUTPUT:] if out else "(no output)"}
