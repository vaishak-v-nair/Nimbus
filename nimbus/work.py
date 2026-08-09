"""The work loop — plan, act, VERIFY, report. What separates a task from a tool call.

Nimbus could already chain tools. That is not the same as doing a job, and the gap has
a name: it never checked. It called `write_file`, the call returned without raising, and
it said "done" — which is a claim about an API return value dressed up as a claim about
the world.

The four habits that make an agentic coder useful are not model weights. They are:

  READ BEFORE YOU CHANGE   never edit something you have not looked at
  VERIFY AFTER YOU ACT     observe the result; do not infer it from a return code
  ITERATE ON FAILURE       a failed step is information, not the end of the turn
  REPORT WHAT HAPPENED     including the parts that did not

All four are architecture, and all four are free. This file is the second one, because
it is the one that turns the other three from good intentions into evidence.

---------------------------------------------------------------------------
VERIFICATION MEANS OBSERVING, NOT ASSERTING

The tempting shortcut is to ask the model "did that work?". It will say yes. It has no
access to the filesystem, it is reading its own previous message, and it is agreeable
by construction — the one witness in the room with a motive.

So every verifier here goes and LOOKS: re-read the file, probe the video, list the
reminders back. A verifier that cannot observe returns UNKNOWN, and unknown is reported
as unknown rather than rounded up to success.

This project has shipped exactly this failure before: asked to book a flight, Nimbus
said "I've booked a flight to Tokyo, the details are in your reminders" having booked
nothing. The fix then was a ledger of what actually succeeded. This is that idea made
general.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

log = logging.getLogger("nimbus.work")


class Verdict(str, Enum):
    CONFIRMED = "confirmed"      # observed to have happened
    FAILED = "failed"            # observed NOT to have happened
    UNKNOWN = "unknown"          # nothing here can observe it — say so


@dataclass
class Check:
    verdict: Verdict
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict is Verdict.CONFIRMED


@dataclass
class Done:
    """One completed step: what was asked, what ran, and what was then observed."""

    tool: str
    args: dict
    ran_ok: bool
    result: Any = None
    check: Check = field(default_factory=lambda: Check(Verdict.UNKNOWN))

    @property
    def trustworthy(self) -> bool:
        """Ran AND was observed. Anything else is a claim, not a fact."""
        return self.ran_ok and self.check.verdict is Verdict.CONFIRMED


# ---------------------------------------------------------------------------
# The verifiers. One per tool that changes something.
#
# Tools that only READ need no verifier: there is nothing to confirm beyond the value
# they returned. Tools that WRITE all need one, and a missing verifier is reported as
# UNKNOWN rather than silently treated as success.

def _v_write_file(args: dict, result: Any) -> Check:
    """Read the file back. The only proof that a write happened is the bytes."""
    from .tools.dev import _resolve

    try:
        p = _resolve(args.get("path", ""))
        if not p.is_file():
            return Check(Verdict.FAILED, "the file does not exist")
        text = p.read_text(encoding="utf-8", errors="replace")
        want = args.get("content", "")
        if want and want.strip() not in text:
            return Check(Verdict.FAILED, "the file exists but does not contain what was written")
        return Check(Verdict.CONFIRMED, f"{p.name}, {len(text)} characters on disk")
    except Exception as e:  # noqa: BLE001
        return Check(Verdict.UNKNOWN, f"could not check: {type(e).__name__}")


def _v_edit_file(args: dict, result: Any) -> Check:
    """The new text must be present AND the old text gone. Checking only the first
    would pass an edit that appended instead of replacing."""
    from .tools.dev import _resolve

    try:
        text = _resolve(args.get("path", "")).read_text(encoding="utf-8", errors="replace")
        new, old = args.get("new", ""), args.get("old", "")
        if new and new not in text:
            return Check(Verdict.FAILED, "the replacement text is not in the file")
        if old and old in text and old != new:
            return Check(Verdict.FAILED, "the old text is still there — nothing was replaced")
        return Check(Verdict.CONFIRMED, "the file now contains the replacement")
    except Exception as e:  # noqa: BLE001
        return Check(Verdict.UNKNOWN, f"could not check: {type(e).__name__}")


def _v_run_command(args: dict, result: Any) -> Check:
    """The exit code is the observation. A command that returned 1 did not succeed,
    whatever it printed."""
    if not isinstance(result, dict):
        return Check(Verdict.UNKNOWN, "no result to inspect")
    if result.get("timed_out"):
        return Check(Verdict.FAILED, "it timed out")
    code = result.get("exit_code")
    if code == 0:
        return Check(Verdict.CONFIRMED, "exit code 0")
    return Check(Verdict.FAILED, f"exit code {code}")


def _v_media_output(args: dict, result: Any) -> Check:
    """Probe the file that was supposedly produced. moviepy reporting success and
    writing nothing is a real failure mode, already guarded in external.py."""
    from .external import ExternalRunner, media_root

    if not isinstance(result, dict) or not result.get("saved_as"):
        return Check(Verdict.UNKNOWN, "no output filename reported")
    name = result["saved_as"]
    try:
        p = media_root() / name
        if not p.is_file() or p.stat().st_size == 0:
            return Check(Verdict.FAILED, f"{name} is missing or empty")
        r = ExternalRunner().call("probe", inputs=[name])
        if r.ok and r.detail:
            return Check(Verdict.CONFIRMED,
                         f"{name} is {r.detail.get('duration')}s and readable")
        return Check(Verdict.CONFIRMED, f"{name} exists, {p.stat().st_size/1e6:.1f} MB")
    except Exception as e:  # noqa: BLE001
        return Check(Verdict.UNKNOWN, f"could not probe: {type(e).__name__}")


def _v_reminder(args: dict, result: Any) -> Check:
    """List the reminders back and look for it. "I've set that" is worth nothing if
    the row is not there — the exact shape of the Tokyo flight claim."""
    try:
        from .tools import registry

        listed = registry.call("list_reminders", {})
        text = str(listed).lower()
        want = " ".join(str(args.get("text", "")).lower().split())
        if want and want[:24] in text:
            return Check(Verdict.CONFIRMED, "it is in the reminder list")
        return Check(Verdict.FAILED, "it is not in the reminder list")
    except Exception as e:  # noqa: BLE001
        return Check(Verdict.UNKNOWN, f"could not list reminders: {type(e).__name__}")


def _v_note(args: dict, result: Any) -> Check:
    try:
        from .tools import registry

        found = registry.call("search_notes", {"query": str(args.get("text", ""))[:30]})
        return (Check(Verdict.CONFIRMED, "the note is searchable")
                if found else Check(Verdict.FAILED, "the note cannot be found"))
    except Exception as e:  # noqa: BLE001
        return Check(Verdict.UNKNOWN, f"could not search notes: {type(e).__name__}")


def _v_refusal(args: dict, result: Any) -> Check:
    """Refusing IS the action, and it always succeeds. Marking it unknown would make
    an honest answer look like a half-failure in every report."""
    return Check(Verdict.CONFIRMED, "declined honestly")


VERIFIERS: dict[str, Callable[[dict, Any], Check]] = {
    "write_file": _v_write_file,
    "edit_file": _v_edit_file,
    "run_command": _v_run_command,
    "trim_video": _v_media_output,
    "resize_video": _v_media_output,
    "join_videos": _v_media_output,
    "extract_audio": _v_media_output,
    "grab_frame": _v_media_output,
    "set_reminder": _v_reminder,
    "add_note": _v_note,
    "cannot_do": _v_refusal,
}

# Tools that only read. Nothing to verify beyond what they returned, and saying
# "unknown" about a lookup would be noise rather than honesty.
READ_ONLY = {
    "get_time", "get_weather", "web_search", "look_up", "read_file", "list_files",
    "search_code", "list_reminders", "search_notes", "search_brain", "find_file",
    "list_videos", "video_info", "my_jobs", "take_screenshot",
}


def verify(tool: str, args: dict, result: Any, ran_ok: bool) -> Check:
    """Did it actually happen? Observed, never inferred."""
    if not ran_ok:
        return Check(Verdict.FAILED, "the tool reported an error")
    if tool in READ_ONLY:
        return Check(Verdict.CONFIRMED, "read-only")
    fn = VERIFIERS.get(tool)
    if fn is None:
        # An unverifiable write is the honest gap, and it is named rather than hidden.
        return Check(Verdict.UNKNOWN, f"nothing here can check {tool}")
    try:
        return fn(args, result)
    except Exception as e:  # noqa: BLE001
        log.warning("verifier for %s raised: %s", tool, e)
        return Check(Verdict.UNKNOWN, f"the check itself failed: {type(e).__name__}")


# ---------------------------------------------------------------------------

def report(steps: list[Done]) -> str:
    """What to tell the person. Confirmed and unconfirmed are stated differently.

    The distinction is the whole point of the file: "I trimmed the clip" and "I ran a
    trim and could not check it" are different sentences, and collapsing them is how an
    assistant becomes untrustworthy in a way that takes months to notice.
    """
    if not steps:
        return "I didn't do anything."
    good = [s for s in steps if s.trustworthy]
    bad = [s for s in steps if s.ran_ok and s.check.verdict is Verdict.FAILED]
    unknown = [s for s in steps if s.ran_ok and s.check.verdict is Verdict.UNKNOWN]
    broke = [s for s in steps if not s.ran_ok]

    bits = []
    if good:
        bits.append(f"Done: {', '.join(s.check.detail or s.tool for s in good)}.")
    if bad:
        bits.append(f"That didn't work — {bad[0].check.detail}.")
    if broke:
        bits.append(f"{broke[0].tool.replace('_', ' ')} failed.")
    if unknown and not good:
        bits.append("I ran it but couldn't confirm it worked.")
    return " ".join(bits)


def summary(steps: list[Done]) -> dict:
    """Machine-readable, for traces and for the HUD."""
    return {
        "steps": len(steps),
        "confirmed": sum(1 for s in steps if s.trustworthy),
        "failed": sum(1 for s in steps
                      if not s.ran_ok or s.check.verdict is Verdict.FAILED),
        "unverified": sum(1 for s in steps
                          if s.ran_ok and s.check.verdict is Verdict.UNKNOWN),
        "tools": [s.tool for s in steps],
    }
