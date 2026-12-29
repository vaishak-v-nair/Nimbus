"""The leash. Premise 4: power needs one.

Everything that executes a tool goes through Executor. Nothing else may call
registry.call() - the gate lives outside the registry precisely so it cannot be
bypassed by reaching past it.

Three protections, in order of how often they save you:

  1. DRY RUN - a tool's first week speaks and logs what it WOULD do. New skills are
     wrong in ways nobody predicts; find out with the audit log, not your files.
  2. CONFIRMATION - destructive/outward tools repeat the action back and require an
     EXACT confirm phrase. No fuzzy matching: "yeah sure whatever" is not consent,
     and STT mishears (measured: "what's the" -> "watch the").
  3. AUDIT LOG - append-only JSONL of every attempt, including the blocked ones.
     Blocked attempts are the interesting ones.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import guard
from .base import Risk, ToolRegistry, registry as default_registry

ROOT = Path(__file__).resolve().parents[2]
AUDIT_LOG = ROOT / "data" / "audit.jsonl"

# Exact-match only. A confirm phrase that STT can mangle into a near-miss is not a
# gate, so this is short, phonetically distinct, and never a word used in passing.
CONFIRM_PHRASE = "confirm"
# After this a question has lapsed. A "confirm" from a film an hour later is not an answer.
CONFIRM_WITHIN_S = 60.0


class ConfirmationRequired(Exception):
    """Raised instead of executing. Carries what the assistant should SAY."""

    def __init__(self, tool_name: str, args: dict, prompt: str) -> None:
        super().__init__(prompt)
        self.tool_name = tool_name
        self.args = args
        self.prompt = prompt


class Blocked(Exception):
    """Denylisted, or confirmation was attempted and failed."""


class _Args(dict):
    """The tool arguments, usable two ways inside a confirm_template.

        "{args}"            -> path=notes.txt, content=hello
        "{args[command]}"   -> git status

    A confirmation is SPOKEN, and a tool that can name the one value that matters
    ("Run: git status - say confirm") is far clearer aloud than one reciting every
    key. Missing keys render as a placeholder rather than raising: a template typo
    must never stop a destructive action from being confirmed out loud.
    """

    def __missing__(self, key: str) -> str:
        return "(unspecified)"

    def __str__(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.items()) or "no arguments"

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)


@dataclass
class Outcome:
    ok: bool
    result: Any = None
    error: str | None = None
    dry_run: bool = False
    blocked: bool = False


class Executor:
    def __init__(self, reg: ToolRegistry | None = None, *,
                 dry_run_packs: set[str] | None = None,
                 allowlist: set[str] | None = None,
                 denylist: set[str] | None = None,
                 audit_path: Path = AUDIT_LOG) -> None:
        self.reg = reg or default_registry
        self.dry_run_packs = dry_run_packs or set()
        self.allowlist = allowlist          # None = everything not denied
        self.denylist = denylist or set()
        self.audit_path = audit_path
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._pending: tuple[str, dict] | None = None
        self._asked_at = 0.0
        # Per thread: background work must never see, or change, what this turn has read.
        self._turn = threading.local()

    def begin_turn(self, said: str) -> None:
        """The person spoke. What follows on this thread is on their behalf."""
        self._turn.said, self._turn.read_untrusted = said, False

    # ---------- audit ----------

    def _audit(self, **row: Any) -> None:
        row = {k: guard.tidy(v) for k, v in row.items()}
        row["ts"] = time.time()
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # ---------- gating ----------

    def _permitted(self, name: str) -> bool:
        if name in self.denylist:
            return False
        return self.allowlist is None or name in self.allowlist

    def execute(self, name: str, args: dict[str, Any], *,
                confirmed: bool = False) -> Outcome:
        tool = self.reg.get(name)
        if tool is None:
            self._audit(tool=name, args=args, outcome="unknown_tool")
            return Outcome(ok=False, error=f"unknown tool: {name}")

        if not self._permitted(name):
            self._audit(tool=name, args=args, risk=tool.risk, outcome="denied")
            return Outcome(ok=False, blocked=True, error=f"{name} is not permitted")

        control = guard.mode()
        if control == "look" and guard.acts(name):
            self._audit(tool=name, args=args, risk=tool.risk, outcome="hands_off")
            return Outcome(ok=False, blocked=True, error=(
                "You told me to look but not touch. Say 'you can use my computer again' "
                "to change that."))

        if tool.prepare and not confirmed:
            try:
                args = {**args, **tool.prepare(args)}
            except Exception as e:  # noqa: BLE001
                self._audit(tool=name, args=args, risk=tool.risk, outcome="error",
                            error=f"{type(e).__name__}: {e}")
                return Outcome(ok=False, error=str(e), blocked=isinstance(e, PermissionError))

        if not confirmed and tool.risk is not Risk.CONFIRM:
            why = self._why_ask(name, args, control)
            if why:
                self._audit(tool=name, args=args, risk=tool.risk, outcome="awaiting_confirmation",
                            why=why)
                shown = ", ".join(str(v) for k, v in args.items()
                                  if v not in ("", None) and k not in ("path", "hwnd"))
                what = f"{name.replace('_', ' ')}{': ' + guard.tidy(shown) if shown else ''}"
                raise self._ask(name, args, f"{why} {what}. Say confirm.")

        # Confirmation gate. Note this fires BEFORE dry-run: a destructive tool in
        # dry-run still rehearses the confirmation, so the UX is tested too.
        if tool.risk is Risk.CONFIRM and not confirmed:
            # `args` has to work BOTH ways in a template: "{args}" for the generic
            # phrasing, and "{args[command]}" when a tool wants to read one value back
            # ("Run: git status - say confirm"). It used to be a plain joined string, so
            # a subscript raised TypeError and the confirmation crashed instead of being
            # spoken - which meant a destructive tool failed CLOSED but noisily, found
            # by GATE-M2 rather than by anyone reading the code.
            prompt = tool.confirm_template.format(name=name.replace("_", " "),
                                                  args=_Args(args))
            self._audit(tool=name, args=args, risk=tool.risk, outcome="awaiting_confirmation")
            raise self._ask(name, args, prompt)

        if tool.pack in self.dry_run_packs:
            self._audit(tool=name, args=args, risk=tool.risk, outcome="dry_run",
                        confirmed=confirmed)
            return Outcome(ok=True, dry_run=True,
                           result=f"[dry run] would call {name}({args})")

        try:
            result = self.reg.call(name, args)
            if guard.untrusted(name, tool.pack):
                self._turn.read_untrusted = True
            self._audit(tool=name, args=args, risk=tool.risk, outcome="ok",
                        confirmed=confirmed)
            return Outcome(ok=True, result=result)
        except PermissionError as e:
            # A refusal, not a fault: the person hears the reason, and no model gets to
            # look for a way round it.
            self._audit(tool=name, args=args, risk=tool.risk, outcome="denied", error=str(e))
            return Outcome(ok=False, blocked=True, error=str(e))
        except Exception as e:  # noqa: BLE001 - a failing tool must never kill the loop
            self._audit(tool=name, args=args, risk=tool.risk, outcome="error",
                        error=f"{type(e).__name__}: {e}")
            return Outcome(ok=False, error=f"{type(e).__name__}: {e}")

    # ---------- spoken confirmation ----------

    def _ask(self, name: str, args: dict, prompt: str) -> ConfirmationRequired:
        self._pending, self._asked_at = (name, args), time.monotonic()
        return ConfirmationRequired(name, args, prompt)

    def _why_ask(self, name: str, args: dict, control: str) -> str | None:
        """The reason an ordinary action needs a yes this time, or None."""
        said = getattr(self._turn, "said", None)
        if said is None or not guard.acts(name) or name in guard.QUIET:
            return None         # nobody is mid-sentence: a job already agreed to
        if getattr(self._turn, "read_untrusted", False) and not guard.in_their_words(
                {k: v for k, v in args.items() if k not in ("path", "folder")}, said):
            return "You didn't say this yourself, it came from what I read:"
        return "You asked me to check first:" if control == "ask" else None

    def resolve_confirmation(self, spoken: str) -> Outcome:
        """Called with whatever the user said after a confirmation prompt.

        Exact match on the confirm phrase. Anything else - silence, "ok", a
        near-miss from STT - cancels. Refusing an ambiguous yes is the entire point.
        """
        if not self.awaiting_confirmation:
            return Outcome(ok=False, error="nothing awaiting confirmation")
        name, args = self._pending
        self._pending = None

        if (spoken or "").strip().strip(".!?").lower() != CONFIRM_PHRASE:
            self._audit(tool=name, args=args, outcome="confirmation_refused",
                        heard=spoken)
            return Outcome(ok=False, blocked=True,
                           error=f"cancelled - say '{CONFIRM_PHRASE}' to go ahead")
        return self.execute(name, args, confirmed=True)

    def withdraw_confirmation(self, token: str) -> None:
        """Take back a question nobody answered, so a later "confirm" meant for
        something else cannot land on it. Only the asker's own token matches."""
        if self._pending is not None and self._pending[1].get("token") == token:
            name, args = self._pending
            self._pending = None
            self._audit(tool=name, args=args, outcome="confirmation_expired")

    def drop_question(self) -> None:
        """They said "stop" while we were asking. That is a no."""
        if self.awaiting_confirmation:
            self.resolve_confirmation("stop")

    @property
    def awaiting_confirmation(self) -> bool:
        if self._pending is not None and time.monotonic() - self._asked_at > CONFIRM_WITHIN_S:
            name, args = self._pending
            self._pending = None
            self._audit(tool=name, args=args, outcome="confirmation_expired")
        return self._pending is not None
