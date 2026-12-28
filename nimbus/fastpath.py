"""The commands that need no model at all.

From the traces: "what time is it" was served by groq/llama-3.3-70b, with 36 tool
schemas attached, at failover depth 1, in 2,164ms. Every part of that is waste. The
answer is on the clock, the phrasing is fixed, and the person is standing there.

    THE FASTEST MODEL CALL IS THE ONE YOU DO NOT MAKE.

A small, ordered table of unambiguous phrasings runs BEFORE the model. When one
matches, the tool runs and the answer is spoken - zero tokens, zero network, zero
quota, and structurally incapable of hallucinating a tool call. When nothing matches
(the common case) the turn proceeds exactly as before, so this can only ever make
things faster, never dumber.

The idea is taken from thevickypedia/Jarvis (MIT), which walks an ordered map of
category -> keywords and only falls through to an LLM when nothing matches. Two
things are borrowed and one is deliberately not:

  BORROWED: order matters, and the two-way match. A rule matching a substring of
  the phrase is not enough on its own - "unmute" contains "mute", "stop the video
  export" contains "stop". So a rule must also account for essentially the WHOLE
  utterance, which is what keeps "pause" firing and "should I pause my subscription"
  falling through.

  NOT BORROWED: using it for anything nuanced. This handles a dozen fixed phrasings.
  Everything else belongs to the model, and the failure mode of being too clever here
  is silently doing the wrong thing to someone's machine.

TWO HARD RULES, both enforced in code below rather than by care:

  SAFE TOOLS ONLY. A keyword may never reach a CONFIRM-class tool. "Delete my
  notes" must go the long way round and be confirmed out loud - a regex is not
  allowed to be the last thing between a person and an irreversible action.

  NO ARGUMENTS FROM FREE TEXT. Every rule carries fixed arguments. Nothing is parsed
  out of the utterance, so there is no path from speech into a tool parameter.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

log = logging.getLogger("nimbus.fastpath")


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern
    tool: str
    args: dict
    # What to SAY. Given the tool's return value; usually ignores it, because the
    # right spoken answer to "pause" is "Done." and nothing more.
    say: Callable[[object], str]


def _time_reply(_result: object) -> str:
    # The fact IS the answer. personas.yaml: 'Asked "what time is it", answer
    # "3:47 PM" - NOT "Done."'
    return datetime.now().strftime("%I:%M %p").lstrip("0")


# ORDER MATTERS. First match wins, so the more specific phrasing is listed first:
# "turn the volume up" must be tested before any bare "volume" rule, and "unmute"
# before "mute". Each pattern is anchored at both ends - the utterance must BE the
# command, not merely contain it. That anchoring is what makes this safe to run
# before the model on every single turn.
_LEAD = r"(?:hey\s+nimbus[,\s]*)?(?:can you\s+|could you\s+|please\s+|just\s+)?"
_TAIL = r"(?:\s+please|\s+for me|\s+now|\s+nimbus)?[.!?]?"


def _rule(body: str, tool: str, args: dict, say: Callable[[object], str]) -> Rule:
    return Rule(re.compile(rf"^{_LEAD}(?:{body}){_TAIL}$", re.I), tool, args, say)


RULES: list[Rule] = [
    # ---- the clock. Measured at 2,164ms through the model; this is ~0. ----------
    _rule(r"what(?:'s| is) the time|what time is it(?: right now| now)?|"
          r"(?:tell me |got )?the time",
          "get_time", {}, _time_reply),

    # ---- transport. "unmute" before "mute", "stop" only when it is the whole
    # utterance - "stop the video export" must reach the model. ------------------
    _rule(r"unmute|sound on|turn the sound back on",
          "set_volume", {"direction": "up", "steps": 5}, lambda _r: "Sound's back."),
    _rule(r"mute|mute yourself|silence|be quiet|shut up|sound off",
          "set_volume", {"direction": "mute"}, lambda _r: "Muted."),
    _rule(r"pause|pause it|pause the (?:music|song|video|track)|hold on a sec",
          "media_control", {"action": "pause"}, lambda _r: "Paused."),
    _rule(r"(?:un)?pause|resume|play|play it|keep playing|carry on|"
          r"resume the (?:music|song|video|track)",
          "media_control", {"action": "play"}, lambda _r: "Playing."),
    _rule(r"stop|stop it|stop the (?:music|song|audio|playback)|"
          r"shut the (?:music|audio) off|kill the (?:music|audio)",
          "media_control", {"action": "stop"}, lambda _r: "Stopped."),
    _rule(r"next|next (?:song|track)|skip|skip (?:this|it|ahead)|skip this (?:song|track)",
          "media_control", {"action": "next"}, lambda _r: "Skipped."),
    _rule(r"(?:go )?back|previous|previous (?:song|track)|last (?:song|track)|"
          r"back a track|play that again",
          "media_control", {"action": "previous"}, lambda _r: "Going back."),

    # ---- volume. Fixed step count: nothing is parsed out of speech. ------------
    _rule(r"(?:turn (?:it |the )?)?(?:volume )?(?:up|louder)|louder|crank it(?: up)?|"
          r"turn (?:it|the volume) up|volume up",
          "set_volume", {"direction": "up", "steps": 5}, lambda _r: "Louder."),
    _rule(r"(?:turn (?:it |the )?)?(?:volume )?(?:down|quieter)|quieter|"
          r"turn (?:it|the volume) down|volume down|turn it down a bit",
          "set_volume", {"direction": "down", "steps": 5}, lambda _r: "Quieter."),

    # ---- screen -----------------------------------------------------------------
    _rule(r"(?:take |grab |get )?a? ?screenshot|"
          r"(?:take|grab) a (?:picture|shot) of (?:my|the) screen|capture the screen",
          "take_screenshot", {}, lambda _r: "Got it."),

    # ---- the window in front. "Copy that" went to a model, which chose undo. ---------
    # Not "undo that": it could mean the typing or the file just moved.
    _rule(r"copy|copy (?:that|this|it)", "press_shortcut", {"what": "copy"}, lambda _r: "Copied."),
    _rule(r"paste|paste (?:that|this|it)(?: here)?", "press_shortcut", {"what": "paste"},
          lambda _r: "Pasted."),
    _rule(r"select (?:all|everything)", "press_shortcut", {"what": "select all"},
          lambda _r: "Selected."),
    _rule(r"scroll|(?:scroll|page) down(?: a (?:bit|little))?", "scroll", {"to": "down"},
          lambda _r: "Okay."),
    _rule(r"(?:scroll|page) (?:back )?up(?: a (?:bit|little))?", "scroll", {"to": "up"},
          lambda _r: "Okay."),
    _rule(r"(?:scroll|go) to the top", "scroll", {"to": "top"}, lambda _r: "Okay."),
    _rule(r"(?:scroll|go) to the bottom", "scroll", {"to": "bottom"}, lambda _r: "Okay."),
    _rule(r"lock (?:my |the |this )?(?:pc|computer|laptop|screen)", "lock_pc", {},
          lambda _r: "Locked."),
]

# The SAFE-class allowlist, checked at import. A rule is not permitted to name a tool
# that could confirm, delete, send, or spend - regardless of what anyone types into
# the table above. The table is data; this is the invariant.
ALLOWED_TOOLS = {"get_time", "media_control", "set_volume", "take_screenshot",
                 "press_shortcut", "scroll", "lock_pc"}

def match(text: str) -> Rule | None:
    """The rule for this utterance, or None - and None is the normal answer.

    ANCHORING IS THE WHOLE SAFETY MECHANISM. The utterance must BE the command, so
    "why did the music stop", "should I pause my subscription" and "I can't find the
    mute button" all fall through without needing a list of non-command words.

    The first version DID carry such a list, and it immediately blocked "what time is
    it" for containing "what" - the guard rejecting the single most common command in
    the table. Anchoring subsumes it and cannot make that mistake: a rule either
    accounts for the entire sentence or it does not apply.
    """
    t = (text or "").strip()
    # A command spoken to an assistant is short and it is the whole sentence.
    # Anything longer is a person talking, and a person talking deserves the model.
    if not t or len(t.split()) > 7:
        return None
    for rule in RULES:
        if rule.pattern.match(t):
            if rule.tool not in ALLOWED_TOOLS:      # belt and braces; see above
                log.error("fast path rule names non-SAFE tool %s - ignoring", rule.tool)
                return None
            return rule
    return None
