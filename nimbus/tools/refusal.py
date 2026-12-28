"""Pack: the honest way out. One tool, and it is the most important one here.

WHY THIS EXISTS, from a real transcript.

Vaishak said "close the UI of Nimbus". Nimbus called media_control — the play/pause
tool. Not because it misheard him, and not because it misunderstood: the trace shows
the gate opened correctly and all 33 schemas were attached. It called the wrong tool
because it was FORCED to call one.

nimbus/agent.py sets tool_choice="required" on the first step of an action turn. That
was added to fix the opposite failure — with tools merely offered, the model declined
23 times out of 40, and "hit pause" or "fire up spotify" simply went unanswered. Forcing
the call took action recall from 40% to 95%.

But it traded a MISSED action for a WRONG one, and a wrong action is worse. A missed
action is a repeat; a wrong action is an assistant that does something you did not ask
for, confidently, in the same tone it uses when it is right. Asked to close a window it
adjusted the music.

So: give the model a correct thing to call when nothing fits. Forcing a tool call is
only safe if "I have no tool for this" IS a tool call. That is this file.

It is not a fallback or an error path. It is the right answer to a large class of
requests, and it is the difference between an assistant with limits and one that
pretends it has none.
"""

from __future__ import annotations

from . import guard
from .base import Risk, registry

PACK = "pc_control"      # deliberately in the default pack: always available


@registry.tool(
    name="cannot_do", pack=PACK, risk=Risk.SAFE,
    description=(
        "Use this when the person asked you to DO something and none of your other "
        "tools can do it. This is a real answer, not a failure — call it instead of "
        "picking a tool that is merely closest.\n"
        "Your own interface goes here: you cannot close, hide or move it. Other "
        "windows belong to window_action. Nothing in media_control or set_volume "
        "touches a window; those are for audio only.\n"
        "Also here: sending email or messages, buying anything, changing a system "
        "setting, controlling a device you have no tool for, logging in to anything. "
        "Say plainly what you cannot do."),
    parameters={
        "type": "object",
        "properties": {
            "what": {"type": "string",
                     "description": "what they asked for, in a few words"},
        },
        "required": ["what"],
    },
)
def cannot_do(what: str) -> dict:
    """Return the refusal as a RESULT, so the agent speaks it like any other answer.

    Phrased without apology and without a list of what it CAN do. "I can't do that
    yet" is a complete sentence; following it with a menu is the assistant making its
    limitation the person's problem to solve.
    """
    thing = " ".join((what or "that").split())[:120]
    return {"refused": True, "what": thing,
            "say": f"I can't {thing} — I don't have a way to do that yet."}


# Asked by the code when the person wants more given back. No model is ever offered it.
@registry.tool(
    name="loosen_control", pack=PACK, risk=Risk.CONFIRM, internal=True,
    confirm_template="You want me to act on your computer more freely again? Say confirm.",
    description="Let Nimbus do more on the computer again.",
    parameters={"type": "object", "properties": {"mode": {"type": "string"}},
                "required": ["mode"]},
)
def loosen_control(mode: str) -> str:
    guard.set_mode(mode)
    return guard.SAY[mode]
